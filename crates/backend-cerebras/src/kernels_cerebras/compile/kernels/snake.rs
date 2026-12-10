//! The own caches' role kernels ([`super::KernelSet::Own`]: Qwen3.5's GDN layers + gated full
//! attention, Qwen3 and Llama 3's dense attention): `weight.csl` (direct norms, own-cache
//! attention / GDN mixers), `cx.csl`, `cy.csl`. Their params from the plan ([`kernels`]) and
//! their rcfg writers.

use crate::kernels_cerebras::compile::abi::{
    FILLER, Kernel, KernelBuild, Kernels, Lit, Params, params,
};
use crate::kernels_cerebras::compile::block::eta_vm::EMB_IN;
use crate::kernels_cerebras::compile::block::gdn::{GDN, Gdn, SOURCE_NONE};
use crate::kernels_cerebras::compile::block::segments::{ONORM, ONORM_CAST};
use crate::kernels_cerebras::compile::block::units::{
    RELAY_POST, RELAY_PRE, ROW_CAST, X_IN, X_OUT,
};
use crate::kernels_cerebras::compile::plan::LayerKind;
use crate::kernels_cerebras::compile::program::Program;
use crate::kernels_cerebras::compile::role::{Kind, Place};

use super::Pe;
use super::common::{self, CT5, CxIo};

type R<T> = Result<T, String>;

/// Every name the Qwen kernels export, with its element type, in export order: the ABI between
/// the kernels and the host's memcpy.
pub const SYMBOLS: &[(&str, &str)] = &[
    ("w", "u16"),
    ("rcfg", "u32"),
    ("x", "f32"),
    ("gam", "@fp16()"),
    ("cw", "f32"),
    ("gpar", "f32"),
    ("gnw", "f32"),
    ("qkw", "f32"),
    ("rot", "f32"),
    ("tab", "u32"),
    ("hw", "u16"),
    ("hg", "f32"),
    ("res", "f32"),
    ("xdbg", "f32"),
    ("tdbg", "u32"),
    ("xred", "f32"),
    ("ring", "u32"),
    ("hemb", "u16"),
    ("lgt", "f32"),
    ("force", "u32"),
    ("nforce", "u32"),
    ("vop", "u32"),
    ("vseat", "u32"),
    ("vscale", "f32"),
    ("vkey", "u32"),
    ("vctr", "u32"),
    ("vhead", "u32"),
    ("vsum", "u32"),
    ("qb", "f32"),
];

params! {
    /// `weight.csl` (NRM 0, MIXK 0): layers a unit and the attention layers' mask, x's dims a
    /// row, the q / MLP / GDN / KV shapes a column, the KV rows and entries, the levers'
    /// defaults, whether the q / k heads are normed (`QKN`).
    pub struct WeightDense {
        K: u32, Hc: u32, QO: u32, Ic: u32, MV: u32, KM: u32, NQA: u32, NQG: u32, GDN: u32,
        ATT: u32, DV: u32, DK: u32, Qh: u32, Dc: u32, NE: u32, PYW: u32, HD: u32, DIAG: u32,
        FIFOW: u32, GDEC: u32, ATTL: u32, TSTAMP: u32, QKN: u32, NRM: u32, MIXK: u32,
    }
}

params! {
    /// `cx.csl` (NRM 0): layers a unit, x's dims a row, the levers' defaults.
    pub struct CtlCx { K: u32, Hc: u32, HOSTX: u32, XG16: u32, DIAG: u32, FIFOW: u32, XKEEP: u32, NRM: u32 }
}

params! {
    /// `cy.csl` (MIXK 0, NRM 0, ACT 0): the layer mask and shapes as the weight kernel's, the
    /// hidden size (`HR`), the conv width, the RoPE pairs and table levels, the levers'
    /// defaults, the norms' eps.
    pub struct CtlCyDense {
        K: u32, KM: u32, NQA: u32, NQG: u32, Qh: u32, Dc: u32, DK: u32, DV: u32, Ic: u32,
        HR: u32, CONV: u32, NROT: u32, HK: u32, HV: u32, DIAG: u32, FIFOW: u32, SILU16: u32,
        CONVQK: u32, ATTV: u32, GDEC: u32, ATTL: u32, TSTAMP: u32, GATE: u32, SLW: u32,
        RLV: u32, RBITS: u32, EPS: Lit, NRM: u32, MIXK: u32, ACT: u32, QB: u32,
    }
}

pub const WEIGHT_OWN: Kernel = Kernel {
    source: "weight.csl",
    owns: &["w", "rcfg", "tdbg"],
    params: WeightDense::NAMES,
    route_slots: 16,
    rcfg: Some(weight),
};

pub const CTL_CX: Kernel = Kernel {
    source: "cx.csl",
    owns: &["x", "gam", "rcfg", "xdbg", "tdbg", "xred"],
    params: CtlCx::NAMES,
    route_slots: 12,
    rcfg: Some(cx),
};

pub const CTL_CY_OWN: Kernel = Kernel {
    source: "cy.csl",
    owns: &[
        "cw", "gpar", "gnw", "qkw", "rot", "tab", "rcfg", "tdbg", "qb",
    ],
    params: CtlCyDense::NAMES,
    route_slots: 12,
    rcfg: Some(cy),
};

/// A weight PE: the shared words, its own two the GDN source word ([`Gdn::source`]) and the
/// GDN multicast's colour (the row multicast's where it has none), the handoff turns of `Hc`
/// words.
fn weight(pe: &Pe) -> R<Vec<u32>> {
    let Place::Weight { row, col, .. } = pe.role().place else {
        return Err(format!("{:?}: weight off a weight PE", pe.at));
    };
    let plan = &pe.prog.plan;
    let source = Gdn::of(plan).map_or(SOURCE_NONE, |g| g.source(row, col));
    let gdn = match pe.colour(GDN) {
        Some(c) => c,
        None => pe.c(ROW_CAST)?,
    };
    let hc = plan
        .partition
        .row_dims
        .first()
        .ok_or("snake: no row dims")?
        .dims;
    let relays = [pe.turn(RELAY_PRE), pe.turn(RELAY_POST)];
    common::weight(pe, 16, row, [source, gdn], hc, relays)
}

/// A CX PE: the shared words, its x in / out and the token loop's embedding.
fn cx(pe: &Pe) -> R<Vec<u32>> {
    let Place::Cx { first, .. } = pe.role().place else {
        return Err(format!("{:?}: cx off a CX PE", pe.at));
    };
    let x = CxIo {
        first,
        inn: pe.colour(X_IN),
        out: pe.colour(X_OUT),
        emb: pe.colour(EMB_IN),
        ..CxIo::default()
    };
    common::cx(pe, x, 3, &CT5)
}

/// A CY PE: the shared words with its o-norm segment.
fn cy(pe: &Pe) -> R<Vec<u32>> {
    common::cy(pe, Some((ONORM, ONORM_CAST)))
}

/// The units' kernels of a Qwen program (and the idle filler), their params from the plan.
pub fn kernels(prog: &Program) -> R<Kernels> {
    let sc = prog.schedule;
    let plan = &prog.plan;
    let (s, p) = (&plan.shape, &plan.partition);
    let k = p.layers_per_unit;
    let km = super::layer_mask(k, |l| {
        !matches!(s.layers.get(l as usize), Some(LayerKind::Gdn) | None)
    })?;
    let hcc = p.row_dims.first().ok_or("snake: no row dims")?.dims;
    let gate = u32::from(s.attn.output_gate);
    let (hd, kvh) = (s.attn.head_dim, s.attn.kv_heads);
    let qh = s.attn.q_heads / kvh;
    let dc = hd / p.segments.scores;
    // GDN's dims (Qwen3: the stand-ins that shape its unused buffers, DV = Qh Dc)
    let (hk, hv) = match s.gdn {
        Some(g) => (g.key_dim, g.value_dim),
        None => (hd, qh * hd),
    };
    let (dk, dv) = (hk / p.segments.gdn, hv / p.segments.onorm);
    let ic = s.mlp.intermediate / p.cols;
    let nqa = (1 + gate) * qh * dc + 2 * dc;
    let nqg = 2 * dk + 2 * dv + 2;
    let mut out = Kernels::new();
    out.insert(
        Kind::WEIGHT,
        KernelBuild::of(
            &WEIGHT_OWN,
            WeightDense {
                K: k,
                Hc: hcc,
                QO: qh * dc,
                Ic: ic,
                MV: 1,
                KM: km,
                NQA: nqa,
                NQG: nqg,
                GDN: u32::from(km != (1u32 << k) - 1),
                ATT: u32::from(km != 0),
                DV: dv,
                DK: dk,
                Qh: qh,
                Dc: dc,
                NE: p.kv_entries.per_row,
                PYW: p.rows,
                HD: hd,
                DIAG: 0,
                FIFOW: 32,
                GDEC: 1,
                ATTL: 2,
                TSTAMP: 0,
                QKN: u32::from(s.attn.qk_norm),
                NRM: sc.nrm,
                MIXK: sc.mixk,
            },
        )?,
    );
    out.insert(
        Kind::CX,
        KernelBuild::of(
            &CTL_CX,
            CtlCx {
                K: k,
                Hc: hcc,
                HOSTX: 0,
                XG16: 0,
                DIAG: 0,
                FIFOW: 32,
                XKEEP: 0,
                NRM: sc.nrm,
            },
        )?,
    );
    out.insert(
        Kind::CY,
        KernelBuild::of(
            &CTL_CY_OWN,
            CtlCyDense {
                K: k,
                KM: km,
                NQA: nqa,
                NQG: nqg,
                Qh: qh,
                Dc: dc,
                DK: dk,
                DV: dv,
                Ic: ic,
                HR: s.hidden,
                CONV: 4,
                NROT: dc / 2,
                HK: hk,
                HV: hv,
                DIAG: 0,
                FIFOW: 32,
                SILU16: 1,
                CONVQK: 1,
                ATTV: 1,
                GDEC: 1,
                ATTL: 2,
                TSTAMP: 0,
                GATE: gate,
                SLW: 1,
                RLV: plan.contract.rope_levels,
                RBITS: plan.contract.rope_bits,
                EPS: Lit::f32(s.norm.eps),
                NRM: sc.nrm,
                MIXK: sc.mixk,
                ACT: sc.act,
                QB: u32::from(s.attn.bias),
            },
        )?,
    );
    out.insert(Kind::IDLE, KernelBuild::of(&FILLER, Params::default())?);
    Ok(out)
}
