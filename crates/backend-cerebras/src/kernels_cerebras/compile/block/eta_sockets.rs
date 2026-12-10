//! The EtaVm's sockets: three columns directly east of the head (`kernels/runtime/eta_vm.csl`),
//! a head row's three PEs running a tier-2 eta program over its row of the vocabulary, each its
//! socket's ops (`ops/vm_exec.csl` FAM 1..3: the banks and lanes, the reductions and shapes, the
//! order), its results multicast to the other two along the row ([`SOCK`]). The row's control
//! PE sends socket 0 the row ([`ROW_OUT`] / [`ROW_IN`], east through the head's east half) and
//! takes the token back ([`TOK_OUT`] / [`TOK_IN`]); every socket column folds down its own chain
//! ([`FOLD`]).

use crate::kernels_cerebras::compile::abi::{Kernel, KernelBuild, Kernels, Value, params};
use crate::kernels_cerebras::compile::fabric::Endpoint;
use crate::kernels_cerebras::compile::floor::{Coord, Floor, FloorBuilder, Rect};
use crate::kernels_cerebras::compile::kernels::common::{
    LOOP_ROOT, LOOP_ROOT_HI, LOOP_ROOT_LO, hctl,
};
use crate::kernels_cerebras::compile::kernels::{Pe, word};
use crate::kernels_cerebras::compile::plan::Plan;
use crate::kernels_cerebras::compile::program::Program;
use crate::kernels_cerebras::compile::role::{Kind, PeRole, Place};
use crate::kernels_cerebras::compile::weights::{Copies, chunks};
use crate::kernels_cerebras::compile::wiring::{
    Class, Multicast, Path, Slot, Tree, Wiring, three_level,
};

use super::Block;

type R<T> = Result<T, String>;

/// Socket `k`'s PEs.
pub const SOCKETS: [Kind; 3] = [
    Kind::new("eta0", "eta_vm"),
    Kind::new("eta1", "eta_vm"),
    Kind::new("eta2", "eta_vm"),
];

/// The row east from the control PE into socket 0, the token back.
pub const ROW: Class = Class::new("EI");
pub const TOK: Class = Class::new("EO");
pub const ROW_OUT: Slot = Slot::io("eta_row_out");
pub const ROW_IN: Slot = Slot::io("eta_row_in");
pub const TOK_OUT: Slot = Slot::io("eta_tok_out");
pub const TOK_IN: Slot = Slot::io("eta_tok_in");

/// Socket `k`'s multicast along its row.
pub const SOCK: [Class; 3] = [Class::new("E0"), Class::new("E1"), Class::new("E2")];
pub const SOCK_SLOT: [Slot; 3] = [Slot::io("eta_s0"), Slot::io("eta_s1"), Slot::io("eta_s2")];

/// Each socket column's fold (the one class set: the columns share no PE).
pub const FOLD_L1: [Class; 2] = [Class::new("EFA"), Class::new("EFB")];
pub const FOLD_L2: [Class; 2] = Class::pair("EF2");
const FOLD_G1: usize = 8;
const FOLD_G2: usize = 9;
pub const FOLD_CAST: Class = Class::new("EFM");
pub const FOLD: Slot = Slot::reduce("eta_fold", false);

/// The interpreter's arenas a PE (`ops/vm_exec.csl`'s params; the engine places programs in them,
/// [`crate::kernels_cerebras::compile::emit::host::EtaLayout`]).
pub const WS: u32 = 11;
pub const NP: u32 = 128;
pub const NS: u32 = 64;
pub const CODE: u32 = 512;
pub const RTAB: u32 = 192;
pub const NB: u32 = 32;
pub const WB: u32 = 2;

params! {
    /// `eta_vm.csl`'s params.
    pub struct EtaVmParams { VR: u32, FAM: u32, SEATS: u32, WS: u32, NP: u32, NS: u32, CODE: u32, RTAB: u32, NB: u32, WB: u32 }
}

pub const ETA_VM: Kernel = Kernel {
    source: "eta_vm.csl",
    owns: &[
        "rcfg", "vcode", "vrtab", "vprog", "vbank", "vwbank", "emeta", "passes",
    ],
    params: EtaVmParams::NAMES,
    route_slots: 12,
    rcfg: Some(eta_rcfg),
};

/// The names the sockets export (every other kind has its dummy).
const SYMBOLS: &[(&str, &str)] = &[
    ("vcode", "u32"),
    ("vrtab", "u32"),
    ("vprog", "u32"),
    ("vbank", "u32"),
    ("vwbank", "u32"),
    ("emeta", "u32"),
    ("passes", "u32"),
];

/// The sockets east of the head (the head East's, with the token loop).
pub struct EtaSockets;

/// The sockets' rectangle: three columns east of the head, its rows.
pub fn rect(floor: &Floor) -> Option<Rect> {
    floor.eta
}

impl Block for EtaSockets {
    fn floor(&self, _plan: &Plan, b: &mut FloorBuilder) -> R<()> {
        let h = b.head.clone().ok_or("eta sockets: no head")?;
        let x0 = h.rect.x + h.rect.w;
        b.grow(x0 + 3, h.rect.y + h.rect.h);
        for y in h.rect.y..h.rect.y + h.rect.h {
            for (k, kind) in SOCKETS.iter().enumerate() {
                b.set_role(
                    Coord::new(x0 + k as u32, y),
                    PeRole::new(
                        *kind,
                        Place::Eta {
                            row: y - h.rect.y,
                            sock: k as u32,
                        },
                    ),
                );
            }
        }
        b.eta = Some(Rect::new(x0, h.rect.y, 3, h.rect.h));
        Ok(())
    }

    fn wire(&self, _plan: &Plan, floor: &Floor, w: &mut Wiring) -> R<()> {
        let e = floor.eta.ok_or("eta sockets: not placed")?;
        let ctl = floor
            .head
            .ctl_x()
            .ok_or("eta sockets: no head control column")?;
        for y in e.y..e.y + e.h {
            w.path(Path {
                pts: (ctl..=e.x).map(|x| Coord::new(x, y)).collect(),
                class: ROW,
                send: ROW_OUT,
                recv: ROW_IN,
            });
            w.path(Path {
                pts: (ctl..=e.x).rev().map(|x| Coord::new(x, y)).collect(),
                class: TOK,
                send: TOK_OUT,
                recv: TOK_IN,
            });
            for k in 0..3 {
                w.multicast(Multicast {
                    pts: (0..3).map(|i| Coord::new(e.x + i, y)).collect(),
                    src: k,
                    class: SOCK[k],
                    slot: SOCK_SLOT[k],
                });
            }
        }
        // (a three-level tree: half a two-level chain's latency over a socket column)
        for k in 0..3 {
            let pts: Vec<Coord> = (e.y..e.y + e.h).map(|y| Coord::new(e.x + k, y)).collect();
            let root = (e.h / 2) as usize;
            let parent = three_level(pts.len(), root, FOLD_G1, FOLD_G2);
            w.tree(Tree {
                pts,
                root,
                parent,
                colours: [FOLD_L1[0], FOLD_L1[1], FOLD_L2[0], FOLD_L2[1]],
                cast: FOLD_CAST,
                slot: FOLD,
            });
        }
        Ok(())
    }

    fn kernels(&self, prog: &Program, ks: &mut Kernels) -> R<()> {
        let plan = &prog.plan;
        if !plan.contract.token_loop {
            return Err("eta sockets: they want the token loop".into());
        }
        let vr = plan.partition.head.vocab_rows;
        for (k, kind) in SOCKETS.iter().enumerate() {
            ks.insert(
                *kind,
                KernelBuild::of(
                    &ETA_VM,
                    EtaVmParams {
                        VR: vr,
                        FAM: k as u32 + 1,
                        SEATS: plan.seats,
                        WS,
                        NP,
                        NS,
                        CODE,
                        RTAB,
                        NB,
                        WB,
                    },
                )?,
            );
        }
        for kind in [Kind::HEAD, Kind::HEAD_CTL] {
            let kb = ks.get_mut(&kind).ok_or("eta sockets: no head kernel")?;
            kb.params.set("NR", Value::Int(14));
            kb.route_slots = 14;
        }
        let ctl = ks
            .get_mut(&Kind::HEAD_CTL)
            .ok_or("eta sockets: no head control kernel")?;
        if ctl.params.get("TB").is_some() {
            return Err("eta sockets: the token bus holds the control PE's queue 5".into());
        }
        ctl.params.set("EVM", Value::Int(1));
        ctl.rcfg = Some(ctl_rcfg);
        Ok(())
    }

    fn symbols(&self) -> &'static [(&'static str, &'static str)] {
        SYMBOLS
    }

    fn bindings(&self, prog: &Program, out: &mut Copies) -> R<()> {
        let e = prog.floor.eta.ok_or("eta sockets: not placed")?;
        for (rb, re) in chunks(e.y, e.y + e.h, 64) {
            out.rcfg(Rect::new(e.x, rb, e.w, re - rb));
        }
        Ok(())
    }
}

/// A head control PE's words with the sockets: [`hctl`]'s, then on, the row's colour, the
/// token's.
fn ctl_rcfg(pe: &Pe) -> R<Vec<u32>> {
    let vr = pe.prog.plan.partition.head.vocab_rows;
    let mut w = hctl(pe, pe.at.y * vr, true)?;
    let row = pe
        .colour(ROW_OUT)
        .ok_or("eta sockets: no row path at the control PE")?;
    let tok = pe
        .colour(TOK_IN)
        .ok_or("eta sockets: no token path at the control PE")?;
    w.extend_from_slice(&[1, row, tok]);
    Ok(w)
}

/// A socket PE's words: the route table, then [iq2..iq8) (the next socket's multicast, the one
/// after's, the control PE's row (socket 0), the fold's level-1 / level-2 ins, its cast in), a
/// spare colour, [oq2..oq5) (this socket's multicast, the token (socket 0), the fold's send: a
/// member's chain or the root's cast), the fold role, the row's first vocabulary id.
fn eta_rcfg(pe: &Pe) -> R<Vec<u32>> {
    let Place::Eta { sock, .. } = pe.role().place else {
        return Err(format!("{:?}: an eta socket kernel off a socket PE", pe.at));
    };
    let k = sock as usize;
    let pk = pe.parks(5)?;
    let mc = |i: usize| {
        pe.colour(SOCK_SLOT[i])
            .ok_or_else(|| format!("{:?}: no socket {i} multicast", pe.at))
    };
    let (xa, xb, xo) = (mc((k + 1) % 3)?, mc((k + 2) % 3)?, mc(k)?);
    let (cin, cout) = if k == 0 {
        (
            pe.colour(ROW_IN).ok_or("eta sockets: no row at socket 0")?,
            pe.colour(TOK_OUT)
                .ok_or("eta sockets: no token path at socket 0")?,
        )
    } else {
        (pk[0], pk[4])
    };
    let cast = pe.c(FOLD_CAST)?;
    let (role, f1, f2, fc, fo) = match pe.io.slots.get(&FOLD) {
        Some(Endpoint::Root(r)) => {
            let role = LOOP_ROOT
                | if r.lo.is_some() { LOOP_ROOT_LO } else { 0 }
                | if r.hi.is_some() { LOOP_ROOT_HI } else { 0 };
            (
                role,
                r.lo.map_or(pk[1], word),
                r.hi.map_or(pk[2], word),
                pk[3],
                cast,
            )
        }
        Some(Endpoint::Member(m)) => (
            m.role,
            m.recv1.map_or(pk[1], word),
            m.recv2.map_or(pk[2], word),
            cast,
            word(m.send),
        ),
        e => return Err(format!("{:?}: eta fold slot {e:?}", pe.at)),
    };
    let finals = [xa, xb, cin, f1, f2, fc];
    let spare = pe.spare(&finals, &[13, 14, 17, 18, 19, 20])?;
    let vr = pe.prog.plan.partition.head.vocab_rows;
    let mut w = pe.routes(12)?;
    w.extend_from_slice(&[
        xa,
        xb,
        cin,
        f1,
        f2,
        fc,
        spare,
        xo,
        cout,
        fo,
        role,
        pe.at.y * vr,
    ]);
    Ok(w)
}
