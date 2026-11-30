//! Canonical uncovered-subgraph profiler (Poem 3.0 Phase 4).
//!
//! Scans `Trace::nodes` outside top-level `Trace::covers` (grouping maximal
//! contiguous runs sharing the same `(guard, layer)`), computes a deterministic
//! canonical structural hash over each run's op names and operand shapes/dtypes,
//! and ranks recurring uncovered subgraphs as continual-synthesis candidates.

use std::collections::BTreeMap;
use std::ops::Range;

use poem_ir::{Dim, Operands, Trace, Ty};

/// A ranked recurring uncovered subgraph discovered across a [`Trace`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UncoveredHotspot {
    /// Deterministic 64-bit structural signature hash (op names + shapes/dtypes).
    pub signature: u64,
    /// Sequence of primitive op names in this uncovered run.
    pub op_names: Vec<&'static str>,
    /// Contiguous node spans in `Trace::nodes` sharing this signature.
    pub occurrences: Vec<Range<u32>>,
}

impl UncoveredHotspot {
    /// Total primitive node count covered if this hotspot is synthesized.
    #[must_use]
    pub fn total_ops(&self) -> usize {
        self.op_names.len() * self.occurrences.len()
    }
}

/// Profiles `trace` for contiguous uncovered primitive runs of length `>= min_ops`,
/// returning recurring hotspots ranked by total primitive ops descending (tie-broken
/// deterministically by signature).
#[must_use]
pub fn profile_uncovered(trace: &Trace, min_ops: usize) -> Vec<UncoveredHotspot> {
    let min_ops = min_ops.max(1);
    let n = trace.nodes.len();
    let covered = poem_ir::cover::cover_of_node(&trace.covers, n);

    let mut buckets: BTreeMap<u64, (Vec<&'static str>, Vec<Range<u32>>)> = BTreeMap::new();
    let mut i = 0usize;
    while i < n {
        if covered[i].is_some() {
            i += 1;
            continue;
        }
        let guard = &trace.nodes[i].guard;
        let layer = trace.nodes[i].layer;
        let start = i;
        i += 1;
        while i < n
            && covered[i].is_none()
            && trace.nodes[i].guard == *guard
            && trace.nodes[i].layer == layer
        {
            i += 1;
        }
        let len = i - start;
        if len < min_ops {
            continue;
        }
        let span = (start as u32)..(i as u32);
        let sig = hash_span(trace, &span);
        let ops: Vec<&'static str> = (start..i).map(|k| trace.nodes[k].op.name()).collect();
        let entry = buckets.entry(sig).or_insert_with(|| (ops, Vec::new()));
        entry.1.push(span);
    }

    let mut hotspots: Vec<UncoveredHotspot> = buckets
        .into_iter()
        .map(|(signature, (op_names, occurrences))| UncoveredHotspot {
            signature,
            op_names,
            occurrences,
        })
        .collect();
    hotspots.sort_by(|a, b| {
        b.total_ops()
            .cmp(&a.total_ops())
            .then_with(|| a.signature.cmp(&b.signature))
    });
    hotspots
}

fn fnv_mix(mut h: u64, bytes: &[u8]) -> u64 {
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

fn hash_ty(mut h: u64, ty: &Ty) -> u64 {
    match ty {
        Ty::Tensor { shape, dtype } => {
            h = fnv_mix(h, b"T");
            h = fnv_mix(h, &[*dtype as u8]);
            h = fnv_mix(h, &(shape.len() as u32).to_le_bytes());
            for dim in shape {
                match *dim {
                    Dim::Const(c) => {
                        h = fnv_mix(h, &[1]);
                        h = fnv_mix(h, &c.to_le_bytes());
                    }
                    Dim::Tokens => h = fnv_mix(h, &[2]),
                    Dim::TokensTimes(k) => {
                        h = fnv_mix(h, &[3]);
                        h = fnv_mix(h, &k.to_le_bytes());
                    }
                    Dim::Lanes => h = fnv_mix(h, &[4]),
                    Dim::LanesPlus(k) => {
                        h = fnv_mix(h, &[5]);
                        h = fnv_mix(h, &k.to_le_bytes());
                    }
                    Dim::Readouts => h = fnv_mix(h, &[6]),
                    Dim::Patches => h = fnv_mix(h, &[7]),
                    Dim::Images => h = fnv_mix(h, &[8]),
                    Dim::ImagesPlus(k) => {
                        h = fnv_mix(h, &[9]);
                        h = fnv_mix(h, &k.to_le_bytes());
                    }
                    Dim::Voxels => h = fnv_mix(h, &[10]),
                    Dim::VoxelsScaled(a, b) => {
                        h = fnv_mix(h, &[11]);
                        h = fnv_mix(h, &a.to_le_bytes());
                        h = fnv_mix(h, &b.to_le_bytes());
                    }
                    Dim::Clips => h = fnv_mix(h, &[12]),
                    Dim::ClipsPlus(k) => {
                        h = fnv_mix(h, &[13]);
                        h = fnv_mix(h, &k.to_le_bytes());
                    }
                    Dim::Capturing => h = fnv_mix(h, &[14]),
                    Dim::ContextTimes(k) => {
                        h = fnv_mix(h, &[15]);
                        h = fnv_mix(h, &k.to_le_bytes());
                    }
                    Dim::ContextPages => h = fnv_mix(h, &[16]),
                    Dim::Ragged { axis, num, den } => {
                        h = fnv_mix(h, &[17, axis.0]);
                        h = fnv_mix(h, &num.to_le_bytes());
                        h = fnv_mix(h, &den.to_le_bytes());
                    }
                }
            }
            h
        }
        Ty::Struct(kind) => fnv_mix(h, &[*kind as u8, b'S']),
    }
}

fn hash_span(trace: &Trace, span: &Range<u32>) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    let mut ins = Vec::new();
    let mut outs = Vec::new();
    for idx in span.start..span.end {
        let op = &trace.nodes[idx as usize].op;
        h = fnv_mix(h, op.name().as_bytes());
        h = fnv_mix(h, &[0xff]);
        ins.clear();
        op.inputs(&mut ins);
        h = fnv_mix(h, &(ins.len() as u32).to_le_bytes());
        for &v in &ins {
            if let Some(decl) = trace.values.get(v.0 as usize) {
                h = hash_ty(h, &decl.ty);
            }
        }
        outs.clear();
        op.outputs(&mut outs);
        h = fnv_mix(h, &(outs.len() as u32).to_le_bytes());
        for &v in &outs {
            if let Some(decl) = trace.values.get(v.0 as usize) {
                h = hash_ty(h, &decl.ty);
            }
        }
    }
    h
}

#[cfg(test)]
mod tests {
    use super::*;
    use poem::{Dtype, ForwardHybrid, Input, Platform, StateRows, Weight, ops, trace_hybrid};
    use poem_ir::{Binding, BindingId, Cover, ExecCapability, Realization, RealizeGuard};

    struct TwoLayerElemwise;

    impl ForwardHybrid for TwoLayerElemwise {
        fn states(&self) -> StateRows {
            StateRows::new()
        }

        fn forward(&self, inputs: Input) {
            let mut x = inputs.input("x", Dtype::Bf16, poem_ir::InputAxis::Row, 64, None);
            for l in 0..2 {
                let w = Weight::sym(format!("w{l}"), [64], Dtype::Bf16);
                let a = ops::elemwise::silu(&x);
                x = ops::elemwise::rmsnorm(&a, &w, 1e-6);
            }
            poem::output("out", &x, None);
        }
    }

    #[test]
    fn profiles_uncovered_runs_and_drops_them_once_covered() {
        let mut trace = trace_hybrid("profile_test", &TwoLayerElemwise, Platform::Cuda);
        // Tag layers 0 and 1 so each layer's [silu, rmsnorm] forms an identical hotspot.
        let half = trace.nodes.len() / 2;
        for (i, n) in trace.nodes.iter_mut().enumerate() {
            n.layer = Some(if i < half { 0 } else { 1 });
        }

        let before = profile_uncovered(&trace, 2);
        assert_eq!(before.len(), 1);
        assert_eq!(before[0].op_names[0], "elemwise.act");
        assert_eq!(before[0].op_names.len(), half);
        assert_eq!(
            before[0].occurrences,
            vec![0..(half as u32), (half as u32)..((2 * half) as u32)]
        );
        assert_eq!(before[0].total_ops(), 2 * half);

        // Attach a Cover over layer 0 -> only layer 1 remains uncovered.
        trace.covers.push(Cover {
            span: 0..(half as u32),
            children: vec![],
            ins: vec![],
            outs: vec![],
            candidates: vec![Realization {
                guard: RealizeGuard::Unconditional,
                mode: ExecCapability::CaptureSafe,
                binding: Binding::Pack(BindingId(0)),
                may_decline: false,
                scratch: Default::default(),
                aliases: vec![],
                layout_reqs: vec![],
                synth: None,
                call: None,
                cost_us: 1.0,
            }],
        });

        let after = profile_uncovered(&trace, 2);
        assert_eq!(after.len(), 1);
        assert_eq!(
            after[0].occurrences,
            vec![(half as u32)..((2 * half) as u32)]
        );
    }
}
