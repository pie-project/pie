//! Non-destructive Laminar `Cover` Dispatcher for CUDA and ROCm (v6).
//!
//! Dispatches `Cover` realizations directly from their match-time [`Binding`]:
//! - `Binding::SynthRegion(key)` -> synthesized row kernel (`Run::region`)
//! - `Binding::SynthAnchored(key)` -> contraction + epilogue (`Run::anchored`)
//! - `Binding::SynthEpilogue(key)` -> landed-product epilogue (`Run::epilogue`)
//! - `Binding::Pack(_)` -> Tier-1 `.poem` `configure(call, dev)` + NVRTC/HIPRTC
//!   JIT plan or Tier-2 `.so` escape hatch via [`crate::plugins::LoadedPacks`].
//!
//! Zero legacy `try_pack_cover` arms exist here; returning `Ok(false)` lets
//! `poem_exec::fire::walk` automatically descend the laminar `Cover` tree to
//! child covers or Layer-0 Reference Floor primitive leaves.

use poem_exec::KernelError;
use poem_ir::{Binding, Cover, Trace, ValueId};

use crate::run::Run;

impl Run<'_> {
    pub(super) fn dispatch_cover(
        &mut self,
        trace: &Trace,
        cover: &Cover,
        rows: u32,
    ) -> Result<bool, KernelError> {
        let start = cover.span.start as usize;
        let end = cover.span.end as usize;
        let Some(nodes) = trace.nodes.get(start..end) else {
            return Ok(false);
        };
        if nodes.is_empty() {
            return Ok(false);
        }
        let cover_id = trace
            .covers
            .iter()
            .position(|c| c.span == cover.span)
            .map_or(poem_ir::CoverId(0), |i| poem_ir::CoverId(i as u32));
        // Mirror `Run::enter` so EP received-row state is accurate for the cover.
        self.enter(&nodes[0]);
        let capturing = crate::device::alloc::is_capturing(self.ctx().stream());

        for cand in &cover.candidates {
            // Axiom 4.1: never execute an EagerOnly (HostLiveRows) realization
            // inside a captured CUDA/HIP Graph; fall back to the next CaptureSafe
            // candidate or descend the laminar tree.
            if capturing && cand.mode == poem_ir::ExecCapability::EagerOnly {
                continue;
            }
            if !cand.guard.matches_rows(rows) {
                continue;
            }
            match cand.binding {
                Binding::SynthRegion(key) => {
                    let (reads, width) = cand
                        .synth
                        .as_ref()
                        .map_or((&[][..], 0u32), |s| (s.reads.as_slice(), s.width));
                    let ran = if cover.outs.first().is_some_and(|out| self.lane_shaped(*out)) {
                        self.unseated(|| self.region(&cover.ins, reads, width, key, &cover.outs))
                    } else {
                        self.region(&cover.ins, reads, width, key, &cover.outs)
                    };
                    ran.map_err(crate::error::kernel)?;
                    self.walked(&nodes[0]);
                    return Ok(true);
                }
                #[cfg(not(feature = "rocm"))]
                Binding::SynthAnchored(key) if cover.ins.len() >= 2 => {
                    let cache = cand.synth.as_ref().and_then(|s| s.cache);
                    self.anchored(
                        cover.ins[0],
                        cover.ins[1],
                        &cover.ins[2..],
                        key,
                        &cover.outs,
                        cache,
                    )
                    .map_err(crate::error::kernel)?;
                    self.walked(&nodes[0]);
                    return Ok(true);
                }
                #[cfg(not(feature = "rocm"))]
                Binding::SynthEpilogue(key) if !cover.ins.is_empty() => {
                    let cache = cand.synth.as_ref().and_then(|s| s.cache);
                    self.epilogue(cover.ins[0], &cover.ins[1..], key, &cover.outs, cache)
                        .map_err(crate::error::kernel)?;
                    self.walked(&nodes[0]);
                    return Ok(true);
                }
                Binding::Pack(_) => {
                    if let Some(packs) = self.loaded_packs()
                        && let Some(ran) = packs.try_dispatch(self, cover_id, cand, rows)?
                    {
                        if ran {
                            self.walked(&nodes[0]);
                            return Ok(true);
                        }
                        continue;
                    }
                }
                _ => {}
            }
        }
        Ok(false)
    }
}

#[cfg(not(feature = "rocm"))]
#[allow(dead_code)]
#[derive(Clone, Copy)]
pub(super) struct HcGatesSpec {
    pub(super) normed: ValueId,
    pub(super) streams: ValueId,
    pub(super) scale: ValueId,
    pub(super) base: ValueId,
    pub(super) stream_count: u32,
    pub(super) gate_eps: f32,
    pub(super) alpha: f32,
    pub(super) sinkhorn: u32,
    pub(super) comb: bool,
    pub(super) x: ValueId,
    pub(super) post_mix: ValueId,
    pub(super) comb_mix: ValueId,
}

#[cfg(not(feature = "rocm"))]
#[allow(dead_code)]
#[derive(Clone, Copy)]
pub(super) enum GluOrRelu2 {
    Glu(poem_ir::GluMatch),
    Relu2 { x: ValueId, y: ValueId },
}

#[derive(Clone, Copy)]
#[allow(dead_code)]
pub(super) struct MoeGateAddSpec {
    pub(super) routed: ValueId,
    pub(super) shared: ValueId,
    pub(super) gate: ValueId,
    pub(super) y: ValueId,
}

#[cfg(feature = "rocm")]
#[allow(dead_code)]
pub(super) fn decode_moe_sigmoid_gate_add(nodes: &[poem_ir::Node]) -> Option<MoeGateAddSpec> {
    use poem_ir::{Elemwise, Node, Operation};
    let [
        Node {
            op: Operation::Elemwise(Elemwise::Cast { x: routed, y: rf }),
            ..
        },
        Node {
            op: Operation::Elemwise(Elemwise::Cast { x: shared, y: sf }),
            ..
        },
        Node {
            op: Operation::Elemwise(Elemwise::Cast { x: gate, y: gf }),
            ..
        },
        Node {
            op: Operation::Elemwise(Elemwise::Unary {
                x: sig_in,
                op: poem_ir::UnaryOp::Sigmoid,
                y: sig,
            }),
            ..
        },
        Node {
            op: Operation::Elemwise(Elemwise::Binary {
                x: m0,
                y: m1,
                op: poem_ir::BinaryOp::Mul,
                z: gs,
            }),
            ..
        },
        Node {
            op: Operation::Elemwise(Elemwise::Binary {
                x: a0,
                y: a1,
                op: poem_ir::BinaryOp::Add,
                z: sum,
            }),
            ..
        },
        Node {
            op: Operation::Elemwise(Elemwise::Cast { x: c_in, y }),
            ..
        },
    ] = nodes
    else {
        return None;
    };
    if sig_in == gf && m0 == sig && m1 == sf && a0 == rf && a1 == gs && c_in == sum {
        Some(MoeGateAddSpec {
            routed: *routed,
            shared: *shared,
            gate: *gate,
            y: *y,
        })
    } else {
        None
    }
}
