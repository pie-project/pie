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
use poem_ir::{Binding, Cover, Trace};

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
                    if let Ok(forms) = crate::synth::forms(self.values(), &cover.ins, reads, |v| {
                        Some(self.tensor(v).dtype)
                    }) && self.region_kernel(key, width, &forms).is_none()
                    {
                        continue;
                    }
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
