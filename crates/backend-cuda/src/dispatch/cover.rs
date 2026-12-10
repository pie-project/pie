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
        let mut missing_region = None;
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
                    }) && self
                        .region_kernel(key, width, &forms, &cover.outs)
                        .is_none()
                    {
                        missing_region.get_or_insert(key);
                        continue;
                    }
                    let ran = if cover
                        .outs
                        .first()
                        .is_some_and(|out| self.unwindowed_shaped(*out))
                    {
                        self.unseated(|| self.region(&cover.ins, reads, width, key, &cover.outs))
                    } else {
                        self.region(&cover.ins, reads, width, key, &cover.outs)
                    };
                    ran.map_err(crate::error::kernel)?;
                    return Ok(true);
                }
                #[cfg(not(feature = "rocm"))]
                Binding::SynthAnchored(key) if cover.ins.len() >= 2 => {
                    let scaled = cover
                        .outs
                        .first()
                        .is_some_and(|out| self.scaled_shaped(*out));
                    let run_anchored = |this: &mut Self| -> Result<(), crate::kernels_cuda::Error> {
                        if this.anchored_split_rows(nodes, &cover.outs)? {
                            return Ok(());
                        }
                        let cache = cand.synth.as_ref().and_then(|s| s.cache);
                        this.anchored(
                            cover.ins[0],
                            cover.ins[1],
                            &cover.ins[2..],
                            key,
                            &cover.outs,
                            cache,
                        )
                    };
                    let ran = if scaled {
                        self.unseated_mut(run_anchored)
                    } else {
                        run_anchored(self)
                    };
                    ran.map_err(crate::error::kernel)?;
                    return Ok(true);
                }
                #[cfg(not(feature = "rocm"))]
                Binding::SynthEpilogue(key) if !cover.ins.is_empty() => {
                    let cache = cand.synth.as_ref().and_then(|s| s.cache);
                    let scaled = cover
                        .outs
                        .first()
                        .is_some_and(|out| self.scaled_shaped(*out));
                    let ran = if scaled {
                        self.unseated_mut(|this| {
                            this.epilogue(cover.ins[0], &cover.ins[1..], key, &cover.outs, cache)
                        })
                    } else {
                        self.epilogue(cover.ins[0], &cover.ins[1..], key, &cover.outs, cache)
                    };
                    ran.map_err(crate::error::kernel)?;
                    return Ok(true);
                }
                Binding::Pack(_) => {
                    if self.resolving_builtins_on() && nodes.iter().all(|n| self.runs_node(n)) {
                        continue;
                    }
                    if let Some(packs) = self.loaded_packs()
                        && let Some(ran) = packs.try_dispatch(self, cover_id, cand, rows)?
                    {
                        if ran {
                            return Ok(true);
                        }
                        continue;
                    }
                }
                _ => {}
            }
        }
        // A region the compiler took whole cut its interior values' arena
        // slots, so the laminar walk below would read a value with no slot:
        // refuse the cover by name instead of descending into it.
        if let Some(key) = missing_region {
            let span = cover.span.start..cover.span.end;
            let cut = trace.values.iter().enumerate().any(|(v, decl)| {
                matches!(decl.def, poem_ir::Def::Op(n) if span.contains(&n))
                    && !cover.outs.contains(&poem_ir::ValueId(v as u32))
                    && !self.resolvable(poem_ir::ValueId(v as u32))
            });
            if cut {
                return Err(KernelError::Backend {
                    op: "synth.region",
                    detail: format!(
                        "synthesized region {key:#x} is not loaded and the plan cut \
                         its interior values' slots, so its ops cannot run in its place"
                    ),
                });
            }
        }
        Ok(false)
    }
}
