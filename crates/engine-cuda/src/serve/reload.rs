//! Step-boundary `.piepack` hot-swap on a live [`Shell`] (Poem 3.0 Phase 4).
//!
//! Enforces every continual-synthesis safety invariant before mutating any live
//! shard state:
//! 1. Step-boundary quiescence (`device.synchronize()` + zero airborne frames).
//! 2. Valid laminar `Cover` tree (`poem_ir::cover::verify_laminar`).
//! 3. Identical per-param weight `LayoutReq` & bounded Arena footprint
//!    (`poem_exec::reload::validate_reload`) — no mid-flight weight repacking
//!    or VRAM reallocation.
//! 4. Atomic swap of `(pack, trace, compiled, regions, derived metadata, rungs)`
//!    followed by selective re-arming of ONLY `plan.buckets_to_rearm` via
//!    [`Shell::rearm_bucket`].

use poem_compiler::CompiledModel;
use poem_exec::reload::{LoadedPackState, ReloadPlan, param_layouts_of, validate_reload};
use poem_ir::{Piepack, Trace};

use crate::error::{Fault, Result};
use crate::exports::{
    Exports, Feeds, regions_lane_shifting, regions_launching_schedules, regions_shifting,
    regions_staging, stated_feeds,
};

use super::Shell;

impl Shell {
    /// Atomically hot-swaps this shard's active `.piepack`, annotated `Trace`,
    /// `CompiledModel`, and synthesized [`crate::synth::Regions`] at a step
    /// boundary.
    ///
    /// If any invariant is violated (airborne work in flight, invalid laminar
    /// covers, changed weight `LayoutReq`, Arena growth past the existing
    /// reservation, or incompatible region/stream topology), returns `Err`
    /// without modifying `self`.
    pub fn reload_piepack(
        &mut self,
        proposed_pack: Piepack,
        proposed_trace: Trace,
        proposed_compiled: CompiledModel,
        proposed_regions: crate::synth::Regions,
    ) -> Result<ReloadPlan> {
        // 1. Step-boundary quiescence: drain device stream and confirm no
        //    airborne frames remain in flight.
        self.device.synchronize()?;
        if self.airborne.count() > 0 {
            return Err(Fault::Unbound {
                what: format!(
                    "ReloadPiepack refused: {} frame(s) still airborne (reload must occur at a step boundary)",
                    self.airborne.count()
                ),
            });
        }

        // 2. Structural & laminar Cover validation.
        poem_ir::cover::verify_laminar(&proposed_trace.covers, proposed_trace.nodes.len())
            .map_err(|why| Fault::Unbound {
                what: format!("ReloadPiepack refused: invalid laminar cover tree: {why}"),
            })?;
        if proposed_trace.params.len() != self.trace.params.len() {
            return Err(Fault::Unbound {
                what: format!(
                    "ReloadPiepack refused: param count changed ({} -> {})",
                    self.trace.params.len(),
                    proposed_trace.params.len()
                ),
            });
        }
        if proposed_compiled.classes.classes.len() != self.compiled.classes.classes.len() {
            return Err(Fault::Unbound {
                what: format!(
                    "ReloadPiepack refused: request class count changed ({} -> {})",
                    self.compiled.classes.classes.len(),
                    proposed_compiled.classes.classes.len()
                ),
            });
        }
        if proposed_compiled.streams.streams > self.compiled.streams.streams
            || proposed_compiled.streams.events > self.compiled.streams.events
        {
            return Err(Fault::Unbound {
                what: format!(
                    "ReloadPiepack refused: stream/event topology grew ({}/{} -> {}/{})",
                    self.compiled.streams.streams,
                    self.compiled.streams.events,
                    proposed_compiled.streams.streams,
                    proposed_compiled.streams.events,
                ),
            });
        }

        // 3. Validate LayoutReq invariance, Arena ceiling, and bucket plan.
        let current_digest = self.pack.digest().map_err(|why| Fault::Unbound {
            what: format!("ReloadPiepack failed to digest active pack: {why}"),
        })?;
        let current_arena_bytes = self
            .arena
            .reserved_bytes()
            .saturating_sub(self.pools.own_rows_bytes());
        let current = LoadedPackState {
            digest: current_digest,
            arena_bytes: current_arena_bytes,
            param_layouts: param_layouts_of(&self.trace),
            armed_buckets: self.cache.armed_buckets(),
        };
        let proposed_forked_bytes = proposed_compiled
            .arena_forked
            .as_ref()
            .map_or(0, |forked| forked.bytes);
        let proposed_arena_bytes = proposed_compiled.arena.bytes.max(proposed_forked_bytes);
        let plan = validate_reload(
            &current,
            &proposed_trace,
            &proposed_pack,
            proposed_arena_bytes,
        )
        .map_err(|why| Fault::Unbound {
            what: why.to_string(),
        })?;

        // 4. Precompute all derived region & export tables before committing
        //    so any error leaves `self` completely untouched.
        let paging = self.pools.paging();
        let context = paging.pages_per_slot.saturating_mul(paging.page_size);
        let exports = Exports::of(&proposed_trace, &proposed_compiled, context, paging.page_size)?;
        let feeds = Feeds::of(&proposed_trace, &proposed_compiled);
        if let Some(value) = feeds.unlanded.first() {
            return Err(Fault::Unbound {
                what: format!(
                    "ReloadPiepack refused: value {} is an unlanded runtime input merge",
                    value.0
                ),
            });
        }
        let next_stated_feeds = stated_feeds(&proposed_trace, &feeds.ragged);
        let next_shifted = regions_shifting(&proposed_trace, &proposed_compiled);
        let next_lane_shifted = regions_lane_shifting(&proposed_trace, &proposed_compiled);
        let next_staging = regions_staging(&proposed_trace, &proposed_compiled);
        let next_schedule_readers =
            regions_launching_schedules(&proposed_trace, &proposed_compiled);
        let next_rungs =
            super::load::activation_rungs(&proposed_trace, &self.budgets, &proposed_compiled)?;

        // 5. Commit atomically.
        self.pack = proposed_pack;
        self.trace = proposed_trace;
        self.compiled = proposed_compiled;
        self.regions = proposed_regions;
        self.exports = exports;
        self.feeds = feeds;
        self.stated_feeds = next_stated_feeds;
        self.shifted = next_shifted;
        self.lane_shifted = next_lane_shifted;
        self.staging = next_staging;
        self.schedule_readers = next_schedule_readers;
        self.arena.replace_rungs(next_rungs);
        self.segments.clear();
        self.windows_memo.clear();

        // 6. Selectively re-arm ONLY the buckets affected by the digest bump.
        for &bucket in &plan.buckets_to_rearm {
            self.rearm_bucket(bucket)?;
        }

        tracing::info!(
            digest = %plan.cover_fingerprint,
            rearmed = ?plan.buckets_to_rearm,
            arena_bytes = plan.new_arena_bytes,
            "ReloadPiepack committed at step boundary"
        );
        Ok(plan)
    }
}
