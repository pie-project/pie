//! Step-boundary kernel plan hot-swap on a live [`Shell`].
//!
//! Enforces every continual-synthesis safety invariant before mutating any live
//! shard state:
//! 1. Step-boundary quiescence (`device.synchronize()` + zero airborne frames).
//! 2. Valid laminar `Cover` tree (`poem_ir::cover::verify_laminar`).
//! 3. Identical per-param weight `LayoutReq` & bounded Arena footprint
//!    (`poem_exec::reload::validate_reload`) — no mid-flight weight repacking
//!    or VRAM reallocation.
//! 4. Atomic swap of `(specs, trace, compiled, regions, derived metadata, rungs)`
//!    followed by selective re-arming of ONLY `plan.buckets_to_rearm` via
//!    [`Shell::rearm_bucket`].

use poem_compiler::CompiledModel;
use poem_exec::fire::clips::ClipRows;
use poem_exec::reload::{
    LoadedPackState, ReloadPlan, param_layouts_of, schedule_hash, validate_reload,
};
use poem_ir::{KernelSpec, Trace};

use crate::error::{Fault, Result};
use crate::exports::{
    Exports, Feeds, regions_lane_shifting, regions_launching_schedules, regions_shifting,
    regions_staging, stated_feeds,
};

use super::Shell;

impl Shell {
    /// Atomically hot-swaps this shard's active [`KernelSpec`] table, annotated
    /// `Trace`, `CompiledModel`, and synthesized [`crate::synth::Regions`] at a
    /// step boundary.
    ///
    /// If any invariant is violated (airborne work in flight, invalid laminar
    /// covers, changed weight `LayoutReq`, Arena growth past the existing
    /// reservation, or incompatible region/stream topology), returns `Err`
    /// without modifying `self`.
    pub fn reload_plan(
        &mut self,
        proposed_specs: Vec<KernelSpec>,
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
                    "ReloadPlan refused: {} frame(s) still airborne (reload must occur at a step boundary)",
                    self.airborne.count()
                ),
            });
        }

        // 2. Structural & laminar Cover validation.
        poem_ir::cover::verify_laminar(&proposed_trace.covers, proposed_trace.nodes.len())
            .map_err(|why| Fault::Unbound {
                what: format!("ReloadPlan refused: invalid laminar cover tree: {why}"),
            })?;
        if proposed_trace.params.len() != self.trace.params.len() {
            return Err(Fault::Unbound {
                what: format!(
                    "ReloadPlan refused: param count changed ({} -> {})",
                    self.trace.params.len(),
                    proposed_trace.params.len()
                ),
            });
        }
        if proposed_compiled.classes.classes.len() != self.compiled.classes.classes.len() {
            return Err(Fault::Unbound {
                what: format!(
                    "ReloadPlan refused: request class count changed ({} -> {})",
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
                    "ReloadPlan refused: stream/event topology grew ({}/{} -> {}/{})",
                    self.compiled.streams.streams,
                    self.compiled.streams.events,
                    proposed_compiled.streams.streams,
                    proposed_compiled.streams.events,
                ),
            });
        }

        // 3. Validate LayoutReq invariance, Arena ceiling, and full schedule plan.
        let current_digest = self.plan_digest();
        let current_schedule_hash = schedule_hash(
            current_digest,
            &self.trace,
            &self.compiled.arena,
            self.compiled.arena_forked.as_ref(),
            self.regions.fingerprint(),
        );
        let current_arena_bytes = self
            .arena
            .reserved_bytes()
            .saturating_sub(self.pools.own_rows_bytes());
        let mut current_layouts = param_layouts_of(&self.trace);
        if self.weights.all_resident() {
            // Every weight is already resident in VRAM on this shard, so a
            // newly synthesized cover requiring `DeviceResident` performs zero
            // mid-flight repacking or host-to-device migration.
            for (&param, &req) in &param_layouts_of(&proposed_trace) {
                if req == poem_ir::LayoutReq::DeviceResident {
                    current_layouts.entry(param).or_insert(req);
                }
            }
        }
        let current = LoadedPackState {
            digest: current_digest,
            schedule_hash: current_schedule_hash,
            arena_bytes: current_arena_bytes,
            param_layouts: current_layouts,
            armed_buckets: self.cache.armed_buckets(),
        };
        let proposed_regions_fp = proposed_regions.fingerprint();
        let plan = validate_reload(
            &current,
            &proposed_trace,
            &proposed_specs,
            &proposed_compiled.arena,
            proposed_compiled.arena_forked.as_ref(),
            proposed_regions_fp,
        )
        .map_err(|why| Fault::Unbound {
            what: why.to_string(),
        })?;

        // 4. Precompute all derived region & export tables before staging
        //    so any validation error leaves `self` completely untouched.
        let paging = self.pools.paging();
        let context = paging.pages_per_slot.saturating_mul(paging.page_size);
        let exports = Exports::of(
            &proposed_trace,
            &proposed_compiled,
            context,
            paging.page_size,
        )?;
        let feeds = Feeds::of(&proposed_trace, &proposed_compiled);
        if let Some(value) = feeds.unlanded.first() {
            return Err(Fault::Unbound {
                what: format!(
                    "ReloadPlan refused: value {} is an unlanded runtime input merge",
                    value.0
                ),
            });
        }
        let next_stated_feeds = stated_feeds(&proposed_trace, &feeds.ragged);
        let next_shifted = regions_shifting(&proposed_trace, &proposed_compiled, &[]);
        let next_lane_shifted = regions_lane_shifting(&proposed_trace, &proposed_compiled);
        let next_staging = regions_staging(&proposed_trace, &proposed_compiled);
        let next_schedule_readers =
            regions_launching_schedules(&proposed_trace, &proposed_compiled);
        let next_rungs =
            super::load::activation_rungs(&proposed_trace, &self.budgets, &proposed_compiled)?;

        // 5. Stage the new schedule transactionally: park existing armed CUDA
        //    Graph bodies and swap every field while retaining the previous
        //    state so any re-arm failure rolls back cleanly to 100% pre-reload.
        let (launch_ns, cached_gbps) = self.packs.device_rates();
        let mut pack_specs = proposed_specs.clone();
        for builtin in crate::specs() {
            if !builtin.symbol.starts_with("fused.")
                && matches!(builtin.impl_, poem_ir::KernelImpl::PoemConfigure(_))
                && !pack_specs.iter().any(|s| s.symbol == builtin.symbol)
            {
                pack_specs.push(builtin.clone());
            }
        }
        let next_packs = crate::plugins::LoadedPacks::load_with_rates(
            &self.device,
            &proposed_trace,
            poem_compiler::kernels::builtin_patterns(crate::KERNEL_TARGET),
            &pack_specs,
            launch_ns,
            cached_gbps,
        )?;
        let old_specs = std::mem::replace(&mut self.specs, proposed_specs);
        let old_packs = std::mem::replace(&mut self.packs, next_packs);
        let old_trace = std::mem::replace(&mut self.trace, proposed_trace);
        let old_voxel_blocks = std::mem::take(&mut self.voxel_blocks);
        let old_grid_makers = std::mem::replace(
            &mut self.grid_makers,
            crate::voxels::grid_makers(&self.trace),
        );
        let old_compiled = std::mem::replace(&mut self.compiled, proposed_compiled);
        let clip_rows = ClipRows::of(&self.trace, &self.compiled.classes);
        let old_clip_rows = std::mem::replace(&mut self.clip_rows, clip_rows);
        self.held_rows.clear();
        let old_regions = std::mem::replace(&mut self.regions, proposed_regions);
        let old_exports = std::mem::replace(&mut self.exports, exports);
        let old_feeds = std::mem::replace(&mut self.feeds, feeds);
        let old_stated_feeds = std::mem::replace(&mut self.stated_feeds, next_stated_feeds);
        let old_shifted = std::mem::replace(&mut self.shifted, next_shifted);
        let old_lane_shifted = std::mem::replace(&mut self.lane_shifted, next_lane_shifted);
        let old_staging = std::mem::replace(&mut self.staging, next_staging);
        let old_schedule_readers =
            std::mem::replace(&mut self.schedule_readers, next_schedule_readers);
        let old_rungs = self.arena.replace_rungs(next_rungs);
        let old_segments = std::mem::take(&mut self.segments);
        let old_windows_memo = std::mem::take(&mut self.windows_memo);
        let old_bodies_took = self.bodies_took;
        let old_bodies_mem = self.bodies_mem;
        let parked_bodies = self.cache.park_buckets(&plan.buckets_to_rearm);

        // 6. Selectively re-arm ONLY the affected buckets; rollback atomically on error.
        for &bucket in &plan.buckets_to_rearm {
            if let Err(fault) = self.rearm_bucket(bucket) {
                let _ = self.device.synchronize();
                self.specs = old_specs;
                self.packs = old_packs;
                self.trace = old_trace;
                self.voxel_blocks = old_voxel_blocks;
                self.grid_makers = old_grid_makers;
                self.compiled = old_compiled;
                self.clip_rows = old_clip_rows;
                self.regions = old_regions;
                self.exports = old_exports;
                self.feeds = old_feeds;
                self.stated_feeds = old_stated_feeds;
                self.shifted = old_shifted;
                self.lane_shifted = old_lane_shifted;
                self.staging = old_staging;
                self.schedule_readers = old_schedule_readers;
                let _ = self.arena.replace_rungs(old_rungs);
                self.segments = old_segments;
                self.windows_memo = old_windows_memo;
                self.bodies_took = old_bodies_took;
                self.bodies_mem = old_bodies_mem;
                self.cache.restore_buckets(parked_bodies);
                tracing::warn!(
                    bucket,
                    error = %fault,
                    "ReloadPlan re-arm failed; rolled back atomically to previous schedule"
                );
                return Err(fault);
            }
        }

        // Commit succeeded: drop parked pre-reload bodies and old state.
        drop(parked_bodies);
        tracing::info!(
            digest = %plan.cover_fingerprint,
            rearmed = ?plan.buckets_to_rearm,
            arena_bytes = plan.new_arena_bytes,
            "ReloadPlan committed at step boundary"
        );
        Ok(plan)
    }
}
