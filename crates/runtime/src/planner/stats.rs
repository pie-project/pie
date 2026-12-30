use std::sync::atomic::AtomicU64;

#[derive(Debug, Default)]
pub struct PlannerStats {
    /// Plan passes run (`ResidencyPlanner::plan`).
    pub plan_passes: AtomicU64,
    /// Their time, in total and by power of two of microseconds (bucket
    /// `i` holds passes under `2^i` us): a pass's cost, mean and tail, said
    /// by the planner's census ([`Self::pass_census`]).
    pub plan_pass_us: AtomicU64,
    pub plan_pass_buckets: [AtomicU64; 24],
    /// Fires landed: state settled, so a victim whose move found nothing
    /// (its state still settling) may find something now.
    pub fires_landed: AtomicU64,
    /// Waits served past 100 ms, by what woke the pass that served them:
    /// the room signal, a poke, the beat, a call.
    pub long_waits: [AtomicU64; 4],
    pub parks: AtomicU64,
    pub serves: AtomicU64,
    pub evictions_started: AtomicU64,
    pub eviction_deferrals: AtomicU64,
    pub evictions: AtomicU64,
    pub eviction_rollbacks: AtomicU64,
    pub restores: AtomicU64,
    pub starvation_restarts: AtomicU64,
    /// Passes that chose a wait only something in flight could end, with
    /// nothing in flight: each a planner bug, said as one
    /// ([`super::ResidencyPlanner::plan_ended`]).
    pub quiet_waits: AtomicU64,
    /// Steps a pass forced by the simulation's check took on a settled
    /// step: a wake the planner was never given.
    #[cfg(test)]
    /// Settled passes that found a head waiting with nothing in flight,
    /// each time it was found again, said or not
    /// ([`super::ResidencyPlanner::dump_stall`]).
    pub stuck_settles: AtomicU64,
    /// Settled passes that found a head waiting with nothing in flight,
    /// each time it was found again, said or not
    /// ([`super::ResidencyPlanner::dump_stall`]).
    pub stuck_settles: AtomicU64,
    /// Passes forced to plan a stuck head's whole need on the map
    /// ([`super::ResidencyPlanner::force_moves`]).
    pub forced_passes: AtomicU64,
    /// Restores refused again on the room their last refusal left
    /// ([`super::ResidencyPlanner::requeue_restore_roles`]).
    pub refusal_repeats: AtomicU64,
    /// Set while a pass builds the occupancy map of named processes
    /// (`chunk_occupants`); the pass is then counted among `map_passes`.
    pub map_built: std::sync::atomic::AtomicBool,
    /// Passes that built the occupancy map, and their total microseconds:
    /// beside every pass's (`pass_census`).
    pub map_passes: AtomicU64,
    /// Occupancy maps read from the cache, the pool and candidates
    /// unchanged since they were built ([`super::ResidencyPlanner::occupants`]).
    pub map_cache_hits: AtomicU64,
    /// Wakes on a generation the last no-step pass ended on: skipped, no
    /// pass run ([`super::ResidencyPlanner::settled_at`]).
    pub skipped_wakes: AtomicU64,
    pub map_pass_us: AtomicU64,
    /// Plans that ended with the queue's head unserved and nothing in
    /// flight to wake them, each named once per head and room change
    /// ([`super::ResidencyPlanner::dump_stall`]).
    pub stall_dumps: AtomicU64,
}

impl PlannerStats {
    /// Counts a plan pass of `us` microseconds.
    pub(super) fn pass_took(&self, us: u64) {
        use std::sync::atomic::Ordering::Relaxed;
        self.plan_pass_us.fetch_add(us, Relaxed);
        if self.map_built.swap(false, Relaxed) {
            self.map_passes.fetch_add(1, Relaxed);
            self.map_pass_us.fetch_add(us, Relaxed);
        }
        let bucket = (u64::BITS - us.leading_zeros()) as usize;
        if let Some(count) = self
            .plan_pass_buckets
            .get(bucket.min(self.plan_pass_buckets.len() - 1))
        {
            count.fetch_add(1, Relaxed);
        }
    }

    /// Passes so far, their total time in microseconds, their mean, and
    /// the bound under which 99 of each 100 fell (a power of two of
    /// microseconds).
    #[must_use]
    pub fn pass_census(&self) -> (u64, u64, u64, u64) {
        use std::sync::atomic::Ordering::Relaxed;
        let counts: Vec<u64> = self
            .plan_pass_buckets
            .iter()
            .map(|c| c.load(Relaxed))
            .collect();
        let passes: u64 = counts.iter().sum();
        let total = self.plan_pass_us.load(Relaxed);
        let mean = total.checked_div(passes).unwrap_or(0);
        let mut seen = 0u64;
        let mut p99 = 0u64;
        for (bucket, &count) in counts.iter().enumerate() {
            seen += count;
            if passes > 0 && seen * 100 >= passes * 99 {
                p99 = 1u64 << bucket;
                break;
            }
        }
        (passes, total, mean, p99)
    }
}
