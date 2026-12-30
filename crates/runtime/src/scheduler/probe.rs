use std::sync::atomic::AtomicU64;

#[derive(Debug, Default)]
pub struct FireProbes {
    pub quorum: QuorumProbes,
}

#[derive(Debug, Default)]
pub struct QuorumProbes {
    pub inter_batch_bubble_us: AtomicU64,

    pub quorum_latency_us: AtomicU64,

    pub escape_fires: AtomicU64,

    pub submit_ahead_fires: AtomicU64,

    pub straggler_fires: AtomicU64,
    pub straggler_demotions: AtomicU64,

    pub readiness_miss: AtomicU64,

    pub wave_active_sum: AtomicU64,
    pub wave_missing_sum: AtomicU64,
    pub wave_fires: AtomicU64,

    pub seal_events: AtomicU64,
    pub seal_while_executing: AtomicU64,

    pub dispatch_blocked_holds: AtomicU64,
    /// Frames whose seal waited on an awaited lane that had not submitted
    /// (parked behind a running frame, or held with none running): each
    /// frame once.
    pub frames_parked_on_lane: AtomicU64,
    /// Frames sealed without a lane that waits on its own output from a
    /// frame still running: it joins the next frame it submits for.
    pub frames_past_waiting_lane: AtomicU64,

    pub device_idle_us: AtomicU64,
    pub device_idle_gaps: AtomicU64,

    pub idle_break_depth: AtomicU64,

    pub idle_park_other_us: AtomicU64,

    pub accept_us: AtomicU64,
    pub accept_calls: AtomicU64,

    pub turnaround_sum_us: AtomicU64,
    pub turnaround_max_us: AtomicU64,
    pub turnaround_n: AtomicU64,

    pub lane_launch_us: AtomicU64,
    pub lane_launch_n: AtomicU64,
    pub lane_prefill_us: AtomicU64,
    pub lane_prefill_n: AtomicU64,
    pub lane_control_us: AtomicU64,
    pub lane_control_n: AtomicU64,
    pub lane_control_max_us: AtomicU64,
}
