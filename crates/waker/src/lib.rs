mod r#loom;
mod table;
mod wait;

pub use table::{
    ChannelWakers, FIRST_COMPLETION_EPOCH, MetricsSnapshot, WakeOutcome, WakerMetrics, WakerSlotId,
    WakerTable,
};
pub use wait::{Readiness, WaitFuture};

#[cfg(all(test, loom))]
mod loom_tests;
#[cfg(all(test, not(loom)))]
mod tests;
