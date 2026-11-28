//! Bare-metal Pie `Node` supervisor (Rev 7 §4.2, §5, Phase 3).
//!
//! Coordinates co-located model instances (`pie up` / `pie ps` / `pie memory` /
//! `pie down`) on a single physical host with:
//! - [`host_share::HostShare`]: multi-model static-floor & yield-ratio memory ledger.
//! - [`pressure`]: `/proc/meminfo`, process-tree RSS, and Linux cgroup v2
//!   (`memory.current`, `memory.max`, PSI `memory.pressure`) telemetry.
//! - [`supervisor::NodeSupervisor`]: OS child process-group supervisor implementing
//!   [`fabric::node::Node`] over Unix domain sockets and TCP.

pub mod host_share;
pub mod pressure;
pub mod supervisor;
pub mod watchdog;

pub use host_share::{HostShare, ModelReservation};
pub use pressure::{read_host_memory, read_process_tree_rss_bytes};
pub use supervisor::{NodeLink, NodeSupervisor, SupervisorConfig, serve_tcp, serve_unix};
pub use watchdog::{
    WATCH_PARENT_PID_ENV, install_parent_death_watchdog, install_parent_death_watchdog_from_env,
};
