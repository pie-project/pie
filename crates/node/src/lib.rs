//! Bare-metal Pie `Node` supervisor (Rev 7 §4.2, §5, Phase 3).
//!
//! Coordinates co-located model instances (`pie up` / `pie ps` / `pie memory` /
//! `pie down`) on a single physical host with:
//! - [`pressure`]: `/proc/meminfo`, process-tree RSS / macOS `ri_phys_footprint`,
//!   and Linux cgroup v2 (`memory.current`, `memory.max`, PSI `memory.pressure`) telemetry.
//! - [`watchdog`]: OS-native parent-death watchdog (`pidfd_open`+`poll` on Linux,
//!   `kqueue(EVFILT_PROC)` on macOS).
//! - [`supervisor::NodeSupervisor`]: OS child process-group supervisor implementing
//!   [`fabric::supervisor::Node`] over Unix domain sockets and TCP.

pub mod pressure;
pub mod stop;
pub mod supervisor;
pub mod watchdog;

pub use pressure::{ProcessTreeSnapshot, read_host_memory, read_process_tree_rss_bytes};
#[cfg(unix)]
pub use supervisor::serve_unix;
pub use supervisor::{ModelLauncher, NodeLink, NodeSupervisor, SupervisorConfig, serve_tcp};
pub use watchdog::{
    WATCH_PARENT_PID_ENV, install_parent_death_watchdog, install_parent_death_watchdog_from_env,
};
