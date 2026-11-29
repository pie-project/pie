//! Bare-metal `Node` supervisor RPC contract (Rev 7 §4.2, §5, Phase 3).
//!
//! Manages multi-model lifecycles (`pie up` / `pie ps` / `pie memory` / `pie down`)
//! on a shared host with `HostShare` accounting and Linux cgroup v2 pressure monitoring.

use serde::{Deserialize, Serialize};

use ids::NodeId;

use crate::control::BudgetScope;

/// Specification for launching one managed model instance under a `Node` supervisor.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LaunchModelRequest {
    /// Human-readable instance name (`--name coder`).
    pub name: String,
    /// Model source (HuggingFace repo, local `.zt`, or catalog deployment).
    pub source: String,
    /// Engine kind (`"cuda"`, `"cpu"`, `"metal"`, `"vulkan"`, ...).
    pub engine: String,
    /// Device list (e.g. `["cuda:0"]` or `["cpu:0"]`).
    pub devices: Vec<String>,
    /// Data-parallel independent replica count (`--dp`, default 1).
    pub dp: u32,
    /// Expert-parallel coupled rank count (`--ep`, default 1).
    pub ep: u32,
    /// Pipeline-parallel stage count (`--pp`, default 1).
    pub pp: u32,
    /// Tensor-parallel rank count (`--tp`, default 1).
    pub tp: u32,
    /// Static CLI floor device budget (`--budget-device`), used on fail-closed lease expiry.
    pub budget_device_bytes: Option<u64>,
    /// Static CLI yield ratio floor (`--yield`, default `0.5` under shared-node mode).
    pub yield_ratio: f32,
    /// Optional listen address override (`127.0.0.1:<port>`).
    pub listen: Option<String>,
    /// Optional maximum context override.
    pub max_context: Option<u32>,
    /// Skip startup hardware measurement (`--no-measure`).
    pub no_measure: bool,
}

/// Live summary of one managed model instance returned by `pie ps` / `Node::list_models`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RunningModel {
    pub name: String,
    pub source: String,
    pub engine: String,
    pub pids: Vec<u32>,
    pub listen_addr: String,
    pub dp: u32,
    pub ep: u32,
    pub pp: u32,
    pub tp: u32,
    pub budget_device_bytes: Option<u64>,
    pub yield_ratio: f32,
    pub rss_bytes: u64,
    pub uptime_secs: u64,
}

/// Host memory & Linux cgroup v2 pressure telemetry reported by `Node`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct HostMemorySnapshot {
    pub total_bytes: u64,
    pub available_bytes: u64,
    pub pie_rss_bytes: u64,
    pub cgroup_current_bytes: Option<u64>,
    pub cgroup_max_bytes: Option<u64>,
    /// Linux PSI `memory.pressure` `some avg10` percentage (`0.0..=100.0`).
    pub psi_some_avg10: f32,
    /// Linux PSI `memory.pressure` `full avg10` percentage (`0.0..=100.0`).
    pub psi_full_avg10: f32,
}

/// Dynamic memory override issued by `pie memory <name> --budget-device ... --yield ...`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MemoryOverride {
    pub name: String,
    pub scope: BudgetScope,
    pub device_bytes: Option<u64>,
    pub yield_ratio: f32,
}

/// Overall bare-metal `Node` status.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct NodeStatus {
    pub node_id: NodeId,
    pub hostname: String,
    pub models: Vec<RunningModel>,
    pub memory: HostMemorySnapshot,
}

#[tarpc::service]
pub trait Node {
    /// Launches a managed model (`pie up`).
    async fn up(req: LaunchModelRequest) -> Result<RunningModel, String>;

    /// Gracefully drains and terminates a managed model (`pie down`).
    async fn down(name: String) -> Result<(), String>;

    /// Lists all running managed models (`pie ps`).
    async fn ps() -> NodeStatus;

    /// Applies a dynamic memory budget override (`pie memory`).
    async fn set_memory(override_req: MemoryOverride) -> Result<(), String>;
}
