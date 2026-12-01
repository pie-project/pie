//! Unified Pie cluster RPC & link fabric (Rev 7 §3.2, Phase 3).
//!
//! Consolidates the former `controller-api` and `worker-api` crates into one
//! cohesive cluster wire & transport contract:
//! - [`control`]: Controller <-> Worker/Gateway/Node/Pool registration, routing,
//!   directory, cluster policy events/decisions, `EpGroup` fault domains, and
//!   memory-budget directives.
//! - [`gateway`]: Bidirectional Gateway <-> Worker multiplexed dispatch & streaming
//!   RPC (`GatewayInbound`, `WorkerControl`, `TwoWayMessage`).
//! - [`peer`]: Direct Worker <-> Worker / Shard <-> Pool P/D metadata & hybrid state
//!   handshake (`Peer`, `Hello`, `Prefill`, `Pages`).
//! - [`supervisor`]: Bare-metal Node supervisor lifecycle & memory RPC
//!   (`Node`, `LaunchModelRequest`, `RunningModel`, `NodeStatus`).
//! - [`topology`]: Distributed vs single-node topology mode parsing & validation.

pub mod control;
pub mod gateway;
pub mod peer;
pub mod supervisor;
#[cfg(feature = "client")]
pub mod topology;
