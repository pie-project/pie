//! Reference CPU Poem trace executor ([`Forward`]) and in-memory collective
//! mesh ([`Exchange`], [`MeshComm`]) for bitwise distributed verification across
//! `PP x TP x EP` topologies without a cluster.

pub mod exchange;
pub mod forward;

pub use exchange::{CommEndpoint, Exchange, MeshComm, P2pPayload, P2pPipe};
pub use forward::{Forward, Group};
