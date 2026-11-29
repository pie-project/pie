pub mod backends;
pub mod core;
pub mod error;
#[cfg(feature = "tcp")]
pub mod agent;
#[cfg(feature = "tcp")]
pub mod reshard;
#[cfg(feature = "tcp")]
pub mod tcp;

pub use crate::core::{
    BackendKind, Completion, PageSet, PeerConn, RegisteredHandle, TransferId, Transport, WorkerId,
};
#[cfg(feature = "nixl")]
pub use backends::nixl::{NixlBackend, objects::Objects};
pub use error::{Result, TransportError};
