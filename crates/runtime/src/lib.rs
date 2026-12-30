#![deny(unsafe_code)]

#[cfg(target_arch = "wasm32")]
extern crate wasmtime_web as wasmtime_wasi;

pub mod bootstrap;
pub use artifact::{adapters, arch, catalog};
pub mod engine;
pub mod governor;
pub(crate) mod handle;
#[cfg(not(target_arch = "wasm32"))]
pub use handle::snapshot::maintenance::{delete_saved, list_saved};
pub mod inferlet;
pub mod model;
pub mod offload;
pub(crate) mod pipeline;
pub mod planner;
pub mod policy;
pub mod rt;
#[cfg(not(any(
    target_arch = "wasm32",
    all(target_vendor = "apple", not(target_os = "macos"))
)))]
pub(crate) mod sandbox_pool;
pub mod scheduler;
pub mod server;
pub(crate) mod service;
pub(crate) mod slot;
pub mod store;
pub mod sys;
#[cfg(not(target_arch = "wasm32"))]
pub(crate) mod telemetry;
