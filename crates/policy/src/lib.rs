//! Unified Pie policy contract (`pie:policy@0.2.0`):
//! - Guest SDK (default `guest` feature, `no_std`-compatible for `wasm32-unknown-unknown` policy components).
//! - Wasmtime host runtime (`host` feature, for `runtime` and `controller`).

#![cfg_attr(not(feature = "host"), no_std)]

#[cfg(feature = "guest")]
extern crate alloc;

#[cfg(feature = "guest")]
mod guest;

#[cfg(feature = "guest")]
pub use guest::*;

#[cfg(feature = "host")]
pub mod host;
#[cfg(feature = "host")]
pub mod runtime;
#[cfg(feature = "host")]
pub mod tables;
#[cfg(feature = "testing")]
pub mod testing;
