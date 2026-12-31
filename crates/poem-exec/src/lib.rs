#![cfg_attr(docsrs, feature(doc_auto_cfg))]
#![allow(missing_docs)]
#![deny(
    clippy::todo,
    clippy::unimplemented,
    clippy::dbg_macro,
    clippy::mem_forget
)]
#![deny(clippy::print_stdout, clippy::print_stderr)]

mod error;

pub mod adapter;
pub mod dispatch;
pub mod feeds;
pub mod fire;
pub mod law;
pub mod profile;
pub mod prologue;
pub mod reload;
pub mod sanitize;
mod serves;
pub mod settle;
pub mod store;
pub mod top;

pub use dispatch::{
    Dispatch, DispatchAttn, DispatchCollective, DispatchConv, DispatchElemwise, DispatchFused,
    DispatchGather, DispatchLinear, DispatchProbe, DispatchSampling, DispatchSsm,
};
pub use error::{Error, KernelError, Result};
pub use serves::{
    Feature, Stored, a16, admit, admit_on, cerebras, in_codes, leaving_out, metal, roomier, slang,
    unserved,
};
