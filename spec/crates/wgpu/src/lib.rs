//! WebGPU execution and asynchronous readback.

#![cfg_attr(feature = "draft", allow(dead_code, unused_variables))]

use spec_macros::{sketch, spec};

use device::{Buffer, Device, Error};
use program::Entry;

pub struct Config {
    pub adapter: String,
    pub budget_bytes: u64,
    pub max_pending: usize,
}

/// Open the selected device and derive [target::wgpu::Target] from the live context.
#[spec(
    "Report the features and limits enabled on the device, including browser alias rules. An adapter offer is insufficient. A width guarantee alone cannot prove XOR lane order. Restrict shuffle probes to the exact implementation and workgroup shapes checked.",
    "Publish platform submission deadlines even when timing is disabled. Check safe segment boundaries. Never run a clock probe after idle or rely on a measured margin to bypass a deadline.",
    "Use WGSL and reusable segments within actual buffer and binding limits. Never assume physical page remapping."
)]
pub fn open(config: Config, installed: Vec<Entry>) -> Result<Box<dyn Device>, Error> {
    sketch!(
        "Bind only needed segments. Pace submissions and report temporary capacity separately from unsupported code."
    )
}

#[spec("Readback is asynchronous. Dropping the waiter cannot return the staging buffer early.")]
pub async fn read(buffer: &Buffer, range: std::ops::Range<u64>) -> Result<Vec<u8>, Error> {
    sketch!(
        "Wait for the producing submission and mapping callback. Copy the requested bytes before unmapping."
    )
}

#[cfg(feature = "web")]
#[spec("Drive callbacks from the embedding application's browser tasks.")]
pub fn attach(platform: &impl web::Platform) {
    sketch!(
        "Register the queue progress task without blocking the browser or acquiring a process-global worker."
    )
}
