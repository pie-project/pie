//! AMD GPU execution.

#![cfg_attr(feature = "draft", allow(dead_code, unused_variables))]

use spec_macros::{sketch, spec};

use device::{Device, Error};
use program::Entry;

pub struct Config {
    pub ordinal: u32,
    pub budget_bytes: u64,
}

/// Open the selected device and derive [target::rocm::Target] from the live context.
#[spec(
    "Check gfx stepping, wave support and the actual HIP toolchain and library ABI. Software reads of E4M3 pages imply no FP8 matrix support. Check mapping reliability separately.",
    "Compile HIP C++ with HIPRTC on demand and preserve the selected wave and workgroup sizes."
)]
pub fn open(config: Config, installed: Vec<Entry>) -> Result<Box<dyn Device>, Error> {
    sketch! { r#"
        Query actual matrix and mapping support. Reject incompatible launch geometry.
        Use separate weight, state and scratch ranges with virtual mapping where available.
        Otherwise bind ordinary segments. Fence old users before reassigning backing pages.
    "# }
}
