//! Loads and runs resident wafer programs.

#![cfg_attr(feature = "draft", allow(dead_code, unused_variables))]

use spec_macros::{sketch, spec};

use device::{Device, Error};
use program::Entry;

pub struct Config {
    /// Supplied by the application. SDK presence cannot establish physical geometry.
    pub authorized: target::cerebras::Target,
    pub simulated: bool,
    pub endpoint: String,
    pub budget_bytes: u64,
}

/// Open the selected device and derive [target::cerebras::Target] from the live context.
#[spec(
    "Validate the authorized generation and fabric against the selected service. Separate simulator and hardware builds. Check every build and cache key, including streamed groups, against the exact architecture, toolchain and placement. Verify linked resource use before launch.",
    "Declare fixed programs and resident state explicitly. Never initiate another generation step on the device."
)]
pub fn open(config: Config, programs: Vec<Entry>) -> Result<Box<dyn Device>, Error> {
    sketch! { r#"
        Verify the supplied program and weight placement together. Invalidate installed weight bindings when the program generation changes. Expose only declared outputs.
        Account for private state. Require an explicit export or import operation to move it.
        Stop at the authorized work limit even if the program can generate further results.
    "# }
}
