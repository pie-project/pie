//! Loads and runs XLA programs.

#![cfg_attr(feature = "draft", allow(dead_code, unused_variables))]

use spec_macros::{sketch, spec};

use device::{Buffer, Device, Error, Output};
use program::Entry;

pub struct Config {
    pub ordinal: u32,
    pub client: String,
    pub cache_read_parallelism: Option<std::num::NonZeroU32>,
    pub budget_bytes: u64,
}

/// Open the selected device and derive [target::xla::Target] from the live context.
#[spec(
    "Verify the PJRT platform, accelerator generation and host memory access separately. Never substitute a known chip for an unknown one. Include client compatibility, lowering, flags, shapes and layouts in build reuse. Check pinned placement per parameter. Bound all PJRT executable and transient costs, including protected copies. Reject unknown costs without a conservative bound. Zero requires evidence.",
    "The application may bound concurrent cache reads. Use serial reads without calibration. Never time competing requests to set this option.",
    "Build StableHLO for the supplied XLA client. Check actual costs against the supplied bounds. Reject excess before execution without requesting another translation."
)]
pub fn open(config: Config, programs: Vec<Entry>) -> Result<Box<dyn Device>, Error> {
    sketch!(
        "Retain compatible executables by client and shape. Enforce the declared input and donation contract."
    )
}

#[spec(
    "A replacement can be referenced at submission. The producer dependency prevents early reads."
)]
fn replace(pool: Buffer, output: Output) -> Result<Output, Error> {
    sketch!(
        "For ReadWrite, require exclusive control of the entire allocation and redirect all aliases through the same logical binding. Preserve unrelated contents. Otherwise reserve a protected copy or reject before starting. Invalidate stale handles and recordings immediately at transfer. Propagate producer readiness and uncertainty to all dependent slices. Cancellation cannot restore the old handle."
    )
}
