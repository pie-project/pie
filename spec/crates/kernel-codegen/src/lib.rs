//! Generate a target image from a portable kernel. Keep schedules private.
#![cfg_attr(feature = "draft", allow(dead_code, unused_variables))]
mod schedule;

use kernel_ir::Kernel;
use schedule::Emitter;
use spec_macros::{sketch, spec};
use target::Target;

pub use program::{Format, Kernel as KernelImage};

pub enum Error {
    Invalid(String),
    Unsupported(String),
    Emission(String),
}

#[spec("An emitter describes instructions and produces code without a driver or a live device.")]
#[ensures(
    "Reject unsupported target and format pairs. The compiler uses a dedicated translator for a whole program."
)]
fn emitter(target: &Target, format: Format) -> Result<Box<dyn Emitter>, Error> {
    sketch! { r#"
        Start CUDA with C++ for NVRTC. Use direct PTX only for supported schedules.
        Emit HIP C++ for HIPRTC, MSL for Apple, SPIR-V for Vulkan and WGSL for WebGPU.
        Lower CPU loops to explicit SIMD in Cranelift IR or calls to compatible installed microkernels.
        Keep scheduling decisions independent of source syntax and driver compilation.
    "# }
}

#[spec(
    "Select instructions and infer layouts across the whole kernel. Validate precision, distribution, scratch lifetimes and synchronization before emitting any target code.",
    "Expose all launch requirements in the image. Reject unsupported combinations before execution. No driver, live device or vendor JIT is needed here."
)]
pub fn generate(
    kernel: &Kernel,
    target: &Target,
    format: Format,
    tuning: Option<&profile::Profile>,
) -> Result<KernelImage, Error> {
    if !format.matches(&target.architecture) {
        return Err(Error::Unsupported(
            "format does not match the execution path".into(),
        ));
    }
    let emitter = emitter(target, format)?;
    let image = schedule::lower(
        kernel,
        target,
        emitter.as_ref(),
        tuning.and_then(|p| p.for_target(target)),
    )?;
    if image.target.as_ref() != target || !image.compatible() {
        return Err(Error::Emission(
            "launch convention does not match the execution path".into(),
        ));
    }
    if image.format() != Some(format) {
        return Err(Error::Emission("unexpected output format".into()));
    }
    Ok(image)
}
