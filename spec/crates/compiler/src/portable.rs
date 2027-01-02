//! Convert a checked tile algorithm into a graph-level candidate.
use crate::{
    Error,
    registry::{Candidate, Match},
};
use kernel_codegen::Format;
use kernel_ir::Kernel;
use spec_macros::{sketch, spec};
use target::Target;

pub enum Algorithm {
    Fused,
    Product(Box<kernel_lib::Product>),
}

#[spec("Trusted library builders and compiler-generated fusions produce the same portable IR.")]
pub fn propose(
    algorithm: Algorithm,
    call: &Match<'_>,
    target: &Target,
    format: Format,
    tuning: Option<&profile::Profile>,
) -> Result<Option<Candidate>, Error> {
    let kernel = match algorithm {
        Algorithm::Fused => fuse(call)?,
        Algorithm::Product(product) => kernel_lib::product(*product, None)
            .map_err(|_| Error::Invalid("invalid portable product".into()))?,
    };
    let image = match kernel_codegen::generate(&kernel, target, format, tuning) {
        Ok(image) => image,
        Err(kernel_codegen::Error::Unsupported(_)) => return Ok(None),
        Err(kernel_codegen::Error::Invalid(reason)) => return Err(Error::Invalid(reason)),
        Err(kernel_codegen::Error::Emission(reason)) => return Err(Error::Emission(reason)),
    };
    sketch!(
        "Insert the image once in the local kernel table and emit a Call by index. Include scratch operands. Preserve precision, alignment, access and synchronization. Check applicable binding and dispatch limits before comparing costs."
    )
}

#[spec(
    "Generate one tile algorithm from the checked fragment. Preserve live intermediates, masks, ordered effects, reduction precision and every rounding point. A function name alone is insufficient.",
    "A fused attention candidate may carry online partial sums only where the numerical rules permit it. Keep legal bounded alternatives and preserve requested scores and base-two LSE."
)]
fn fuse(call: &Match<'_>) -> Result<Kernel, Error> {
    sketch!(
        "Map each logical coordinate to a tile expression. Fuse compatible maps and reductions or instantiate a proven algorithm. Emit one result per live output and guard every read before indexing."
    )
}
