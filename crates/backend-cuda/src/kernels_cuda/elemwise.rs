pub mod hc;
pub mod hc_project;
pub mod norm;
pub mod pointwise;
pub mod rope;
pub mod skeleton;

use crate::kernels_cuda::error::Error;
use crate::kernels_cuda::jit::{Launch, nonzero, refuse};
use crate::kernels_cuda::tensor::Tensor;

const BLOCK: u32 = 256;

pub(crate) fn elementwise(op: &'static str, t: Tensor) -> Result<(Launch, u64), Error> {
    let n = t.elements();
    let lanes = u32::try_from(n).map_err(|_| {
        refuse(
            op,
            format!("{n} elements do not fit a 32-bit launch extent"),
        )
    })?;
    nonzero(op, "the element count", lanes)?;
    Ok((Launch::flat(lanes, BLOCK), n))
}
