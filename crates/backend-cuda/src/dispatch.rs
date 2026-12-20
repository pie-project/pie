mod attn;
mod collective;
mod conv;
pub(crate) mod copy;
mod cover;
#[cfg(not(feature = "rocm"))]
mod custom;
#[cfg(feature = "rocm")]
#[path = "dispatch/hip/custom.rs"]
mod custom;
#[cfg(test)]
pub(crate) use custom::refuses_symbol;
mod elemwise;
mod gather;
#[cfg(not(feature = "rocm"))]
mod linear;
#[cfg(feature = "rocm")]
#[path = "dispatch/hip/linear.rs"]
mod linear;
#[cfg_attr(not(feature = "device"), allow(dead_code))]
pub(crate) mod pack_call;
mod probe;
mod region;
mod sampling;
pub(crate) mod ssm;

/// Dispatches an uncovered `Gather::Rows` over a 1D `Def::Bank(Adapter)`
/// (IA3 / DoRA per-channel scale vector) on either CUDA or ROCm.
pub(crate) fn linear_bank_gather(
    ctx: &crate::kernels_cuda::jit::Ctx,
    bank_ptrs: crate::kernels_cuda::Tensor,
    routes: crate::kernels_cuda::Tensor,
    y: &mut crate::kernels_cuda::Tensor,
) -> Result<(), crate::kernels_cuda::Error> {
    crate::kernels_cuda::linear::lora::bank_gather(ctx, bank_ptrs, routes, y)
}
