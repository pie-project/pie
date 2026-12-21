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

/// The named scratch slabs `op`'s dispatch asks of the kernels it runs
/// itself (not a pack's), each slab's bytes, at the rows (`rows`) and
/// widths (`width`) of its values and a fire of at most `lanes` lanes: what
/// a size-only walk lays of them, so what a voxel fit counts before any
/// walk.
#[cfg_attr(not(feature = "device"), allow(dead_code))]
pub(crate) fn stated_scratch(
    op: &poem_ir::Operation,
    rows: &dyn Fn(poem_ir::ValueId) -> u32,
    width: &dyn Fn(poem_ir::ValueId) -> u32,
    lanes: u32,
) -> Vec<(&'static str, u64)> {
    match op {
        poem_ir::Operation::Ssm(poem_ir::Ssm::GatedDelta {
            qkv,
            k_heads,
            v_heads,
            k_dim,
            v_dim,
            ..
        }) => crate::kernels_cuda::ssm::gdn_stated_scratch(
            rows(*qkv),
            lanes.min(rows(*qkv)).max(1),
            *k_heads,
            *v_heads,
            *k_dim,
            *v_dim,
        ),
        poem_ir::Operation::Conv(op) => conv::stated_scratch(op, rows, width),
        poem_ir::Operation::Attn(poem_ir::Attn::Ragged { q, k, head_dim, .. }) => {
            let heads = |value| width(value) / (*head_dim).max(1);
            let group_size = heads(*q) / heads(*k).max(1);
            vec![(
                crate::kernels_cuda::attn::ragged::SCHEDULE,
                crate::kernels_cuda::attn::ragged::schedule_bytes(rows(*q), group_size, *head_dim),
            )]
        }
        _ => Vec::new(),
    }
}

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
