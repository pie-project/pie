//! Host-only: fallback launcher and helpers for `kernels/cuda/attn/mla/prep.cu`
//! (owned on CUDA by `kernels/cuda/attn/attn.poem`).
//!
//! MLA's latent prologue (`attn/mla/prep.cu`): the kv_a split and norm, the
//! q_b split, and the latent rows written into the pool.

use crate::kernels_cuda::error::Error;

use super::rms;
use crate::kernels_cuda::jit::{
    Arg, ArgValue, Ctx, Fire, Launch, count, dtype_dispatch, flat_wide, kernel, refuse, stated,
};
use crate::kernels_cuda::tensor::Tensor;

const PREP: &str = "attn/mla/prep.cu";

pub(crate) const BLOCK: u32 = 256;

pub(crate) fn split_kv_a_norm(
    ctx: &Ctx,
    op: &'static str,
    kv_a: Tensor,
    weight: Tensor,
    eps: f32,
    kv_c: &mut Tensor,
    k_pe: &mut Tensor,
) -> Result<(), Error> {
    let t = dtype_dispatch!(op, kv_a.dtype, { Bf16 => "::pie::bf16", F16 => "::pie::f16" });
    let kv_lora = count(op, "the latent width this cut states", kv_c.width)?;
    let rope = stated(op, k_pe.width)?;
    let src_row_stride = stated(op, kv_a.width)?;
    if src_row_stride < kv_lora + rope {
        return Err(refuse(
            op,
            format!(
                "the {src_row_stride}-wide source row does not hold the {kv_lora}-wide \
                 latent beside the {rope}-wide rope plane"
            ),
        ));
    }
    ctx.fire(
        op,
        Fire::at(kernel(
            PREP,
            &format!("::pie::attn::mla::mla_latents<{t}, 256>"),
        ))
        .apply(rms(kv_a.rows).programmatic(ctx.tuning().pdl())),
        &[
            kv_a.arg(),
            weight.arg(),
            kv_c.arg(),
            k_pe.arg(),
            kv_lora.arg(),
            rope.arg(),
            src_row_stride.arg(),
            eps.arg(),
            ctx.stage(),
        ],
    )
}

pub fn split_q_b(
    ctx: &Ctx,
    q_b: Tensor,
    heads: u32,
    nope_dim: u32,
    rope_dim: u32,
    q_nope: &mut Tensor,
    q_pe: &mut Tensor,
) -> Result<(), Error> {
    const OP: &str = "gather.split_heads";
    // Rows move as they lie: an f32 value is two halves of each width.
    let (t, halves) = dtype_dispatch!(OP, q_b.dtype, {
        Bf16 => ("::pie::bf16", 1),
        F16 => ("::pie::f16", 1),
        F32 => ("::pie::bf16", 2),
    });
    let heads = count(OP, "the head count this cut states", heads)?;
    let nope = stated(OP, nope_dim.saturating_mul(halves))?;
    let rope = stated(OP, rope_dim.saturating_mul(halves))?;
    let width = i64::from(heads) * (i64::from(nope) + i64::from(rope));
    // Whole 16-byte runs a half: eight elements a thread, and an i64 count
    // (a prefill's cut passes i32 elements).
    if nope % 8 == 0 && rope % 8 == 0 && [q_b.ptr, q_nope.ptr, q_pe.ptr].iter().all(|p| p % 16 == 0)
    {
        let runs = i64::from(q_b.rows) * width / 8;
        let blocks = u32::try_from((runs + i64::from(BLOCK) - 1) / i64::from(BLOCK))
            .map_err(|_| refuse(OP, format!("{runs} runs overflow a launch")))?;
        return ctx.fire(
            OP,
            Fire::at(kernel(
                PREP,
                &format!("::pie::attn::mla::mla_split_q_b_vec8<{t}>"),
            ))
            .apply(Launch::grid([blocks, 1, 1], [BLOCK, 1, 1]).programmatic(ctx.tuning().pdl())),
            &[
                q_b.arg(),
                q_nope.arg(),
                q_pe.arg(),
                ArgValue::I64(runs),
                heads.arg(),
                nope.arg(),
                rope.arg(),
                ctx.stage(),
            ],
        );
    }
    let total = i64::from(q_b.rows) * width;
    ctx.fire(
        OP,
        Fire::at(kernel(
            PREP,
            &format!("::pie::attn::mla::mla_split_q_b<{t}>"),
        ))
        .apply(flat_wide(OP, total.unsigned_abs(), BLOCK)?),
        &[
            q_b.arg(),
            q_nope.arg(),
            q_pe.arg(),
            total.arg(),
            heads.arg(),
            nope.arg(),
            rope.arg(),
            ctx.stage(),
        ],
    )
}
