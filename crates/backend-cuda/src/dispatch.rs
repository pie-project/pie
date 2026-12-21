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

/// How many of a stated slab a fire lays: one for each region that asks
/// it (`Ctx::scratch`, keyed by the region), or one for each stream its
/// regions run on (`Ctx::scratch_stream` and `Ctx::scratch_shared`, keyed by
/// the stream or the lane's stream).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Laid {
    Region,
    Stream,
}

/// The named scratch slabs `op`'s dispatch asks of the kernels it runs
/// itself (not a pack's), each slab's bytes, at the rows (`rows`) and
/// widths (`width`) of its values and a fire of at most `lanes` lanes: what
/// a size-only walk lays of them (each
/// [`Laid`] as its take keys it), so what a voxel fit counts before any
/// walk.
#[cfg_attr(not(feature = "device"), allow(dead_code))]
pub(crate) fn stated_scratch(
    op: &poem_ir::Operation,
    rows: &dyn Fn(poem_ir::ValueId) -> u32,
    width: &dyn Fn(poem_ir::ValueId) -> u32,
    lanes: u32,
) -> Vec<(&'static str, u64, Laid)> {
    let laid = |slabs: Vec<(&'static str, u64)>, laid| {
        slabs
            .into_iter()
            .map(|(name, bytes)| (name, bytes, laid))
            .collect()
    };
    match op {
        poem_ir::Operation::Ssm(poem_ir::Ssm::GatedDelta {
            qkv,
            k_heads,
            v_heads,
            k_dim,
            v_dim,
            ..
        }) => laid(
            crate::kernels_cuda::ssm::gdn_stated_scratch(
                rows(*qkv),
                lanes.min(rows(*qkv)).max(1),
                *k_heads,
                *v_heads,
                *k_dim,
                *v_dim,
            ),
            Laid::Stream,
        ),
        poem_ir::Operation::Conv(op) => laid(conv::stated_scratch(op, rows, width), Laid::Stream),
        // A product against an MXFP8 (or block-FP8) plane quantizing its
        // rows e4m3: cuBLASLt's block-scaled GEMM where it takes it.
        poem_ir::Operation::Linear(poem_ir::Linear::Matmul {
            act,
            quant: Some(poem_ir::ActQuant::E4m3 { .. }),
            scales: Some(_),
            y,
            ..
        }) => laid(
            crate::kernels_cuda::linear::gemm::mx_slabs(rows(*act), width(*y), width(*act))
                .to_vec(),
            Laid::Stream,
        ),
        poem_ir::Operation::Attn(poem_ir::Attn::Ragged {
            q,
            k,
            q_indptr,
            kv_indptr,
            head_dim,
            ..
        }) => {
            let heads = |value| width(value) / (*head_dim).max(1);
            let group_size = heads(*q) / heads(*k).max(1);
            // The groups its tables spell: the shorter table's entries less
            // one, as the dispatch reads them.
            let groups = rows(*q_indptr).min(rows(*kv_indptr)).saturating_sub(1);
            vec![(
                crate::kernels_cuda::attn::ragged::SCHEDULE,
                crate::kernels_cuda::attn::ragged::schedule_bytes(
                    rows(*q),
                    groups,
                    group_size,
                    *head_dim,
                ),
                Laid::Region,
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

#[cfg(test)]
mod stated_tests {
    use poem_ir::{ActQuant, Linear, Operation, ValueId};

    /// A product against an MXFP8 plane states cuBLASLt's slabs at its
    /// rows: the rows padded to whole 128s, quantized and scaled, and a
    /// 128-row landing tile, each taken a stream.
    #[test]
    fn an_mx_product_states_the_slabs_its_gemm_lays() {
        let (act, w, scales, y) = (ValueId(0), ValueId(1), ValueId(2), ValueId(3));
        let op = Operation::Linear(Linear::Matmul {
            act,
            w,
            input_scales: None,
            scales: Some(scales),
            quant: Some(ActQuant::E4m3 { gran: 32 }),
            logits: false,
            y,
        });
        let rows = |value: ValueId| if value == act { 2321 } else { 0 };
        let width = |value: ValueId| if value == act { 6144 } else { 16384 };
        let stated = super::stated_scratch(&op, &rows, &width, 1);
        let mpad = 2432u64;
        assert_eq!(
            stated,
            [
                ("linear.lt_mx_x", mpad * 6144, super::Laid::Stream),
                (
                    "linear.lt_mx_xs",
                    mpad / 128 * 48 * 512,
                    super::Laid::Stream
                ),
                ("linear.lt_mx_d", 128 * 16384 * 2, super::Laid::Stream),
            ]
        );
        let bf16 = Operation::Linear(Linear::Matmul {
            act,
            w,
            input_scales: None,
            scales: None,
            quant: None,
            logits: false,
            y,
        });
        assert!(super::stated_scratch(&bf16, &rows, &width, 1).is_empty());
    }

    /// A ragged attention whose tables spell more groups than it has query
    /// rows (a tiling's table, its last bound repeated to its carve's end)
    /// states the schedule its dispatch lays for each of those groups, not
    /// one a row: wan2's tiled decode at a 940-row top laid 1116672 bytes
    /// of the 1028160 its fit counted.
    #[test]
    fn a_ragged_attention_states_the_schedule_of_every_group_its_tables_spell() {
        use crate::kernels_cuda::attn::ragged::{SCHEDULE, padded_work_items, schedule_bytes};
        let (q, k, v, q_indptr, kv_indptr, o) = (
            ValueId(0),
            ValueId(1),
            ValueId(2),
            ValueId(3),
            ValueId(4),
            ValueId(5),
        );
        let op = Operation::Attn(poem_ir::Attn::Ragged {
            q,
            k,
            v,
            q_indptr,
            kv_indptr,
            mask: poem_ir::RaggedMask::None,
            head_dim: 128,
            kv_heads: 12,
            sm_scale: 1.0,
            o,
        });
        let (rows_q, groups) = (940u32, 6000u32);
        let rows = |value: ValueId| match value {
            v if v == q_indptr => groups + 1,
            v if v == kv_indptr => groups + 9,
            _ => rows_q,
        };
        let width = |_: ValueId| 12 * 128;
        let stated = super::stated_scratch(&op, &rows, &width, 1);
        let bytes = schedule_bytes(rows_q, groups, 1, 128);
        assert_eq!(stated, [(SCHEDULE, bytes, super::Laid::Region)]);
        // Each group the tables spell pads its last tile: the tables hold
        // the items the kernel schedules, past one group a row.
        let padded = padded_work_items(rows_q, groups, 1, 128);
        assert!(padded > padded_work_items(rows_q, rows_q, 1, 128));
        assert!(bytes > schedule_bytes(rows_q, rows_q, 1, 128));
        assert!(bytes >= 3 * padded * 4 + padded);
    }
}
