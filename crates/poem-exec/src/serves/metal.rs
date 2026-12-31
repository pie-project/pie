//! What a Metal load refuses of a trace before it reads a weight, stated as
//! data: a host that links no Metal engine (`ztensor check`) asks it what the
//! engine's own load asks first. The load then asks each op's dispatch too,
//! and `backend-metal` tests that the two say the same.

use engine::load::{f16_reads_f16, refuse_unserved_products};
use poem_ir::{
    Def, Dtype, Elemwise, Gather, Linear, Node, Operands as _, Operation, Param, ParamLayout,
    Trace, Turn, Ty, ValueId,
};

use super::{Feature, admit as features, unserved};
use crate::error::KernelError;

/// The features Metal serves.
const SERVES: &[Feature] = Feature::ALL;

/// Refuses `trace` (as [`a16`](crate::a16) leaves it) where no Metal load of it could
/// serve every request. It says nothing of memory, or of what only the
/// weights' bytes tell.
///
/// # Errors
///
/// What the trace asks that Metal does not serve, by name.
pub fn admit(trace: &Trace) -> Result<(), String> {
    refuse_unserved_products("metal", trace, f16_reads_f16).map_err(|why| match why {
        engine::Error::Load(why) => why,
        why => why.to_string(),
    })?;
    features(trace, SERVES).map_err(|why| why.to_string())?;
    if let Some(param) = trace.params.iter().find(|p| !stored(p.dtype, &p.layout)) {
        let held = format!("{:?}", param.dtype).to_lowercase();
        return Err(format!(
            "no kernel reads `{}` as it is stored ({held})",
            param.name
        ));
    }
    let lacks: Vec<(usize, KernelError)> = (trace.nodes.iter().enumerate())
        .filter_map(|(at, node)| Some((at, lacks(trace, node)?)))
        .collect();
    unserved(trace, &lacks).map_or(Ok(()), Err)
}

/// Whether some kernel reads a weight stored at `dtype` and laid at `layout`.
fn stored(dtype: Dtype, layout: &ParamLayout) -> bool {
    let sixteen = matches!(dtype, Dtype::Bf16 | Dtype::F16);
    match dtype {
        // Codes under one f32 scale; codes under f16 gains; CUDA's tiles.
        Dtype::E4m3tensor | Dtype::I4g32 | Dtype::I8g32 | Dtype::U4g64tiled => false,
        _ => sixteen || !matches!(layout, ParamLayout::ConvTapsMajor { .. }),
    }
}

/// The codes one of `factors` covers, where `codes` is an e4m3 weight a kernel
/// reads under them: codes `[.., n, k]` beside e8m0 exponents `[.., n, k / 32]`
/// (MXFP8), or beside f32 factors `[.., n / 128, k / 128]` (block FP8), the last
/// of a row and of the rows covering what is left; and a dense product's, of two
/// axes, beside f32 factors `[n, k / 128]` or exponents a 128- or 32-square block.
#[must_use]
pub fn e4m3_group(codes: &Param, factors: &Param) -> Option<u32> {
    let ([over @ .., n, k], [scales_over @ .., rows, blocks]) =
        (&codes.shape[..], &factors.shape[..])
    else {
        return None;
    };
    let dense = over.is_empty();
    // (the routed kernels step a row 64 codes at a time)
    let stepped = k.is_multiple_of(if dense { 16 } else { 64 });
    let square = |side: u64| *rows == n.div_ceil(side) && *blocks == k.div_ceil(side);
    let of_a_row = |group: u64| rows == n && *blocks == k.div_ceil(group);
    let group = match factors.dtype {
        Dtype::E8m0 if of_a_row(32) && k.is_multiple_of(32) => 32,
        Dtype::E8m0 if dense && stepped && square(32) => 32,
        Dtype::E8m0 if dense && stepped && square(128) => 128,
        Dtype::F32 if stepped && square(128) => 128,
        Dtype::F32 if dense && stepped && of_a_row(128) => 128,
        _ => return None,
    };
    (codes.dtype == Dtype::E4m3 && over == scales_over).then_some(group)
}

/// What `node` lacks of Metal's kernels, by the elements of what it reads and
/// lands.
#[must_use]
pub fn lacks(trace: &Trace, node: &Node) -> Option<KernelError> {
    let (mut inputs, mut outputs) = (Vec::new(), Vec::new());
    node.op.inputs(&mut inputs);
    node.op.outputs(&mut outputs);
    let param = |v: &ValueId| match trace.values[v.0 as usize].def {
        Def::Weight(at) => trace.params.get(at as usize),
        _ => None,
    };
    let element = |v: &ValueId| match &trace.values[v.0 as usize].ty {
        Ty::Tensor { dtype, .. } => Some(*dtype),
        _ => None,
    };
    let weights: Vec<Dtype> = inputs.iter().filter_map(param).map(|p| p.dtype).collect();
    let rows: Vec<Dtype> = (inputs.iter().filter(|v| param(v).is_none()))
        .filter_map(element)
        .collect();
    let lands = |dtype| outputs.iter().filter_map(element).any(|d| d == dtype);
    let holds = |any: &[Dtype]| weights.iter().copied().find(|w| any.contains(w));

    // e4m3 codes are read under the factors beside them.
    let bare = |codes: &Param| {
        let named = format!("{}{}", codes.name, poem_ir::SCALES);
        let factors = trace.params.iter().find(|p| p.name == named);
        codes.dtype == Dtype::E4m3 && factors.and_then(|f| e4m3_group(codes, f)).is_none()
    };
    let bare = inputs.iter().filter_map(param).any(bare);

    let op = node.op.name();
    let f16 = rows.contains(&Dtype::F16);
    // What the op computes over, where a program computes in f32: its other
    // f32 rows (a mix, a route's weights) are f32 in every program.
    let f32 = rows.first() == Some(&Dtype::F32);
    let no = |dtype| Some(KernelError::DtypeUnsupported { op, dtype });
    let unread = |held: Dtype| {
        let detail = format!("its weight is stored as {held:?}");
        Some(KernelError::Unstamped { op, detail })
    };
    match op {
        "attn.dense"
        | "attn.mla_absorb_out"
        | "attn.mla_absorb_q"
        | "attn.voxel_window"
        | "gather.segment_pool"
        | "gather.split_heads"
        | "gather.split_qkv_padded"
        | "linear.matmul_grouped"
        | "linear.mix_heads"
        | "linear.moe_route"
        | "linear.rel_bias"
        | "linear.weighted_sum"
            if f16 =>
        {
            no(Dtype::F16)
        }
        "attn.mla_absorb_out"
        | "attn.mla_absorb_q"
        | "attn.voxel_window"
        | "elemwise.rope"
        | "gather.split_heads"
        | "linear.weighted_sum"
            if f32 =>
        {
            no(Dtype::F32)
        }
        // The kv rows a pool here keeps are written from bf16 ones.
        "attn.kv_append" if f16 => no(Dtype::F16),
        "attn.kv_append" if f32 => no(Dtype::F32),
        // Its mixes are f32.
        "linear.weighted_sum" if !rows.contains(&Dtype::F32) => {
            Some(KernelError::Unsupported { op })
        }
        "attn.ragged" if f16 && rows.contains(&Dtype::Bf16) => no(Dtype::Bf16),
        "elemwise.rope" if f16 => match &node.op {
            Operation::Elemwise(Elemwise::Rope {
                freqs: None,
                turn: Turn::Full { .. } | Turn::Partial { .. } | Turn::Yarn { .. },
                ..
            }) => None,
            _ => no(Dtype::F16),
        },
        // Decoded to bf16 at the load.
        "attn.mla_absorb_out" | "attn.mla_absorb_q" if bare => unread(Dtype::E4m3),
        "attn.mla_absorb_out" | "attn.mla_absorb_q" => {
            holds(&[Dtype::F16, Dtype::Ptq1_0]).and_then(unread)
        }
        // Ternary blocks are decoded a row a token, neither summed nor laid
        // side by side.
        "gather.embed"
            if matches!(
                &node.op,
                Operation::Gather(Gather::Embed {
                    weights: None,
                    scales: None,
                    concat: false,
                    ..
                })
            ) && weights.contains(&Dtype::Ptq1_0) =>
        {
            None
        }
        // Rows of 2-bit codes are not summed.
        "gather.embed"
            if matches!(
                &node.op,
                Operation::Gather(Gather::Embed {
                    weights: Some(_),
                    ..
                })
            ) && holds(&[Dtype::U2g32, Dtype::U2g64, Dtype::U2g128]).is_some() =>
        {
            holds(&[Dtype::U2g32, Dtype::U2g64, Dtype::U2g128]).and_then(unread)
        }
        "gather.embed" => {
            holds(&[Dtype::E4m3, Dtype::Mxfp4, Dtype::Nvfp4, Dtype::Ptq1_0]).and_then(unread)
        }
        "linear.matmul_grouped" => holds(&[
            Dtype::F16,
            Dtype::E4m3,
            Dtype::Ptq1_0,
            // A routed kernel reads 8-bit codes in groups of 64.
            Dtype::U8g32,
        ])
        .and_then(unread),
        "linear.indexed_matmul" if f16 && !weights.is_empty() => no(Dtype::F16),
        "linear.indexed_matmul" if f32 && !weights.is_empty() => no(Dtype::F32),
        "linear.indexed_matmul" => {
            // (a static input scale is CUDA's)
            match &node.op {
                Operation::Linear(Linear::IndexedMatmul {
                    input_scales: Some(_),
                    ..
                }) => Some(KernelError::Unsupported { op }),
                _ if bare => unread(Dtype::E4m3),
                _ => holds(&[Dtype::F16, Dtype::Ptq1_0]).and_then(unread),
            }
        }
        "linear.matmul" if weights.len() > 1 => Some(KernelError::Unsupported { op }),
        "linear.matmul" if f16 && holds(&[Dtype::F16]).is_none() => {
            weights.first().copied().and_then(no)
        }
        "linear.matmul" if f16 && lands(Dtype::F32) => no(Dtype::F32),
        "linear.matmul" if f16 => None,
        "linear.matmul"
            if f32
                && matches!(
                    &node.op,
                    Operation::Linear(Linear::Matmul { logits: true, .. })
                ) =>
        {
            no(Dtype::F32)
        }
        "linear.matmul" if bare => unread(Dtype::E4m3),
        // A lane's one f32 row multiplies bf16, f32 or decoded codes.
        "linear.matmul" if rows.contains(&Dtype::F32) => {
            holds(&[Dtype::F16, Dtype::Ptq1_0]).and_then(unread)
        }
        "linear.matmul" => holds(&[Dtype::F16, Dtype::F32]).and_then(unread),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use poem_ir::{Dtype, ParamLayout, Platform};

    /// A stored format `Platform::reads_stored` says Metal reads is one its
    /// load takes. Its products of one are asked op by op ([`super::lacks`]).
    #[test]
    fn a_format_said_to_be_read_is_one_a_load_takes() {
        let every = Dtype::ALL.into_iter().filter(|d| !d.placed());
        for (stored, axes) in every.flat_map(|d| [(d, 2), (d, 3)]) {
            if let Some(read) = Platform::Metal.reads_stored(stored, axes) {
                assert!(super::stored(read, &ParamLayout::Natural), "{stored:?}");
            }
        }
    }
}
