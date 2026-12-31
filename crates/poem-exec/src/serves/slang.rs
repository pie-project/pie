//! What a Vulkan or WebGPU load refuses of a trace before it reads a weight,
//! stated as data: a host that links neither engine (`ztensor check`) asks it
//! what their one shader library lacks. The load itself names every kernel
//! its fires ask for, and `backend-gpu`'s suite tests that the two say the
//! same.

use poem_ir::{
    Attn, Collective, Def, Dtype, Elemwise, Gather, Linear, Node, Operands as _, Operation, Ssm,
    Trace, Ty, ValueId,
};

use super::{Feature, admit as features, unserved};
use crate::error::KernelError;

/// The features both engines serve.
pub const SERVES: &[Feature] = Feature::ALL;

/// Refuses `trace` (as [`a16`](crate::a16) leaves it) where no Vulkan or
/// WebGPU load of it could answer a request. It says nothing of memory, of a
/// device's limits, or of what only the weights' bytes tell.
///
/// # Errors
///
/// What the trace asks that the shaders do not serve, by name.
pub fn admit(trace: &Trace) -> Result<(), String> {
    features(trace, SERVES).map_err(|why| why.to_string())?;
    if let Some(param) = trace.params.iter().find(|param| !stored(param.dtype)) {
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

/// Whether some kernel reads a weight stored at `dtype`: a plain element, or
/// codes under the scales these engines hold beside them.
fn stored(dtype: Dtype) -> bool {
    use Dtype::{Bf16, Bool, E4m3, E8m0, F16, F32, I8, I16, I32, I64, Mxfp4, U8, U16, U32, U64};
    affine(dtype)
        || matches!(
            dtype,
            Bf16 | F16
                | F32
                | E4m3
                | E8m0
                | Mxfp4
                | Bool
                | I8
                | I16
                | I32
                | I64
                | U8
                | U16
                | U32
                | U64
        )
}

/// Whether `dtype` is codes under scales and biases, a group each.
fn affine(dtype: Dtype) -> bool {
    use Dtype::{U2g32, U2g64, U2g128, U4g32, U4g64, U8g64};
    matches!(dtype, U2g32 | U2g64 | U2g128 | U4g32 | U4g64 | U8g64)
}

/// What `node` lacks of the shaders, by the elements of what it reads and
/// lands.
#[must_use]
pub fn lacks(trace: &Trace, node: &Node) -> Option<KernelError> {
    let element = |v: ValueId| match &trace.values[v.0 as usize].ty {
        Ty::Tensor { dtype, .. } => Some(*dtype),
        _ => None,
    };
    let weight = |v: ValueId| match trace.values[v.0 as usize].def {
        Def::Weight(at) => trace.params.get(at as usize).map(|param| param.dtype),
        _ => None,
    };
    let op = node.op.name();
    let no = |dtype| Some(KernelError::DtypeUnsupported { op, dtype });
    let unread = |held: Dtype| {
        let detail = format!("its weight is stored as {held:?}");
        Some(KernelError::Unstamped { op, detail })
    };
    let f32 = |v: ValueId| element(v) == Some(Dtype::F32);
    match &node.op {
        Operation::Collective(Collective::Dispatch { .. } | Collective::Combine { .. })
        | Operation::Linear(
            Linear::Matmul { quant: Some(_), .. }
            | Linear::IndexedMatmul { quant: Some(_), .. }
            | Linear::WeightedSum { weights: None, .. },
        )
        | Operation::Gather(Gather::Embed {
            scales: Some(_), ..
        }) => Some(KernelError::Unsupported { op }),
        // A lane's one f32 row, or one landed in f32, is multiplied by f32
        // weights too; every other row is bf16.
        Operation::Linear(Linear::Matmul {
            act, w, logits, y, ..
        }) => {
            let lane = !logits && (f32(*act) || f32(*y));
            match weight(*w) {
                Some(held)
                    if held == Dtype::Bf16 || affine(held) || (lane && held == Dtype::F32) =>
                {
                    [*act, *y]
                        .into_iter()
                        .find(|v| !lane && f32(*v))
                        .and_then(|_| no(Dtype::F32))
                }
                Some(held) => unread(held),
                None => None,
            }
        }
        // A bank of experts is read dense, or in the codes the cache streams.
        Operation::Linear(Linear::IndexedMatmul { x, bank, .. }) => match weight(*bank) {
            _ if f32(*x) => no(Dtype::F32),
            Some(held) if held != Dtype::Bf16 && held != Dtype::Mxfp4 && !affine(held) => {
                unread(held)
            }
            _ => None,
        },
        Operation::Linear(Linear::MatmulGrouped { x, w, .. }) => match weight(*w) {
            _ if f32(*x) => no(Dtype::F32),
            Some(held) if held != Dtype::Bf16 && !affine(held) => unread(held),
            _ => None,
        },
        // A plain table's rows land as they are, side by side or summed in
        // bf16 alone.
        Operation::Gather(Gather::Embed {
            table,
            weights,
            concat,
            y,
            ..
        }) => match weight(*table) {
            Some(Dtype::Bf16) if !f32(*y) => None,
            Some(Dtype::F32) if f32(*y) && weights.is_none() && !concat => None,
            Some(held) if affine(held) && weights.is_none() => None,
            Some(held) => unread(held),
            None => None,
        },
        // What a program computing in f32 throughout reaches: rows these
        // kernels read in bf16 alone.
        Operation::Attn(Attn::KvAppend { k: x, .. })
        | Operation::Elemwise(Elemwise::Rope { q: x, .. })
        | Operation::Gather(
            Gather::SplitHeads { x, .. } | Gather::SplitQkvPadded { packed: x, .. },
        )
        | Operation::Ssm(Ssm::CausalConv1d { x, .. })
            if f32(*x) =>
        {
            no(Dtype::F32)
        }
        _ => None,
    }
}
