//! 6-backend retired-op helper & real catalog deployment leaf-elemwise census.
//!
//! Verifies across all 6 GPU/accelerator backends (`cuda`, `rocm`, `metal`,
//! `vulkan`, `wgpu`, `xla`) plus `cpu` and `cerebras` that:
//! 1. Every retired-op helper in `models/lib/*.poem` (including activations,
//!    `sinusoid`, `sink`, `merge_lse`, `hadamard`, `l2_clip`, `gdn_gates`,
//!    `rmsnorm*`, `layernorm*`, `standardize`, `norm_gate`, `res_blend`, `glu*`,
//!    `clamp`, `softcap`, `add_bias`, `residual_add`, `gated_residual_add`,
//!    `index_rope`, `index_layernorm_rope`, and `short_conv`) is served either
//!    by the backend's `builtin_catalog(target)` (plus CUDA synth) or by its
//!    leaf elemwise floor.
//! 2. Representative catalog deployments covering every model family emit zero
//!    uncovered leaf `Elemwise::*` ops outside each backend's supported leaf
//!    floor (with the exact pre-B1a Metal / pre-B2 Vulkan+WGPU gaps tracked
//!    explicitly until those leaf floors land).

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use poem_compiler::catalog;
use poem_compiler::fuse::{cover, select};
use poem_compiler::kernels;
use poem_ir::{
    BinaryOp, ConvOut, Def, Dim, Dtype, Elemwise, KernelStage, MropeForm, Operation, Platform,
    ReduceAxis, ReduceOp, RopeForm, Ssm, Trace, Turn, Ty, UnaryOp, ValueId,
};

const LIBS: [(&str, &str); 6] = [
    (
        "//lib/norm.poem",
        include_str!("../../../../models/lib/norm.poem"),
    ),
    (
        "//lib/elemwise.poem",
        include_str!("../../../../models/lib/elemwise.poem"),
    ),
    (
        "//lib/mlp.poem",
        include_str!("../../../../models/lib/mlp.poem"),
    ),
    (
        "//lib/ssm.poem",
        include_str!("../../../../models/lib/ssm.poem"),
    ),
    (
        "//lib/attn.poem",
        include_str!("../../../../models/lib/attn.poem"),
    ),
    (
        "//lib/hyper.poem",
        include_str!("../../../../models/lib/hyper.poem"),
    ),
];

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Backend {
    Cuda,
    Rocm,
    Metal,
    Vulkan,
    Wgpu,
    Xla,
    Cpu,
    Cerebras,
}

impl Backend {
    const SIX: [Backend; 6] = [
        Backend::Cuda,
        Backend::Rocm,
        Backend::Metal,
        Backend::Vulkan,
        Backend::Wgpu,
        Backend::Xla,
    ];

    const ALL: [Backend; 8] = [
        Backend::Cuda,
        Backend::Rocm,
        Backend::Metal,
        Backend::Vulkan,
        Backend::Wgpu,
        Backend::Xla,
        Backend::Cpu,
        Backend::Cerebras,
    ];

    fn name(self) -> &'static str {
        match self {
            Backend::Cuda => "cuda",
            Backend::Rocm => "rocm",
            Backend::Metal => "metal",
            Backend::Vulkan => "vulkan",
            Backend::Wgpu => "wgpu",
            Backend::Xla => "xla",
            Backend::Cpu => "cpu",
            Backend::Cerebras => "cerebras",
        }
    }

    fn platform(self) -> Platform {
        match self {
            Backend::Cuda | Backend::Rocm | Backend::Cpu => Platform::Cuda,
            Backend::Metal => Platform::Metal,
            Backend::Vulkan => Platform::Vulkan,
            Backend::Wgpu => Platform::Wgpu,
            Backend::Xla => Platform::Xla,
            Backend::Cerebras => Platform::Cerebras,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum BroadcastKind {
    SameShape,
    Scalar,
    RowScalar,
    Weight1DFull,
    Weight1DRepeat,
    HeadBroadcast,
    Other,
}

impl fmt::Display for BroadcastKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BroadcastKind::SameShape => write!(f, "same"),
            BroadcastKind::Scalar => write!(f, "scalar"),
            BroadcastKind::RowScalar => write!(f, "row_scalar"),
            BroadcastKind::Weight1DFull => write!(f, "w1d_full"),
            BroadcastKind::Weight1DRepeat => write!(f, "w1d_repeat"),
            BroadcastKind::HeadBroadcast => write!(f, "head_bcast"),
            BroadcastKind::Other => write!(f, "other_bcast"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum ReduceAxisKind {
    Row,
    Head,
    Stride,
}

impl fmt::Display for ReduceAxisKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            ReduceAxisKind::Row => write!(f, "Row"),
            ReduceAxisKind::Head => write!(f, "Head"),
            ReduceAxisKind::Stride => write!(f, "Stride"),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum RopeTurnKind {
    Full { interleaved: bool },
    Partial,
    Last,
    Yarn,
    MropeInterleaved,
    MropeBlocked,
    MropeSplit,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Dt(Dtype);

impl Dt {
    fn rank(self) -> u8 {
        match self.0 {
            Dtype::F32 => 0,
            Dtype::Bf16 => 1,
            Dtype::F16 => 2,
            Dtype::I32 => 3,
            Dtype::U32 => 4,
            Dtype::I64 => 5,
            Dtype::U8 => 6,
            _ => 255,
        }
    }
}

impl PartialOrd for Dt {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for Dt {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.rank()
            .cmp(&other.rank())
            .then_with(|| format!("{:?}", self.0).cmp(&format!("{:?}", other.0)))
    }
}

impl fmt::Display for Dt {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:?}", self.0)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
enum LeafOp {
    Unary {
        op: &'static str,
        src_dt: Dt,
        dst_dt: Dt,
    },
    Binary {
        op: &'static str,
        x_dt: Dt,
        y_dt: Dt,
        z_dt: Dt,
        bcast: BroadcastKind,
    },
    Select {
        cond_dt: Dt,
        a_dt: Dt,
        b_dt: Dt,
        y_dt: Dt,
        bcast: BroadcastKind,
    },
    Fill {
        dst_dt: Dt,
    },
    Cast {
        src_dt: Dt,
        dst_dt: Dt,
    },
    Reduce {
        op: &'static str,
        axis: ReduceAxisKind,
        src_dt: Dt,
        dst_dt: Dt,
    },
    Iota {
        dst_dt: Dt,
    },
    Peer {
        x_dt: Dt,
        at_dt: Dt,
        y_dt: Dt,
    },
    BitUnpack {
        bits: u8,
        signed: bool,
        src_dt: Dt,
        dst_dt: Dt,
    },
    Rope {
        turn: RopeTurnKind,
        has_freqs: bool,
        has_k: bool,
        q_dt: Dt,
    },
    RopeAxes {
        form: &'static str,
        x_dt: Dt,
    },
    RelativeBucketBias {
        emb_dt: Dt,
    },
}

impl fmt::Display for LeafOp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            LeafOp::Unary { op, src_dt, dst_dt } => {
                write!(f, "Unary({op}, {src_dt}->{dst_dt})")
            }
            LeafOp::Binary {
                op,
                x_dt,
                y_dt,
                z_dt,
                bcast,
            } => write!(f, "Binary({op}, {x_dt},{y_dt}->{z_dt}, {bcast})"),
            LeafOp::Select {
                cond_dt,
                a_dt,
                b_dt,
                y_dt,
                bcast,
            } => write!(f, "Select({cond_dt}?{a_dt}:{b_dt}->{y_dt}, {bcast})"),
            LeafOp::Fill { dst_dt } => write!(f, "Fill({dst_dt})"),
            LeafOp::Cast { src_dt, dst_dt } => write!(f, "Cast({src_dt}->{dst_dt})"),
            LeafOp::Reduce {
                op,
                axis,
                src_dt,
                dst_dt,
            } => write!(f, "Reduce({op}, {axis}, {src_dt}->{dst_dt})"),
            LeafOp::Iota { dst_dt } => write!(f, "Iota({dst_dt})"),
            LeafOp::Peer { x_dt, at_dt, y_dt } => {
                write!(f, "Peer({x_dt}[{at_dt}]->{y_dt})")
            }
            LeafOp::BitUnpack {
                bits,
                signed,
                src_dt,
                dst_dt,
            } => write!(
                f,
                "BitUnpack({bits}b, signed={signed}, {src_dt}->{dst_dt})"
            ),
            LeafOp::Rope {
                turn,
                has_freqs,
                has_k,
                q_dt,
            } => write!(
                f,
                "Rope({turn:?}, freqs={has_freqs}, k={has_k}, {q_dt})"
            ),
            LeafOp::RopeAxes { form, x_dt } => write!(f, "RopeAxes({form}, {x_dt})"),
            LeafOp::RelativeBucketBias { emb_dt } => {
                write!(f, "RelativeBucketBias({emb_dt})")
            }
        }
    }
}

fn unary_op_name(op: UnaryOp) -> &'static str {
    match op {
        UnaryOp::Exp => "Exp",
        UnaryOp::Log => "Log",
        UnaryOp::Recip => "Recip",
        UnaryOp::Sin => "Sin",
        UnaryOp::Cos => "Cos",
        UnaryOp::Sqrt => "Sqrt",
        UnaryOp::Rsqrt => "Rsqrt",
        UnaryOp::Tanh => "Tanh",
        UnaryOp::Erf => "Erf",
        UnaryOp::Floor => "Floor",
        UnaryOp::Neg => "Neg",
        UnaryOp::Abs => "Abs",
        UnaryOp::Sign => "Sign",
        UnaryOp::Sigmoid => "Sigmoid",
        UnaryOp::Silu => "Silu",
        UnaryOp::Gelu { tanh: true } => "GeluTanh",
        UnaryOp::Gelu { tanh: false } => "GeluErf",
    }
}

fn binary_op_name(op: BinaryOp) -> &'static str {
    match op {
        BinaryOp::Add => "Add",
        BinaryOp::Sub => "Sub",
        BinaryOp::Mul => "Mul",
        BinaryOp::Div => "Div",
        BinaryOp::Mod => "Mod",
        BinaryOp::Max => "Max",
        BinaryOp::Min => "Min",
        BinaryOp::Pow => "Pow",
        BinaryOp::Gt => "Gt",
        BinaryOp::Ge => "Ge",
        BinaryOp::Eq => "Eq",
        BinaryOp::Ne => "Ne",
        BinaryOp::Lt => "Lt",
        BinaryOp::Le => "Le",
    }
}

fn reduce_op_name(op: ReduceOp) -> &'static str {
    match op {
        ReduceOp::Sum => "Sum",
        ReduceOp::Max => "Max",
        ReduceOp::Min => "Min",
    }
}

fn rope_form_name(form: RopeForm) -> &'static str {
    match form {
        RopeForm::Interleaved => "Interleaved",
        RopeForm::Neox => "Neox",
        RopeForm::Split => "Split",
        RopeForm::SplitLadder => "SplitLadder",
    }
}

fn val_dtype(trace: &Trace, id: ValueId) -> Dt {
    Dt(match &trace.values[id.0 as usize].ty {
        Ty::Tensor { dtype, .. } => *dtype,
        _ => Dtype::F32,
    })
}

fn val_shape(trace: &Trace, id: ValueId) -> &[Dim] {
    match &trace.values[id.0 as usize].ty {
        Ty::Tensor { shape, .. } => shape.as_slice(),
        _ => &[],
    }
}

fn is_weight_or_const_row(trace: &Trace, id: ValueId) -> bool {
    let decl = &trace.values[id.0 as usize];
    matches!(decl.def, Def::Weight(_))
        || matches!(
            val_shape(trace, id),
            [Dim::Const(_)] | [Dim::Const(1), Dim::Const(_)]
        )
}

fn classify_operand_bcast(trace: &Trace, op_id: ValueId, out_id: ValueId) -> BroadcastKind {
    let op_s = val_shape(trace, op_id);
    let out_s = val_shape(trace, out_id);
    if op_s == out_s {
        return BroadcastKind::SameShape;
    }
    let out_w = match out_s.last() {
        Some(Dim::Const(w)) => Some(*w),
        _ => None,
    };
    let op_is_const_row = is_weight_or_const_row(trace, op_id);
    match (op_s, out_s) {
        ([Dim::Const(1)], _) | ([Dim::Const(1), Dim::Const(1)], _) => BroadcastKind::Scalar,
        ([r], [out_r, _]) if r == out_r => BroadcastKind::RowScalar,
        ([r, Dim::Const(1)], [out_r, _]) if r == out_r => BroadcastKind::RowScalar,
        ([Dim::Const(w)], _) | ([Dim::Const(1), Dim::Const(w)], _) if op_is_const_row => {
            if Some(*w) == out_w {
                BroadcastKind::Weight1DFull
            } else if let Some(ow) = out_w
                && *w > 0
                && ow.is_multiple_of(*w)
            {
                BroadcastKind::Weight1DRepeat
            } else {
                BroadcastKind::Other
            }
        }
        ([r, Dim::Const(w)], [out_r, Dim::Const(ow)]) if r == out_r => {
            if *w == 1 {
                BroadcastKind::RowScalar
            } else if *w > 0 && ow.is_multiple_of(*w) {
                BroadcastKind::HeadBroadcast
            } else {
                BroadcastKind::Other
            }
        }
        _ => BroadcastKind::Other,
    }
}

fn merge_bcast(a: BroadcastKind, b: BroadcastKind) -> BroadcastKind {
    a.max(b)
}

fn classify_elemwise(trace: &Trace, ew: &Elemwise) -> LeafOp {
    match ew {
        Elemwise::Unary { x, op, y } => LeafOp::Unary {
            op: unary_op_name(*op),
            src_dt: val_dtype(trace, *x),
            dst_dt: val_dtype(trace, *y),
        },
        Elemwise::Binary { x, y, op, z } => {
            let bx = classify_operand_bcast(trace, *x, *z);
            let by = classify_operand_bcast(trace, *y, *z);
            LeafOp::Binary {
                op: binary_op_name(*op),
                x_dt: val_dtype(trace, *x),
                y_dt: val_dtype(trace, *y),
                z_dt: val_dtype(trace, *z),
                bcast: merge_bcast(bx, by),
            }
        }
        Elemwise::Select { cond, a, b, y } => {
            let bc = classify_operand_bcast(trace, *cond, *y);
            let ba = classify_operand_bcast(trace, *a, *y);
            let bb = classify_operand_bcast(trace, *b, *y);
            LeafOp::Select {
                cond_dt: val_dtype(trace, *cond),
                a_dt: val_dtype(trace, *a),
                b_dt: val_dtype(trace, *b),
                y_dt: val_dtype(trace, *y),
                bcast: merge_bcast(bc, merge_bcast(ba, bb)),
            }
        }
        Elemwise::Fill { y, .. } => LeafOp::Fill {
            dst_dt: val_dtype(trace, *y),
        },
        Elemwise::Cast { x, y } => LeafOp::Cast {
            src_dt: val_dtype(trace, *x),
            dst_dt: val_dtype(trace, *y),
        },
        Elemwise::Reduce { x, op, axis, y } => LeafOp::Reduce {
            op: reduce_op_name(*op),
            axis: match axis {
                ReduceAxis::Row => ReduceAxisKind::Row,
                ReduceAxis::Head(_) => ReduceAxisKind::Head,
                ReduceAxis::Stride(_) => ReduceAxisKind::Stride,
            },
            src_dt: val_dtype(trace, *x),
            dst_dt: val_dtype(trace, *y),
        },
        Elemwise::Iota { y, .. } => LeafOp::Iota {
            dst_dt: val_dtype(trace, *y),
        },
        Elemwise::Peer { x, at, y } => LeafOp::Peer {
            x_dt: val_dtype(trace, *x),
            at_dt: val_dtype(trace, *at),
            y_dt: val_dtype(trace, *y),
        },
        Elemwise::BitUnpack {
            x, bits, signed, y, ..
        } => LeafOp::BitUnpack {
            bits: *bits,
            signed: *signed,
            src_dt: val_dtype(trace, *x),
            dst_dt: val_dtype(trace, *y),
        },
        Elemwise::Rope {
            q,
            k,
            turn,
            freqs,
            ..
        } => LeafOp::Rope {
            turn: match turn {
                Turn::Full { interleaved } => RopeTurnKind::Full {
                    interleaved: *interleaved,
                },
                Turn::Partial { .. } => RopeTurnKind::Partial,
                Turn::Last { .. } => RopeTurnKind::Last,
                Turn::Yarn { .. } => RopeTurnKind::Yarn,
                Turn::Mrope {
                    form: MropeForm::Interleaved,
                    ..
                } => RopeTurnKind::MropeInterleaved,
                Turn::Mrope {
                    form: MropeForm::Blocked,
                    ..
                } => RopeTurnKind::MropeBlocked,
                Turn::Mrope {
                    form: MropeForm::Split,
                    ..
                } => RopeTurnKind::MropeSplit,
            },
            has_freqs: freqs.is_some(),
            has_k: k.is_some(),
            q_dt: val_dtype(trace, *q),
        },
        Elemwise::RopeAxes { x, form, .. } => LeafOp::RopeAxes {
            form: rope_form_name(*form),
            x_dt: val_dtype(trace, *x),
        },
        Elemwise::RelativeBucketBias { embedding, .. } => LeafOp::RelativeBucketBias {
            emb_dt: val_dtype(trace, *embedding),
        },
    }
}

/// Supported dtypes for the CUDA / ROCm Reference Floor (`floor/mod.rs` &
/// `kernels_rocm/elemwise/pointwise.rs`).
fn is_cuda_rocm_floor_dtype(dt: Dt) -> bool {
    matches!(
        dt.0,
        Dtype::F32 | Dtype::Bf16 | Dtype::F16 | Dtype::I32 | Dtype::U32 | Dtype::I64
    )
}

/// Exact leaf `Elemwise::*` floor implemented by `crates/engine-cuda/src/dispatch/elemwise.rs`
/// + `crates/engine-cuda/src/floor/mod.rs` (CUDA) and `kernels_rocm/elemwise/pointwise.rs` (ROCm).
fn supports_cuda_or_rocm_floor(op: &LeafOp, is_rocm: bool) -> bool {
    match op {
        LeafOp::Unary { src_dt, dst_dt, .. } => {
            is_cuda_rocm_floor_dtype(*src_dt) && is_cuda_rocm_floor_dtype(*dst_dt)
        }
        LeafOp::Binary {
            x_dt, y_dt, z_dt, ..
        } => {
            is_cuda_rocm_floor_dtype(*x_dt)
                && is_cuda_rocm_floor_dtype(*y_dt)
                && is_cuda_rocm_floor_dtype(*z_dt)
        }
        LeafOp::Select {
            cond_dt,
            a_dt,
            b_dt,
            y_dt,
            ..
        } => {
            is_cuda_rocm_floor_dtype(*cond_dt)
                && is_cuda_rocm_floor_dtype(*a_dt)
                && is_cuda_rocm_floor_dtype(*b_dt)
                && is_cuda_rocm_floor_dtype(*y_dt)
        }
        LeafOp::Fill { dst_dt } | LeafOp::Iota { dst_dt } => is_cuda_rocm_floor_dtype(*dst_dt),
        LeafOp::Cast { src_dt, dst_dt } => {
            is_cuda_rocm_floor_dtype(*src_dt) && is_cuda_rocm_floor_dtype(*dst_dt)
        }
        LeafOp::Reduce { src_dt, dst_dt, .. } => {
            is_cuda_rocm_floor_dtype(*src_dt) && is_cuda_rocm_floor_dtype(*dst_dt)
        }
        LeafOp::Peer { x_dt, at_dt, y_dt } => {
            is_cuda_rocm_floor_dtype(*x_dt)
                && is_cuda_rocm_floor_dtype(*at_dt)
                && is_cuda_rocm_floor_dtype(*y_dt)
        }
        LeafOp::BitUnpack { .. } => false,
        LeafOp::Rope {
            turn, has_freqs, ..
        } => {
            if *has_freqs {
                !is_rocm
                    && !matches!(
                        turn,
                        RopeTurnKind::MropeBlocked | RopeTurnKind::MropeSplit
                    )
            } else {
                true
            }
        }
        LeafOp::RopeAxes { .. } | LeafOp::RelativeBucketBias { .. } => true,
    }
}

/// Exact leaf `Elemwise::*` floor implemented by `crates/engine-xla/src/dispatch/elemwise.rs`.
fn supports_xla_floor(op: &LeafOp) -> bool {
    let fdt = |dt: Dt| matches!(dt.0, Dtype::F32 | Dtype::Bf16 | Dtype::F16);
    let idt = |dt: Dt| {
        matches!(
            dt.0,
            Dtype::F32 | Dtype::Bf16 | Dtype::F16 | Dtype::I32 | Dtype::U32
        )
    };
    match op {
        LeafOp::Unary { dst_dt, .. } | LeafOp::Fill { dst_dt } => fdt(*dst_dt),
        LeafOp::Binary { z_dt, bcast, .. } => {
            idt(*z_dt)
                && !matches!(
                    bcast,
                    BroadcastKind::Weight1DRepeat | BroadcastKind::Other
                )
        }
        LeafOp::Select { y_dt, bcast, .. } => {
            fdt(*y_dt)
                && !matches!(
                    bcast,
                    BroadcastKind::HeadBroadcast
                        | BroadcastKind::Weight1DRepeat
                        | BroadcastKind::Other
                )
        }
        LeafOp::Cast { dst_dt, .. } => idt(*dst_dt),
        LeafOp::Reduce { .. } | LeafOp::Iota { .. } => true,
        LeafOp::Peer { y_dt, .. } => fdt(*y_dt),
        LeafOp::BitUnpack { .. } => false,
        LeafOp::Rope { has_freqs, .. } => !*has_freqs,
        LeafOp::RopeAxes { .. } | LeafOp::RelativeBucketBias { .. } => true,
    }
}

/// Exact leaf `Elemwise::*` floor implemented by Metal (B1a) in
/// `crates/engine-metal/src/dispatch/elemwise.rs` and
/// `crates/engine-metal/src/kernels_metal/elemwise/pointwise.rs`.
fn supports_metal_floor(op: &LeafOp) -> bool {
    let fdt = |dt: Dt| matches!(dt.0, Dtype::Bf16 | Dtype::F32 | Dtype::F16);
    match op {
        LeafOp::Unary { src_dt, dst_dt, .. } => src_dt == dst_dt && fdt(*src_dt),
        LeafOp::Binary {
            x_dt, y_dt, z_dt, ..
        } => matches!(
            (x_dt.0, y_dt.0, z_dt.0),
            (Dtype::F32, Dtype::F32, Dtype::F32)
                | (Dtype::Bf16, Dtype::Bf16, Dtype::Bf16)
                | (Dtype::F32, Dtype::Bf16, Dtype::F32)
                | (Dtype::Bf16, Dtype::F32, Dtype::F32)
                | (Dtype::Bf16, Dtype::Bf16, Dtype::F32)
                | (Dtype::F32, Dtype::F32, Dtype::Bf16)
                | (Dtype::F32, Dtype::Bf16, Dtype::Bf16)
                | (Dtype::Bf16, Dtype::F32, Dtype::Bf16)
                | (Dtype::F16, Dtype::F16, Dtype::F16)
                | (Dtype::F32, Dtype::F16, Dtype::F32)
                | (Dtype::F16, Dtype::F32, Dtype::F32)
                | (Dtype::F16, Dtype::F16, Dtype::F32)
                | (Dtype::F32, Dtype::F32, Dtype::F16)
        ),
        LeafOp::Select {
            cond_dt,
            a_dt,
            b_dt,
            y_dt,
            ..
        } => matches!(
            (cond_dt.0, a_dt.0, b_dt.0, y_dt.0),
            (Dtype::F32, Dtype::F32, Dtype::F32, Dtype::F32)
                | (Dtype::F32, Dtype::Bf16, Dtype::Bf16, Dtype::Bf16)
                | (Dtype::Bf16, Dtype::Bf16, Dtype::Bf16, Dtype::Bf16)
                | (Dtype::F32, Dtype::F16, Dtype::F16, Dtype::F16)
                | (Dtype::F16, Dtype::F16, Dtype::F16, Dtype::F16)
                | (Dtype::F32, Dtype::F32, Dtype::Bf16, Dtype::F32)
                | (Dtype::F32, Dtype::Bf16, Dtype::F32, Dtype::F32)
                | (Dtype::F32, Dtype::F32, Dtype::F16, Dtype::F32)
                | (Dtype::F32, Dtype::F16, Dtype::F32, Dtype::F32)
                | (Dtype::Bf16, Dtype::F32, Dtype::F32, Dtype::F32)
        ),
        LeafOp::Cast { src_dt, dst_dt } => {
            src_dt == dst_dt
                || matches!(
                    (src_dt.0, dst_dt.0),
                    (Dtype::F32, Dtype::Bf16)
                        | (Dtype::Bf16, Dtype::F32)
                        | (Dtype::I32, Dtype::F32)
                        | (Dtype::F32, Dtype::I32)
                        | (Dtype::F16, Dtype::F32)
                        | (Dtype::F32, Dtype::F16)
                        | (Dtype::Bf16, Dtype::F16)
                        | (Dtype::F16, Dtype::Bf16)
                )
        }
        LeafOp::Fill { dst_dt } | LeafOp::Iota { dst_dt } => fdt(*dst_dt),
        LeafOp::Reduce { src_dt, dst_dt, .. } => matches!(
            (src_dt.0, dst_dt.0),
            (Dtype::F32, Dtype::F32)
                | (Dtype::Bf16, Dtype::F32)
                | (Dtype::F16, Dtype::F32)
                | (Dtype::Bf16, Dtype::Bf16)
        ),
        LeafOp::Peer { x_dt, at_dt, y_dt } => matches!(
            (x_dt.0, at_dt.0, y_dt.0),
            (Dtype::F32, Dtype::F32, Dtype::F32)
                | (Dtype::Bf16, Dtype::F32, Dtype::Bf16)
                | (Dtype::Bf16, Dtype::Bf16, Dtype::Bf16)
                | (Dtype::F16, Dtype::F32, Dtype::F16)
        ),
        LeafOp::BitUnpack { .. } => false,
        LeafOp::Rope { has_freqs, .. } => !*has_freqs,
        LeafOp::RopeAxes { x_dt, .. } => matches!(x_dt.0, Dtype::Bf16 | Dtype::F32),
        LeafOp::RelativeBucketBias { .. } => true,
    }
}

/// Current (pre-B2) leaf `Elemwise::*` floor implemented in
/// `crates/engine-gpu/src/dispatch/elemwise.rs` & `kernels/{vulkan,wgpu}/elemwise/elemwise.poem`.
fn supports_gpu_current_floor(op: &LeafOp) -> bool {
    let gdt = |dt: Dt| matches!(dt.0, Dtype::Bf16 | Dtype::F32);
    match op {
        LeafOp::Unary { op, src_dt, dst_dt } => {
            src_dt == dst_dt
                && gdt(*src_dt)
                && matches!(*op, "Silu" | "GeluTanh" | "GeluErf" | "Tanh" | "Sqrt")
        }
        LeafOp::Binary {
            op,
            x_dt,
            y_dt,
            z_dt,
            bcast,
        } => {
            if matches!(*op, "Add" | "Mul" | "Div" | "Mod")
                && *bcast == BroadcastKind::SameShape
                && x_dt == z_dt
                && y_dt == z_dt
                && gdt(*z_dt)
            {
                true
            } else {
                *op == "Mul"
                    && *bcast == BroadcastKind::Scalar
                    && x_dt.0 == Dtype::Bf16
                    && y_dt.0 == Dtype::Bf16
                    && z_dt.0 == Dtype::Bf16
            }
        }
        LeafOp::Cast { src_dt, dst_dt } => {
            (src_dt == dst_dt && matches!(src_dt.0, Dtype::Bf16 | Dtype::F32 | Dtype::I32))
                || (src_dt.0 == Dtype::F32 && dst_dt.0 == Dtype::Bf16)
        }
        LeafOp::Fill { .. }
        | LeafOp::Select { .. }
        | LeafOp::Reduce { .. }
        | LeafOp::Iota { .. }
        | LeafOp::Peer { .. }
        | LeafOp::BitUnpack { .. }
        | LeafOp::RelativeBucketBias { .. } => false,
        LeafOp::Rope { has_freqs, .. } => !*has_freqs,
        LeafOp::RopeAxes { x_dt, .. } => gdt(*x_dt),
    }
}

/// Target full leaf `Elemwise::*` floor (CUDA, ROCm, Metal, XLA, CPU already
/// implement this; Vulkan/WGPU B2 brings `engine-gpu` to the same parity).
fn supports_target_full_floor(backend: Backend, op: &LeafOp) -> bool {
    match backend {
        Backend::Cpu => true,
        Backend::Cuda => supports_cuda_or_rocm_floor(op, false),
        Backend::Rocm => supports_cuda_or_rocm_floor(op, true),
        Backend::Metal => supports_metal_floor(op),
        Backend::Xla => supports_xla_floor(op),
        Backend::Vulkan | Backend::Wgpu => supports_cuda_or_rocm_floor(op, true),
        Backend::Cerebras => false,
    }
}

fn supports_current_floor(backend: Backend, op: &LeafOp) -> bool {
    match backend {
        Backend::Cpu => true,
        Backend::Cuda => supports_cuda_or_rocm_floor(op, false),
        Backend::Rocm => supports_cuda_or_rocm_floor(op, true),
        Backend::Metal => supports_metal_floor(op),
        Backend::Xla => supports_xla_floor(op),
        Backend::Vulkan | Backend::Wgpu => supports_gpu_current_floor(op),
        Backend::Cerebras => false,
    }
}

fn supports_short_conv(backend: Backend, has_coeff: bool) -> bool {
    match backend {
        Backend::Cuda | Backend::Rocm | Backend::Metal | Backend::Cpu | Backend::Cerebras => true,
        Backend::Xla => !has_coeff,
        Backend::Vulkan | Backend::Wgpu => false,
    }
}

/// Exact set of leaf `Elemwise::*` ops currently missing from `engine-gpu`
/// (`crates/engine-gpu/src/dispatch/elemwise.rs`, shared by Vulkan and WGPU)
/// that B2 will add to reach CUDA/ROCm/Metal parity.
fn is_b2_pending_gpu_leaf(op: &LeafOp) -> bool {
    !supports_gpu_current_floor(op) && supports_cuda_or_rocm_floor(op, true)
}

/// Runs a backend's real cover pipeline over `raw` using a pre-compiled catalog.
fn run_backend_covers(
    backend: Backend,
    catalog: &select::CompiledCatalog,
    raw: Trace,
    allow_cuda_chains: bool,
) -> Trace {
    let locked = BTreeMap::new();
    match backend {
        Backend::Cuda => {
            let t = select::annotate_specs_where(
                raw,
                catalog,
                |s| s.stage == KernelStage::Pre,
                &locked,
            );
            let (t, _) = cover::annotate_anchors(t, &|_, _, _| true);
            let t = select::annotate_specs_where(
                t,
                catalog,
                |s| s.stage == KernelStage::PostAnchor && s.unconditional,
                &locked,
            );
            let t = if allow_cuda_chains {
                let (t, _) = cover::annotate_chains(t, &|region, _, _| {
                    region.width > 0 && region.width <= 8192 && region.width.is_multiple_of(8)
                });
                t
            } else {
                t
            };
            select::annotate_specs_where(
                t,
                catalog,
                |s| s.stage == KernelStage::PostChain && s.unconditional,
                &locked,
            )
        }
        Backend::Rocm => {
            let t = select::annotate_specs_where(
                raw,
                catalog,
                |s| s.stage == KernelStage::Pre,
                &locked,
            );
            let t = select::annotate_specs_where(
                t,
                catalog,
                |s| s.stage == KernelStage::PostAnchor,
                &locked,
            );
            select::annotate_specs_where(
                t,
                catalog,
                |s| s.stage == KernelStage::PostChain,
                &locked,
            )
        }
        Backend::Metal | Backend::Vulkan | Backend::Wgpu | Backend::Xla | Backend::Cerebras => {
            select::annotate_specs(raw, catalog, &locked)
        }
        Backend::Cpu => raw,
    }
}

fn catalog_for(backend: Backend) -> select::CompiledCatalog {
    match backend {
        Backend::Cpu => kernels::empty_catalog(),
        _ => kernels::builtin_catalog(backend.name()),
    }
}

fn collect_uncovered_leaf_ops(trace: &Trace) -> BTreeMap<LeafOp, usize> {
    let owner = poem_ir::cover::cover_of_node(&trace.covers, trace.nodes.len());
    let mut hist: BTreeMap<LeafOp, usize> = BTreeMap::new();
    for (idx, node) in trace.nodes.iter().enumerate() {
        if owner[idx].is_some() {
            continue;
        }
        if let Operation::Elemwise(ew) = &node.op {
            *hist.entry(classify_elemwise(trace, ew)).or_insert(0) += 1;
        }
    }
    hist
}

#[test]
fn retired_op_helper_census_across_all_6_backends() {
    let snippet = r#"
load("//lib/norm.poem", "l2_clip", "rmsnorm", "rmsnorm_plus_one", "rmsnorm_per_head", "rmsnorm_per_head_plus_one", "rmsnorm_no_scale", "rmsnorm_grouped_plus_one", "rmsnorm_gated", "rmsnorm_gated_by", "layernorm", "layernorm_no_scale", "standardize", "norm_gate")
load("//lib/elemwise.poem", "copy", "message_mix", "residual_add", "gated_residual_add", "add_bias", "clamp", "clamp_learned", "snake", "res_blend", "gate_sigmoid_mul", "gate_sigmoid_mul_heads", "ple_gate", "modulate", "hadamard_plain", "hadamard_signed", "sinusoid")
load("//lib/mlp.poem", "glu", "gating", "gelu_tanh", "relu2", "moe_bias_sum", "moe_sigmoid_gate_add")
load("//lib/ssm.poem", "gdn_gates")
load("//lib/attn.poem", "logit_softcap", "sink", "merge_lse", "mla_latents", "mla_latents_rope", "index_rope", "index_layernorm_rope")
load("//lib/hyper.poem", "hc_rmsnorm_f32", "hc_gates", "hc_gates_independent", "hc_collapse", "hc_fold", "hc_mix", "hc_inject")

def _case(name, build):
    pattern_def(
        symbol = name,
        patterns = [build],
        ins = [],
        outs = ["out"],
        attrs = [],
        priority = 1,
    )

# Activation helpers (act.*)
_case("act_silu", lambda p: p.export("out", ops.elemwise.silu(p.rows("x", 128))))
_case("act_gelu_erf", lambda p: p.export("out", ops.elemwise.gelu(p.rows("x", 128), False)))
_case("act_gelu_tanh", lambda p: p.export("out", gelu_tanh(p.rows("x", 128))))
_case("act_relu", lambda p: p.export("out", p.rows("x", 128).cast(dtype.f32).max(0.0).cast(dtype.bf16)))
_case("act_relu2", lambda p: p.export("out", relu2(p.rows("x", 128))))
_case("act_sigmoid", lambda p: p.export("out", p.rows("x", 128).cast(dtype.f32).sigmoid().cast(dtype.bf16)))
_case("act_tanh", lambda p: p.export("out", ops.elemwise.tanh(p.rows("x", 128))))
_case("act_softplus", lambda p: (
    lambda z: p.export("out", z.gt(20.0).select(z, (z.exp() + z.fill(1.0)).log()))
)(p.tensor("x", ["tokens", 128], dtype.f32)))

# Sinusoid, sink, merge_lse, hadamard, l2_clip, gdn_gates
_case("sinusoid_flip", lambda p: p.export("out", sinusoid(p.tensor("t", ["tokens", 1], dtype.f32), 256, 10000.0, True, 1.0)))
_case("sinusoid_noflip", lambda p: p.export("out", sinusoid(p.tensor("t", ["tokens", 1], dtype.f32), 256, 10000.0, False, 1.0)))
_case("sink", lambda p: p.export("out", sink(p.rows("o", 256), p.tensor("lse", ["tokens", 4], dtype.f32), p.weight("w", [4], dtype.f32), 64)))
_case("merge_lse", lambda p: p.export("out", merge_lse(p.rows("o1", 256), p.tensor("l1", ["tokens", 4], dtype.f32), p.rows("o2", 256), p.tensor("l2", ["tokens", 4], dtype.f32), 4, 64)[0]))
_case("hadamard_plain", lambda p: p.export("out", hadamard_plain(p.rows("x", 128), 64)))
_case("hadamard_signed", lambda p: p.export("out", hadamard_signed(p.rows("x", 128), 64, p.weight("s", [128]))))
_case("l2_clip", lambda p: p.export("out", l2_clip(p.rows("x", 256), 16, 8.0)))
_case("l2_clip_scaled", lambda p: p.export("out", l2_clip(p.rows("x", 256), 64, 22.6, scale = p.weight("s", [256]))))
_case("gdn_gates", lambda p: p.export("out", gdn_gates(p.rows("ba", 32), p.weight("dt", [16]), p.weight("alog", [16], dtype.f32))))

# Norms
_case("rmsnorm", lambda p: p.export("out", rmsnorm(p.rows("x", 128), p.weight("w", [128]), 1e-6)))
_case("rmsnorm_plus_one", lambda p: p.export("out", rmsnorm_plus_one(p.rows("x", 128), p.weight("w", [128]), 1e-6)))
_case("rmsnorm_per_head", lambda p: p.export("out", rmsnorm_per_head(p.rows("x", 256), p.weight("w", [64]), 64, 1e-6)))
_case("rmsnorm_per_head_plus_one", lambda p: p.export("out", rmsnorm_per_head_plus_one(p.rows("x", 256), p.weight("w", [64]), 64, 1e-6)))
_case("rmsnorm_no_scale", lambda p: p.export("out", rmsnorm_no_scale(p.rows("x", 256), 64, 1e-6)))
_case("rmsnorm_grouped_plus_one", lambda p: p.export("out", rmsnorm_grouped_plus_one(p.rows("x", 256), p.weight("w", [256]), 64, 1e-6)))
_case("rmsnorm_gated_silu", lambda p: p.export("out", rmsnorm_gated(p.tensor("x", ["tokens", 256], dtype.f32), p.rows("g", 256), p.weight("w", [64], dtype.f32), 64, 1e-6, "silu")))
_case("rmsnorm_gated_sigmoid", lambda p: p.export("out", rmsnorm_gated(p.tensor("x", ["tokens", 256], dtype.f32), p.rows("g", 256), p.weight("w", [64], dtype.f32), 64, 1e-6, "sigmoid")))
_case("rmsnorm_gated_by", lambda p: p.export("out", rmsnorm_gated_by(p.tensor("x", ["tokens", 256], dtype.f32), p.rows("g", 256), p.weight("w", [64], dtype.f32), 4, 1e-6)))
_case("layernorm", lambda p: p.export("out", layernorm(p.rows("x", 128), p.weight("w", [128]), p.weight("b", [128]), 1e-5)))
_case("layernorm_no_scale", lambda p: p.export("out", layernorm_no_scale(p.rows("x", 128), 1e-5)))
_case("standardize", lambda p: p.export("out", standardize(p.rows("x", 128), p.weight("b", [128]), p.weight("s", [128]))))
_case("norm_gate", lambda p: p.export("out", norm_gate(p.rows("x", 128), p.weight("s", [128]), p.rows("r", 128), p.weight("g", [128]), 1e-6, 1.0)))
_case("norm_gate_bare", lambda p: p.export("out", norm_gate(p.rows("x", 128), p.weight("s", [128]), None, None, 1e-6, 1.0)))
_case("res_blend", lambda p: p.export("out", res_blend(p.rows("prefix", 128), [p.rows("b0", 128), p.rows("b1", 128)], p.weight("nw", [128]), 1e-6, p.weight("pw", [128]))))

# GLU & MoE combiners
_case("glu_swiglu_packed", lambda p: p.export("out", glu(p.rows("x", 256), gating.swiglu(), 128)))
_case("glu_swiglu_sep", lambda p: p.export("out", glu(p.rows("g", 128), gating.swiglu(), up = p.rows("u", 128))))
_case("glu_geglu_tanh_packed", lambda p: p.export("out", glu(p.rows("x", 256), gating.geglu_tanh(), 128)))
_case("glu_geglu_tanh_sep", lambda p: p.export("out", glu(p.rows("g", 128), gating.geglu_tanh(), up = p.rows("u", 128))))
_case("glu_swiglu_alpha_limit", lambda p: p.export("out", glu(p.rows("x", 256), gating.swiglu_alpha(1.702), 128, limit = 7.0)))
_case("glu_situ_cap", lambda p: p.export("out", glu(p.rows("x", 256), gating.situ(2.0, up_cap = 10.0), 128)))
_case("moe_bias_sum", lambda p: p.export("out", moe_bias_sum(p.rows("x", 128), p.weight("b", [8, 128]), p.tensor("r", ["tokens", 2], dtype.i32), p.tensor("w", ["tokens", 2], dtype.f32))))
_case("moe_sigmoid_gate_add", lambda p: p.export("out", moe_sigmoid_gate_add(p.rows("r", 128), p.rows("s", 128), p.rows("g", 1))))

# Pointwise / residual / modulation
_case("copy", lambda p: p.export("out", copy(p.rows("x", 128))))
_case("clamp", lambda p: p.export("out", clamp(p.rows("x", 128), -5.0, 5.0)))
_case("clamp_learned", lambda p: p.export("out", clamp_learned(p.rows("x", 128), p.weight("lo", [128]), p.weight("hi", [128]))))
_case("softcap", lambda p: p.export("out", logit_softcap(p.rows("x", 128), 30.0)))
_case("add_bias", lambda p: p.export("out", add_bias(p.weight("b", [128]), p.rows("x", 128))))
_case("residual_add", lambda p: p.export("out", residual_add(p.rows("x", 128), p.rows("y", 128))))
_case("gated_residual_add_row", lambda p: p.export("out", gated_residual_add(p.rows("x", 128), p.rows("g", 128), p.rows("y", 128), None)))
_case("gated_residual_add_lane", lambda p: p.export("out", gated_residual_add(p.rows("x", 128), p.rows("g", 128), p.rows("y", 128), p.indices("lane"))))
_case("snake", lambda p: p.export("out", snake(p.rows("x", 128), p.weight("a", [128], dtype.f32), p.weight("b", [128], dtype.f32))))
_case("message_mix", lambda p: p.export("out", message_mix(p.rows("h", 128), p.rows("m", 128), p.rows("f", 128), p.rows("g", 128))))
_case("gate_sigmoid_mul", lambda p: p.export("out", gate_sigmoid_mul(p.rows("x", 128), p.rows("g", 128))))
_case("gate_sigmoid_mul_heads", lambda p: p.export("out", gate_sigmoid_mul_heads(p.rows("x", 256), p.rows("g", 4), 64, 1.0)))
_case("ple_gate", lambda p: p.export("out", ple_gate(p.rows("k", 256), p.rows("q", 256), p.rows("v", 256), 4)))
_case("modulate_scale", lambda p: p.export("out", modulate(p.rows("x", 128), p.rows("m", 128), p.indices("lane"), "scale")))
_case("modulate_scale_shift", lambda p: p.export("out", modulate(p.rows("x", 128), p.rows("m", 256), p.indices("lane"), "scale_shift")))
_case("modulate_tanh_gate", lambda p: p.export("out", modulate(p.rows("x", 128), p.rows("m", 128), p.indices("lane"), "tanh_gate")))

# Indexer RoPE & MLA
_case("mla_latents", lambda p: p.export("out", mla_latents(p.rows("kv", 576), p.weight("w", [512]), 1e-6, 512)[0]))
_case("mla_latents_rope", lambda p: p.export("out", mla_latents_rope(p.rows("kv", 576), p.indices("pos"), p.weight("w", [512]), 1e-6, 512, 64, 10000.0)[0]))
_case("index_rope", lambda p: p.export("out", index_rope(p.rows("q", 256), p.indices("pos"), 4, 64, 64, 10000.0)))
_case("index_layernorm_rope", lambda p: p.export("out", index_layernorm_rope(p.rows("k", 64), p.indices("pos"), p.weight("w", [64]), 1e-5, p.weight("b", [64]), 64, 10000.0)))

# Hyper-connections
_case("hc_rmsnorm_f32", lambda p: p.export("out", hc_rmsnorm_f32(p.rows("s", 512), 1e-6)))
_case("hc_gates", lambda p: p.export("out", hc_gates(p.tensor("m", ["tokens", 24], dtype.f32), p.rows("s", 512), p.weight("sc", [3]), p.weight("ba", [24]), 4, 1e-6, 2.0, 20)[0]))
_case("hc_gates_independent", lambda p: p.export("out", hc_gates_independent(p.tensor("m", ["tokens", 8], dtype.f32), p.rows("s", 512), p.weight("sc", [2]), p.weight("ba", [8]), 4, 1e-6, 2.0)[0]))
_case("hc_collapse", lambda p: p.export("out", hc_collapse(p.tensor("m", ["tokens", 4], dtype.f32), p.rows("s", 512), p.weight("sc", [1]), p.weight("ba", [4]), 4, 1e-6)))
_case("hc_fold", lambda p: p.export("out", hc_fold(p.rows("x", 128), p.rows("s", 512), p.rows("pm", 4), p.rows("cm", 16))))
_case("hc_mix", lambda p: p.export("out", hc_mix(p.rows("g", 512), p.rows("n", 512), 4)))
_case("hc_inject", lambda p: p.export("out", hc_inject(p.rows("o", 128), p.rows("g", 4), 4, p.rows("h", 512))))

# Short conv (plain + per-row coeff)
_case("short_conv", lambda p: p.export("out", ops.ssm.short_conv(p.rows("x", 128), p.weight("w", [128, 4]), p.state("st"), 4)))
_case("short_conv_coeff", lambda p: p.export("out", ops.ssm.short_conv(p.rows("x", 128), p.weight("w", [128, 4]), p.state("st"), 4, coeff = p.rows("c", 16))))
"#;

    let cases = poem::star::pattern::eval_pattern_source("retired_op_census.poem", snippet, &LIBS)
        .expect("trace all retired-op helpers");

    let mut target_floor_gaps: BTreeMap<Backend, Vec<String>> = BTreeMap::new();
    let mut current_floor_gaps: BTreeMap<Backend, BTreeMap<LeafOp, BTreeSet<String>>> =
        BTreeMap::new();
    let mut uncovered_all: BTreeMap<Backend, BTreeMap<LeafOp, BTreeSet<String>>> = BTreeMap::new();
    let mut short_conv_gaps: BTreeMap<Backend, Vec<String>> = BTreeMap::new();

    for backend in Backend::ALL {
        let cat = catalog_for(backend);
        for spec in &cases {
            let helper = spec.symbol.as_str();
            let raw = spec.alts[0].trace.clone();
            assert!(!raw.nodes.is_empty(), "helper `{helper}` emitted 0 nodes");
            let covered = run_backend_covers(backend, &cat, raw, true);
            let owner = poem_ir::cover::cover_of_node(&covered.covers, covered.nodes.len());

            for (idx, node) in covered.nodes.iter().enumerate() {
                if owner[idx].is_some() {
                    continue;
                }
                match &node.op {
                    Operation::Elemwise(ew) => {
                        let leaf = classify_elemwise(&covered, ew);
                        uncovered_all
                            .entry(backend)
                            .or_default()
                            .entry(leaf.clone())
                            .or_default()
                            .insert(helper.to_owned());
                        if !supports_current_floor(backend, &leaf) {
                            current_floor_gaps
                                .entry(backend)
                                .or_default()
                                .entry(leaf.clone())
                                .or_default()
                                .insert(helper.to_owned());
                        }
                        if !supports_target_full_floor(backend, &leaf)
                            && backend != Backend::Cerebras
                        {
                            target_floor_gaps
                                .entry(backend)
                                .or_default()
                                .push(format!("{helper}: {leaf}"));
                        }
                    }
                    Operation::Ssm(Ssm::CausalConv1d {
                        epilogue: ConvOut::Residual,
                        coeff,
                        ..
                    }) if !supports_short_conv(backend, coeff.is_some()) => {
                        short_conv_gaps
                            .entry(backend)
                            .or_default()
                            .push(format!("{helper} (coeff={})", coeff.is_some()));
                    }
                    _ => {}
                }
            }
        }
    }

    eprintln!("\n=== RETIRED-OP HELPER CENSUS ({} helpers) ===", cases.len());
    for backend in Backend::ALL {
        let total_uncov = uncovered_all.get(&backend).map_or(0, BTreeMap::len);
        let curr_gaps = current_floor_gaps.get(&backend).map_or(0, BTreeMap::len);
        let tgt_gaps = target_floor_gaps.get(&backend).map_or(0, Vec::len);
        let sc_gaps = short_conv_gaps.get(&backend).map_or(0, Vec::len);
        eprintln!(
            "\n[{:>8}] uncovered_leaf_kinds={total_uncov}, current_floor_gaps={curr_gaps}, target_floor_gaps={tgt_gaps}, short_conv_gaps={sc_gaps}",
            backend.name()
        );
        if let Some(ops) = uncovered_all.get(&backend) {
            for (op, helpers) in ops {
                let status = if supports_current_floor(backend, op) {
                    "OK(current)"
                } else if supports_target_full_floor(backend, op) {
                    "PENDING(B2)"
                } else {
                    "GAP(target!)"
                };
                let sample: Vec<&str> = helpers.iter().map(String::as_str).collect();
                eprintln!("  [{status:15}] {op}  <- {sample:?}");
            }
        }
        if let Some(sc) = short_conv_gaps.get(&backend) {
            eprintln!("  [SHORT_CONV_GAP ] {sc:?}");
        }
    }

    // Hard assertions: CUDA, ROCm, Metal (post-B1a), CPU, and XLA must have
    // ZERO gaps against their implemented leaf floor; Vulkan/WGPU must have
    // ZERO gaps against the full B2 target floor.
    for backend in [
        Backend::Cuda,
        Backend::Rocm,
        Backend::Metal,
        Backend::Cpu,
        Backend::Xla,
    ] {
        let gaps = current_floor_gaps.get(&backend);
        assert!(
            gaps.is_none() || gaps.is_some_and(BTreeMap::is_empty),
            "[{}] retired-op helpers have uncovered leaf elemwise ops outside current floor: {:#?}",
            backend.name(),
            gaps
        );
    }
    // Vulkan/WGPU pre-B2 gaps must all fall inside the tracked B2-pending set.
    for backend in [Backend::Vulkan, Backend::Wgpu] {
        if let Some(gaps) = current_floor_gaps.get(&backend) {
            let unexpected: Vec<&LeafOp> = gaps
                .keys()
                .filter(|op| !is_b2_pending_gpu_leaf(op))
                .collect();
            assert!(
                unexpected.is_empty(),
                "[{}] retired-op helpers have unexpected gaps outside tracked B2-pending set: {unexpected:#?}",
                backend.name()
            );
        }
    }
    for backend in Backend::SIX {
        let gaps = target_floor_gaps.get(&backend);
        assert!(
            gaps.is_none() || gaps.is_some_and(Vec::is_empty),
            "[{}] retired-op helpers have uncovered leaf elemwise ops outside target floor: {:#?}",
            backend.name(),
            gaps
        );
    }
}

#[test]
fn catalog_deployment_leaf_elemwise_census_across_all_6_backends() {
    let deployment_ids: [&str; 10] = [
        "qwen3-0.6b-bf16-kv-bf16",
        "qwen35-d0.8b-bf16-kv-bf16",
        "gemma4-e2b-bf16-kv-bf16",
        "gptoss-20b-u4g64-mxfp4-kv-bf16",
        "dsv41-flash-mini-bf16-mxfp4-kv-bf16",
        "dsv41-flash-mini-u4g64-mxfp4-kv-bf16",
        "inkling2-mini-l12-e16-bf16-kv-bf16",
        "ltx25-mini-bf16-kv-bf16",
        "muse-spark-open-mini-l4-bf16-kv-bf16",
        "qwen3-tts-0.6b-bf16-kv-bf16",
    ];

    // Also include Bonsai (online-Hadamard rotated trunk) traced once per platform.
    let mut traces_by_platform: BTreeMap<&'static str, Vec<(String, Trace)>> = BTreeMap::new();
    for backend in Backend::ALL {
        let plat = backend.platform();
        let plat_key = plat.backend();
        if traces_by_platform.contains_key(plat_key) {
            continue;
        }
        let mut list = Vec::new();
        for dep_id in deployment_ids {
            let dep = catalog::deployment(dep_id)
                .unwrap_or_else(|| panic!("deployment `{dep_id}` not found in catalog"));
            if let Ok(tr) = dep.try_trace(plat) {
                list.push((dep_id.to_owned(), tr));
            }
        }
        // Bonsai online-Hadamard model (`hadamard_plain` + `hadamard_signed`),
        // cut to 1 layer so every rotation site is present while keeping the
        // test fast (<15s across all 8 backends).
        if let Some(bonsai_dep) = catalog::repository().parse("qwen36-27b-bonsai-ptq1_0-kv-bf16-l1")
            && let Ok(bonsai) = bonsai_dep.try_trace(plat)
        {
            list.push(("qwen36-27b-bonsai-l1".to_owned(), bonsai));
        }
        traces_by_platform.insert(plat_key, list);
    }

    let mut uncovered_by_backend: BTreeMap<Backend, BTreeMap<LeafOp, BTreeMap<String, usize>>> =
        BTreeMap::new();
    let mut current_gaps_by_backend: BTreeMap<Backend, BTreeMap<LeafOp, BTreeSet<String>>> =
        BTreeMap::new();
    let mut target_gaps_by_backend: BTreeMap<Backend, BTreeMap<LeafOp, BTreeSet<String>>> =
        BTreeMap::new();

    for backend in Backend::ALL {
        let cat = catalog_for(backend);
        let traces = &traces_by_platform[backend.platform().backend()];
        for (dep_id, raw) in traces {
            // Skip `annotate_chains` on `qwen36-27b-bonsai-l1` for CUDA so the
            // 10-stage `Peer` butterfly stays fast while strictly verifying
            // every Hadamard leaf op against CUDA's leaf floor.
            let allow_chains = dep_id != "qwen36-27b-bonsai-l1";
            let covered = run_backend_covers(backend, &cat, raw.clone(), allow_chains);
            let hist = collect_uncovered_leaf_ops(&covered);
            for (leaf, count) in hist {
                *uncovered_by_backend
                    .entry(backend)
                    .or_default()
                    .entry(leaf.clone())
                    .or_default()
                    .entry(dep_id.clone())
                    .or_insert(0) += count;
                if !supports_current_floor(backend, &leaf) {
                    current_gaps_by_backend
                        .entry(backend)
                        .or_default()
                        .entry(leaf.clone())
                        .or_default()
                        .insert(dep_id.clone());
                }
                if !supports_target_full_floor(backend, &leaf) && backend != Backend::Cerebras {
                    target_gaps_by_backend
                        .entry(backend)
                        .or_default()
                        .entry(leaf)
                        .or_default()
                        .insert(dep_id.clone());
                }
            }
        }
    }

    eprintln!(
        "\n=== CATALOG DEPLOYMENT LEAF-ELEMWISE CENSUS ({} deployments) ===",
        deployment_ids.len() + 1
    );
    for backend in Backend::ALL {
        let ops = uncovered_by_backend.get(&backend);
        let curr_gaps = current_gaps_by_backend.get(&backend).map_or(0, BTreeMap::len);
        let tgt_gaps = target_gaps_by_backend.get(&backend).map_or(0, BTreeMap::len);
        eprintln!(
            "\n[{:>8}] uncovered_leaf_kinds={}, current_floor_gaps={curr_gaps}, target_floor_gaps={tgt_gaps}",
            backend.name(),
            ops.map_or(0, BTreeMap::len)
        );
        if let Some(ops) = ops {
            for (leaf, deps) in ops {
                let total: usize = deps.values().sum();
                let status = if supports_current_floor(backend, leaf) {
                    "OK(current)"
                } else if supports_target_full_floor(backend, leaf) {
                    "PENDING(B2)"
                } else {
                    "GAP(target!)"
                };
                let dep_names: Vec<&str> = deps.keys().map(String::as_str).collect();
                eprintln!("  [{status:15}] {leaf} x{total}  in {dep_names:?}");
            }
        }
    }

    // Hard assertions: CUDA, ROCm, Metal (post-B1a), CPU, and XLA must have
    // ZERO uncovered leaf elemwise ops outside their implemented leaf floor.
    for backend in [
        Backend::Cuda,
        Backend::Rocm,
        Backend::Metal,
        Backend::Cpu,
        Backend::Xla,
    ] {
        let gaps = current_gaps_by_backend.get(&backend);
        assert!(
            gaps.is_none() || gaps.is_some_and(BTreeMap::is_empty),
            "[{}] catalog deployments emitted uncovered leaf elemwise ops outside current floor: {:#?}",
            backend.name(),
            gaps
        );
    }
    // Vulkan/WGPU pre-B2 gaps must all fall inside the tracked B2-pending set.
    for backend in [Backend::Vulkan, Backend::Wgpu] {
        if let Some(gaps) = current_gaps_by_backend.get(&backend) {
            let unexpected: Vec<&LeafOp> = gaps
                .keys()
                .filter(|op| !is_b2_pending_gpu_leaf(op))
                .collect();
            assert!(
                unexpected.is_empty(),
                "[{}] catalog deployments have unexpected gaps outside tracked B2-pending set: {unexpected:#?}",
                backend.name()
            );
        }
    }
    // Every one of the 6 GPU/accelerator backends must have ZERO ops outside the
    // full target leaf floor.
    for backend in Backend::SIX {
        let gaps = target_gaps_by_backend.get(&backend);
        assert!(
            gaps.is_none() || gaps.is_some_and(BTreeMap::is_empty),
            "[{}] catalog deployments emitted uncovered leaf elemwise ops outside target floor: {:#?}",
            backend.name(),
            gaps
        );
    }
}
