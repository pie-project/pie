use crate::codegen::error::{EmitError, RegionForm};
use alloc::collections::{BTreeMap, BTreeSet};
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use core::fmt::Write as _;
use eta_ir::op::tags;
use eta_ir::wire::predicate_tags;

use crate::plan::{CompiledStage, Dimension, Region, SymbolicType};

use super::fused::{
    METAL_M3_REGION_THREADS, emit_addressed_gather, emit_intrinsic_table, emit_logits_argmax,
    emit_logits_gather,
};
use super::intrinsics::{M3_INTRINSIC_TABLE_BUFFER, addressed_slot};
use super::preamble::{RUNTIME_TEMPLATE, grouped_preamble};
use super::rows::Rows;
use super::streamed_bindings::{argument, finish, split_streamed_bindings, value_ref};
use super::validate::{library_region_valid, outputs_bindable, used_channel_slots};
use crate::codegen::alias::AliasTable;
use crate::codegen::fault::M3_THREADS_EXCEEDED;
use crate::codegen::lane_scratch::LANE_SCRATCH;
use crate::codegen::op_view::{OpView, result_bases};
use crate::codegen::slots::Slots;
use crate::codegen::temporary::{TemporaryNeed, ValueTemporary};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum StepKind {
    Wide = 0,
    Single = 1,
    Reduce = 2,
    Argmax = 3,
    Partial = 4,
}

#[must_use]
pub const fn streamed_step(value: u32, kind: StepKind) -> u32 {
    (value << 8) | kind as u32
}

#[must_use]
pub const fn step_value(step: u32) -> u32 {
    step >> 8
}

/// The low byte of a step table word that opens a step's node list: after
/// the dispatch words, each step's nodes follow a word `(step << 8) |
/// STEP_NODES`, one word `(node << 8) | STEP_NODE` a node.
pub const STEP_NODES: u32 = 0xF1;
/// The low byte of a step table word naming one node of the step before it.
pub const STEP_NODE: u32 = 0xF0;
/// The low byte of a step table word `(node << 8) | STEP_VIEW`, after every
/// step's nodes: a node no step computes, a view of its source's bytes that
/// every reader resolves through, so its result takes no bytes of its own.
pub const STEP_VIEW: u32 = 0xF2;
/// The low byte of a step table word `(node << 8) | STEP_FOLD`, among a
/// step's node words: a node the step stands for, computed in another form
/// inside it (a log-softmax's centred row in the sum's load) and its result
/// never written. It is not one of the step's nodes: its results take no
/// bytes, and what it reads is held to the step ([`StepNodes::folded`]).
pub const STEP_FOLD: u32 = 0xF3;
/// The low byte of a step table word `(node << 8) | STEP_ROWS`, after every
/// step's nodes: a node whose result is read where it lies
/// ([`super::rows`]), which only the streamed form computes. A stage whose
/// table names one runs every region streamed, or not at all.
pub const STEP_ROWS: u32 = 0xF4;

/// What a streamed kernel publishes beside its dispatch words: the nodes
/// each step computes, in step order, and the nodes it computes in none
/// because they are views of their sources ([`STEP_VIEW`]).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StepNodes {
    pub steps: Vec<Vec<u32>>,
    pub views: Vec<u32>,
    /// The nodes published as folded ([`STEP_FOLD`]), each with the step
    /// that stands for it: in no step's list, its results take no bytes,
    /// and what it reads is held through that step.
    pub folded: Vec<(u32, u32)>,
    /// The nodes published as read where they lie ([`STEP_ROWS`]).
    pub rows: Vec<u32>,
}

/// A streamed region's step table split into its dispatch words and, where
/// the emitter published them, the nodes each step computes and the views
/// none does (`None` for a table with no node lists, or one that names a
/// step out of order).
#[must_use]
pub fn step_node_table(table: &[u32]) -> (&[u32], Option<StepNodes>) {
    let (table, _) = split_streamed_bindings(table);
    let split = table
        .iter()
        .position(|&word| {
            matches!(
                word & 0xFF,
                STEP_NODES | STEP_NODE | STEP_VIEW | STEP_FOLD | STEP_ROWS
            )
        })
        .unwrap_or(table.len());
    let (steps, trailer) = table.split_at(split);
    if trailer.is_empty() {
        return (steps, None);
    }
    let mut published = StepNodes {
        steps: Vec::with_capacity(steps.len()),
        views: Vec::new(),
        folded: Vec::new(),
        rows: Vec::new(),
    };
    for &word in trailer {
        let nodes = &mut published.steps;
        match word & 0xFF {
            STEP_NODES if published.views.is_empty() && (word >> 8) as usize == nodes.len() => {
                nodes.push(Vec::new());
            }
            STEP_NODE if published.views.is_empty() && !nodes.is_empty() => {
                nodes.last_mut().expect("opened").push(word >> 8);
            }
            STEP_FOLD if published.views.is_empty() && !nodes.is_empty() => {
                let step = u32::try_from(nodes.len() - 1).unwrap_or(u32::MAX);
                published.folded.push((step, word >> 8));
            }
            STEP_VIEW => published.views.push(word >> 8),
            STEP_ROWS => published.rows.push(word >> 8),
            _ => return (steps, None),
        }
    }
    if published.steps.len() != steps.len() {
        return (steps, None);
    }
    (steps, Some(published))
}

#[must_use]
pub const fn step_kind(step: u32) -> Option<StepKind> {
    match step & 0xFF {
        0 => Some(StepKind::Wide),
        1 => Some(StepKind::Single),
        2 => Some(StepKind::Reduce),
        3 => Some(StepKind::Argmax),
        4 => Some(StepKind::Partial),
        _ => None,
    }
}

#[must_use]
pub fn reduce_levels(last: u32) -> u32 {
    let mut count = last;
    let mut levels = 0u32;
    while count > 1 {
        count = count.div_ceil(32);
        levels += 1;
    }
    levels.max(1)
}

#[must_use]
pub fn reduce_dispatch_levels(last: u32) -> Vec<u32> {
    (0..reduce_levels(last)).step_by(2).collect()
}

/// A reduction the runtime folds through word planes of the temporaries
/// (`m1_reduce_*_part`, `m4_reduce_partial`).
#[must_use]
pub const fn is_plane_reduce(tag: u8) -> bool {
    matches!(tag, tags::REDUCE_SUM | tags::REDUCE_MAX | tags::REDUCE_MIN)
}

#[must_use]
pub fn op_step_kind(tag: u8, pred_tag: u8, argmax_over_f32: bool) -> StepKind {
    match tag {
        tag if is_plane_reduce(tag) => StepKind::Reduce,
        tags::REDUCE_ARGMAX => {
            if argmax_over_f32 {
                StepKind::Argmax
            } else {
                StepKind::Single
            }
        }
        // A draw over the whole grid, as an f32 argmax: its lanes are made
        // from its operands in the first level.
        tags::GUMBEL_ARGMAX => StepKind::Argmax,
        tags::CUMSUM
        | tags::CUMPROD
        | tags::SORT_DESC
        | tags::TOP_K
        | tags::MATMUL
        | tags::SCATTER_ADD
        | tags::SCATTER_SET => StepKind::Single,
        tags::PIVOT_THRESHOLD => {
            if pred_tag == predicate_tags::PROB_GE {
                StepKind::Wide
            } else {
                StepKind::Single
            }
        }
        _ => StepKind::Wide,
    }
}

pub(super) fn wire_dtype(value_types: &[SymbolicType], value: u32) -> Option<u8> {
    value_types
        .get(value as usize)
        .and_then(|ty| eta_ir::types::to_wire(ty.dtype))
}

fn length_key(value_types: &[SymbolicType], value: u32) -> Vec<Dimension> {
    value_types
        .get(value as usize)
        .map(|ty| {
            ty.dims
                .iter()
                .filter(|dim| **dim != Dimension::Static(1))
                .cloned()
                .collect()
        })
        .unwrap_or_default()
}

/// The wire tag of a bf16 value: computed as a float, stored two bytes an
/// element, rounded to nearest even where it is defined (a register holding
/// one holds the rounded f32).
const BF16: u8 = eta_ir::types::WIRE_BF16;

/// The dtype a value's arithmetic runs in: a bf16 value's is f32.
fn computed(dtype: u8) -> u8 {
    if dtype == BF16 { 0 } else { dtype }
}

pub(super) fn msl_type(dtype: u8) -> &'static str {
    match dtype {
        0 | BF16 => "float",
        1 => "int",
        2 => "uint",
        _ => "bool",
    }
}

fn typed_load(want: u8, ptr: &str, index: &str, own: u8) -> String {
    let load = match want {
        0 | BF16 => "m1_load_f",
        1 => "m1_load_i",
        2 => "m1_load_u",
        _ => "m1_load_b",
    };
    format!("{load}({ptr}, {index}, {own}u)")
}

fn typed_from_bits(want: u8, bits: &str, own: u8) -> String {
    let as_own = match own {
        0 | BF16 => format!("as_type<float>({bits})"),
        1 => format!("int({bits})"),
        2 => format!("({bits})"),
        _ => format!("(({bits}) != 0u)"),
    };
    if want == own || (want == BF16 && own == 0) || (want == 0 && own == BF16) {
        return as_own;
    }
    match (want, own) {
        (0, 3) => format!("({as_own} ? 1.0f : 0.0f)"),
        (1, 3) => format!("({as_own} ? 1 : 0)"),
        (2, 3) => format!("({as_own} ? 1u : 0u)"),
        (3, _) => format!("({as_own} != 0)"),
        (0 | BF16, _) => format!("float({as_own})"),
        (1, _) => format!("int({as_own})"),
        _ => format!("uint({as_own})"),
    }
}

pub(super) fn bits_of(ty: u8, value: &str) -> String {
    match ty {
        0 => format!("as_type<uint>({value})"),
        BF16 => format!("as_type<uint>(m1_round_bf16({value}))"),
        1 => format!("uint({value})"),
        2 => value.to_string(),
        _ => format!("({value} ? 1u : 0u)"),
    }
}

pub(super) struct DirectCode {
    pub(super) pre: String,
    pub(super) decl: String,
    pub(super) compute: String,
    pub(super) store: String,
}

#[allow(clippy::too_many_lines)]
pub(super) fn direct_wide(
    op: &OpView,
    node: usize,
    base: u32,
    slots: &Slots,
    value_types: &[SymbolicType],
    alias: &AliasTable,
    regs: &BTreeMap<u32, String>,
) -> Option<DirectCode> {
    let arg = |k: usize| op.args.get(k).map(|&a| alias.resolve(a));
    let dt = |value: Option<u32>| value.and_then(|v| wire_dtype(value_types, v));
    let d0 = dt(arg(0));
    let d1 = dt(arg(1));
    let d2 = dt(arg(2));
    let dout = wire_dtype(value_types, base)?;
    let pa = |k: usize| format!("pa{k}_@n{node}");
    let po0 = format!("po0_@n{node}");
    let mut pre = String::new();
    for (k, slot) in [&slots.a0, &slots.a1, &slots.a2].into_iter().enumerate() {
        if k == 0 || k < op.args.len() {
            let _ = writeln!(pre, "    const device uchar* {} = {slot};", pa(k));
        }
    }
    let _ = writeln!(pre, "    device uchar* {po0} = {};", slots.o0);
    let n = format!("m4_n_@n{node}");
    let _ = writeln!(pre, "    const uint {n} = descriptors[@v{base}].len;");
    let stride = |k: usize, pre: &mut String| -> String {
        let name = format!("s{k}_@n{node}");
        if let Some(value) = arg(k)
            && !regs.contains_key(&value)
        {
            let _ = writeln!(
                pre,
                "    const uint {name} = descriptors[@v{value}].len == 1u ? 0u : 1u;"
            );
        }
        name
    };
    let load = |k: usize, want: u8, own: u8, stride_name: &str| -> String {
        match arg(k).and_then(|value| regs.get(&value)) {
            Some(bits) => typed_from_bits(want, bits, own),
            None => typed_load(want, &pa(k), &format!("i * {stride_name}"), own),
        }
    };
    let v = format!("v_@n{node}");
    let decl = format!("      {} {v} = {}(0);\n", msl_type(dout), msl_type(dout));
    let store_fn = match dout {
        0 => "m1_store_f",
        BF16 => "m1_store_h",
        1 => "m1_store_i",
        2 => "m1_store_u",
        _ => "m1_store_b",
    };
    let store = format!("{store_fn}({po0}, i, {v});");
    let mut compute = String::new();
    match op.tag {
        tags::EXP | tags::LOG | tags::RECIP | tags::SIN | tags::COS | tags::SQRT | tags::RSQRT => {
            let d0 = d0?;
            let s0 = stride(0, &mut pre);
            let x = load(0, 0, d0, &s0);
            let expr = match op.tag {
                tags::EXP => format!("precise::exp({x})"),
                tags::LOG => format!("precise::log({x})"),
                tags::SIN => format!("precise::sin({x})"),
                tags::COS => format!("precise::cos({x})"),
                tags::SQRT => format!("sqrt({x})"),
                tags::RSQRT => format!("1.0f / sqrt({x})"),
                _ => format!("1.0f / {x}"),
            };
            let _ = writeln!(compute, "{v} = {expr};");
        }
        tags::NEG | tags::ABS | tags::SIGN => {
            let own = d0?;
            if own == 3 {
                return None;
            }
            let d0 = computed(own);
            let s0 = stride(0, &mut pre);
            let x = load(0, d0, own, &s0);
            let expr = match (d0, op.tag) {
                (0, tags::NEG) => "-x",
                (0, tags::ABS) => "abs(x)",
                (0, _) => "(x > 0 ? 1.0f : (x < 0 ? -1.0f : 0.0f))",
                (1, tags::NEG) => "int(0u - uint(x))",
                (1, tags::ABS) => "(x == INT_MIN ? x : abs(x))",
                (1, _) => "(x > 0 ? 1 : (x < 0 ? -1 : 0))",
                (_, tags::NEG) => "(0u - x)",
                (_, tags::SIGN) => "(x != 0 ? 1u : 0u)",
                (_, _) => "x",
            };
            let _ = writeln!(
                compute,
                "{{ const {} x = {x}; {v} = {expr}; }}",
                msl_type(d0)
            );
        }
        tags::CAST => {
            let d0 = d0?;
            let s0 = stride(0, &mut pre);
            let _ = writeln!(compute, "{v} = {};", load(0, dout, d0, &s0));
        }
        tags::ADD
        | tags::SUB
        | tags::MUL
        | tags::DIV
        | tags::MAX_ELEM
        | tags::MIN_ELEM
        | tags::REM => {
            let (own, d1) = (d0?, d1?);
            if own == 3 {
                return None;
            }
            // Float operands mix f32 and bf16 and compute in f32.
            let d0 = computed(own);
            let s0 = stride(0, &mut pre);
            let s1 = stride(1, &mut pre);
            let x = load(0, d0, own, &s0);
            let y = load(1, d0, d1, &s1);
            let expr = match (d0, op.tag) {
                (0, tags::ADD) => "x + y",
                (0, tags::SUB) => "x - y",
                (0, tags::MUL) => "x * y",
                (0, tags::DIV) => "x / y",
                (0, tags::MAX_ELEM) => "m1_element_max(x, y)",
                (0, tags::MIN_ELEM) => "m1_element_min(x, y)",
                (0, _) => "fmod(x, y)",
                (1, tags::ADD) => "int(uint(x) + uint(y))",
                (1, tags::SUB) => "int(uint(x) - uint(y))",
                (1, tags::MUL) => "int(uint(x) * uint(y))",
                (1, tags::DIV) => "(y == 0 ? 0 : x / y)",
                (1, tags::MAX_ELEM) => "max(x, y)",
                (1, tags::MIN_ELEM) => "min(x, y)",
                (1, _) => "(y == 0 ? 0 : x % y)",
                (_, tags::ADD) => "x + y",
                (_, tags::SUB) => "x - y",
                (_, tags::MUL) => "x * y",
                (_, tags::DIV) => "(y == 0 ? 0 : x / y)",
                (_, tags::MAX_ELEM) => "max(x, y)",
                (_, tags::MIN_ELEM) => "min(x, y)",
                (_, _) => "(y == 0 ? 0 : x % y)",
            };
            let t = msl_type(d0);
            let _ = writeln!(
                compute,
                "{{ const {t} x = {x}; const {t} y = {y}; {v} = {expr}; }}"
            );
        }
        tags::GT | tags::GE | tags::EQ | tags::NE | tags::LT | tags::LE => {
            let (d0, d1) = (d0?, d1?);
            let s0 = stride(0, &mut pre);
            let s1 = stride(1, &mut pre);
            let ty = if d0 == 3 { 2 } else { computed(d0) };
            let x = load(0, ty, d0, &s0);
            let y = load(1, ty, d1, &s1);
            let cmp = match op.tag {
                tags::GT => "x > y",
                tags::GE => "x >= y",
                tags::EQ => "x == y",
                tags::NE => "x != y",
                tags::LT => "x < y",
                _ => "x <= y",
            };
            let t = msl_type(ty);
            let _ = writeln!(
                compute,
                "{{ const {t} x = {x}; const {t} y = {y}; {v} = {cmp}; }}"
            );
        }
        tags::AND | tags::OR => {
            let (d0, d1) = (d0?, d1?);
            let s0 = stride(0, &mut pre);
            let s1 = stride(1, &mut pre);
            let x = load(0, 3, d0, &s0);
            let y = load(1, 3, d1, &s1);
            let _ = writeln!(
                compute,
                "{{ const bool x = {x}; const bool y = {y}; {v} = {}; }}",
                if op.tag == tags::AND {
                    "x && y"
                } else {
                    "x || y"
                }
            );
        }
        tags::NOT => {
            let d0 = d0?;
            let s0 = stride(0, &mut pre);
            let _ = writeln!(compute, "{v} = !{};", load(0, 3, d0, &s0));
        }
        tags::SELECT => {
            let (d0, d1, d2) = (d0?, d1?, d2?);
            let s0 = stride(0, &mut pre);
            let s1 = stride(1, &mut pre);
            let s2 = stride(2, &mut pre);
            let c = load(0, 3, d0, &s0);
            let x = load(1, dout, d1, &s1);
            let y = load(2, dout, d2, &s2);
            let _ = writeln!(compute, "{v} = ({c}) ? ({x}) : ({y});");
        }
        tags::CONST => {
            // The value is read from the op's params, never written into
            // the text: a request's knob (a temperature, a top-p) is a
            // constant of its trace, and a region whose text held it would
            // be one module per value (CUDA's regions read `p.lit_bits` too).
            let bits = format!("lane_params[@p{node}].lit_bits");
            let literal = match op.lit_dtype {
                0 => format!("as_type<float>({bits})"),
                1 => format!("int({bits})"),
                2 => bits,
                _ => format!("({bits} != 0u)"),
            };
            let _ = writeln!(
                compute,
                "{v} = {};",
                typed_from_bits(dout, &bits_of(op.lit_dtype, &literal), op.lit_dtype)
            );
        }
        tags::IOTA => {
            let _ = writeln!(compute, "{v} = {};", typed_from_bits(dout, "i", 2));
        }
        tags::BROADCAST => {
            let d0 = d0?;
            let src = arg(0)?;
            // The shape it broadcasts from is its operand's as written: an
            // elided view reshape (`[1, n]` of an `[n]`) reads the bytes of the
            // value it views, but broadcasts by its own dims; the viewed
            // value's would align its axis with the output's first.
            let shaped = *op.args.first()?;
            if let Some(bits) = regs.get(&src) {
                let _ = writeln!(compute, "{v} = {};", typed_from_bits(dout, bits, d0));
            } else {
                let mode = format!("bc_@n{node}");
                let _ = writeln!(
                    pre,
                    "    const uint {mode} = descriptors[@v{shaped}].len == 1u ? 0u : 2u;"
                );
                let _ = writeln!(
                    pre,
                    "    const M1ValueDesc bd0_@n{node} = descriptors[@v{shaped}];"
                );
                let _ = writeln!(
                    pre,
                    "    const M1ValueDesc bo0_@n{node} = descriptors[@v{base}];"
                );
                let _ = writeln!(
                    pre,
                    "    const M4Spread sp_@n{node} = m4_spread_of(bd0_@n{node}, bo0_@n{node});"
                );
                let _ = writeln!(compute, "uint x = {mode} == 0u ? 0u : i;");
                let _ = writeln!(
                    compute,
                    "if ({mode} == 2u) x = m4_spread_index(sp_@n{node}, bd0_@n{node}, bo0_@n{node}, i);"
                );
                let _ = writeln!(compute, "{v} = {};", typed_load(dout, &pa(0), "x", d0));
            }
        }
        tags::GATHER => {
            let (d0, d1) = (d0?, d1?);
            let src = arg(0)?;
            if value_types
                .get(src as usize)
                .is_none_or(|ty| ty.dims.len() > 1)
            {
                return None;
            }
            let s1 = stride(1, &mut pre);
            let len = format!("descriptors[@v{src}].len");
            let _ = writeln!(pre, "    const uint n0_@n{node} = {len};");
            let index = load(1, 1, d1, &s1);
            let _ = writeln!(
                compute,
                "{{ const int idx = {index}; {v} = (idx >= 0 && uint(idx) < n0_@n{node}) ? {} : {}(0); }}",
                typed_load(dout, &pa(0), "uint(idx)", d0),
                msl_type(dout)
            );
        }
        tags::RESHAPE | tags::CHAN_TAKE | tags::CHAN_READ => {
            if dout == 3 && op.tag != tags::RESHAPE {
                return None;
            }
            let own = if op.tag == tags::RESHAPE { d0? } else { dout };
            match arg(0).and_then(|value| regs.get(&value)) {
                Some(bits) => {
                    let _ = writeln!(compute, "{v} = {};", typed_from_bits(dout, bits, own));
                }
                None => {
                    let _ = writeln!(compute, "{v} = {};", typed_load(dout, &pa(0), "i", own));
                }
            }
        }
        _ => return None,
    }
    Some(DirectCode {
        pre,
        decl,
        compute,
        store,
    })
}

pub const STEP_STRUCT: &str = "struct M4Step {\n  uint index;\n  uint level;\n  uint groups;\n  uint reserved;\n};\n\
// A pipeline built for one step states its index (M4_STEP_CONSTANT): its\n\
// switch keeps that case alone, and so do its registers and threadgroup\n\
// memory; a pipeline built for all reads the dispatch's step word.\n\
constant uint m4_fixed_step [[function_constant(20)]];\n\
inline uint m4_step_index(uint dispatched) {\n\
  return is_function_constant_defined(m4_fixed_step) ? m4_fixed_step : dispatched;\n\
}\n";

/// The function constant index a streamed kernel reads its step from where
/// its pipeline is built for one step (`m4_fixed_step`).
pub const M4_STEP_CONSTANT: usize = 20;

const BROADCAST_INDEX: &str = r"
inline uint m4_broadcast_index(const M1ValueDesc bd0, const M1ValueDesc bo0, uint i) {
  uint rem = i, source_index = 0;
  uint source_stride[4] = {1, 1, 1, 1};
  for (int dim = int(bo0.rank) - 2; dim >= 0; --dim)
    source_stride[dim] = source_stride[dim + 1] * (uint(dim + 1) < bd0.rank ? bd0.dims[dim + 1] : 1u);
  for (uint dim = 0; dim < bo0.rank; ++dim) {
    uint stride = 1;
    for (uint next = dim + 1; next < bo0.rank; ++next) stride *= bo0.dims[next];
    const uint coordinate = rem / max(stride, 1u);
    rem %= max(stride, 1u);
    const uint source_dim = dim < bd0.rank ? bd0.dims[dim] : 1u;
    if (source_dim != 1) source_index += coordinate * source_stride[dim];
  }
  return source_index;
}

// Unsigned division by a divisor fixed for a whole pass, exact for every
// 32-bit numerator: a multiply-high and two shifts, its magic number and
// shift made once (the round-up method; a divisor of 1 is the numerator).
struct M4Divisor {
  uint magic;
  uint shift;
  uint one;
};

inline M4Divisor m4_divisor(uint d) {
  M4Divisor out;
  out.one = d <= 1u ? 1u : 0u;
  if (d <= 1u) {
    out.magic = 0u;
    out.shift = 0u;
    return out;
  }
  const uint l = 32u - clz(d - 1u);
  out.magic = uint((ulong(1u) << 32) * ((ulong(1u) << l) - ulong(d)) / ulong(d)) + 1u;
  out.shift = l - 1u;
  return out;
}

inline uint m4_divide(const M4Divisor d, uint n) {
  if (d.one != 0u) return n;
  const uint t = mulhi(d.magic, n);
  return (t + ((n - t) >> 1)) >> d.shift;
}

// How a broadcast maps an output element to its source's, decided once a
// pass: where the source's dims are the output's leading ones (a row's
// value along the row, or the same shape), the source element is the
// output's index over the trailing dims' product, as
// m4_broadcast_index reckons it; any other shape walks its dims.
struct M4Spread {
  M4Divisor inner;
  uint general;
};

inline M4Spread m4_spread_of(const M1ValueDesc bd0, const M1ValueDesc bo0) {
  M4Spread out;
  out.general = bd0.rank > bo0.rank ? 1u : 0u;
  for (uint dim = 0; dim < bd0.rank && dim < 4u; ++dim)
    if (bd0.dims[dim] != bo0.dims[dim]) out.general = 1u;
  uint inner = 1u;
  for (uint dim = bd0.rank; dim < bo0.rank && dim < 4u; ++dim) inner *= bo0.dims[dim];
  out.inner = m4_divisor(max(inner, 1u));
  return out;
}

inline uint m4_spread_index(const M4Spread s, const M1ValueDesc bd0, const M1ValueDesc bo0, uint i) {
  return s.general != 0u ? m4_broadcast_index(bd0, bo0, i) : m4_divide(s.inner, i);
}
";

const MAX_SPLIT_REDUCTIONS: usize = 64;

/// The most groups the host dispatches for a streamed step, so the most
/// candidates an argmax keeps a row.
pub const STREAMED_MAX_GROUPS: u32 = 64;
pub const ARGMAX_CANDIDATE_BYTES: u64 = 16;

/// A select's state and histograms in the region's temporaries: the
/// runtime's `M4_SEL_BYTES` (16 rows of 3200 bytes).
const SELECT_BYTES: usize = 16 * 3200;

/// A pivot threshold the streamed form runs as a select: one that keeps
/// so many ranks or so much mass ([`emit_streamed_region`]'s `Plan::Select`).
#[must_use]
pub const fn is_streamed_select(tag: u8, pred_tag: u8) -> bool {
    tag == tags::PIVOT_THRESHOLD
        && matches!(
            pred_tag,
            predicate_tags::RANK_LE | predicate_tags::CUMMASS_LE
        )
}

/// The streamed kernel's select state, split planes, and launch workspaces.
#[must_use]
pub fn streamed_temporary_needs(
    plan: &crate::codegen::launch::LaunchStagePlan,
    region: usize,
    steps: impl Iterator<Item = (StepKind, u32)>,
) -> Vec<TemporaryNeed> {
    let Some(region) = plan.fused.get(region) else {
        return Vec::new();
    };
    let ops = region
        .nodes
        .iter()
        .filter_map(|&node| plan.ops.get(node as usize));
    let selects = ops
        .clone()
        .filter(|op| is_streamed_select(op.tag, op.pred_tag))
        .count();
    let select_bytes = (selects * SELECT_BYTES) as u64;
    let mut needs = Vec::new();
    if select_bytes != 0 {
        needs.push(TemporaryNeed {
            fixed: select_bytes,
            ..TemporaryNeed::default()
        });
    }
    // A split reduction may share a Wide dispatch. Bound those planes by the
    // number of eligible op tags, including any that the emitter ran as Reduce.
    // m4_plane_bytes divides the available space into equal aligned planes.
    // A region splits a reduction only in a Partial step: one whose steps
    // name none splits nothing and takes no plane.
    let steps: Vec<(StepKind, u32)> = steps.collect();
    let splits = steps.iter().any(|&(kind, _)| kind == StepKind::Partial);
    let reductions = ops
        .filter(|op| splits && is_plane_reduce(op.tag))
        .filter_map(|op| op.args.first().copied())
        .collect::<Vec<_>>();
    let planes = reductions.len().min(MAX_SPLIT_REDUCTIONS) as u64;
    needs.extend(reductions.into_iter().map(|value| TemporaryNeed {
        fixed: select_bytes,
        ..TemporaryNeed::for_value(value, ValueTemporary::SplitReduction(planes))
    }));
    needs.extend(steps.into_iter().filter_map(|(kind, input)| {
        let need = match kind {
            StepKind::Reduce => ValueTemporary::RowReduction,
            StepKind::Argmax => {
                ValueTemporary::Rows(u64::from(STREAMED_MAX_GROUPS) * ARGMAX_CANDIDATE_BYTES)
            }
            _ => return None,
        };
        Some(TemporaryNeed::for_value(input, need))
    }));
    needs
}

enum Plan {
    Direct {
        base: u32,
        len: Vec<Dimension>,
        scalar: bool,
        reads: Vec<u32>,
        cross: Vec<u32>,
    },
    Gather {
        text: String,
        writes: u32,
        single_row: bool,
    },
    Generic {
        text: String,
        reads: Vec<u32>,
        writes: u32,
        len: Vec<Dimension>,
        cross: bool,
    },
    Put {
        text: String,
        value: u32,
        len: Vec<Dimension>,
        /// The value is bool: the put packs eight of its cells a byte, so a
        /// thread reads cells other threads write, and it reads them only
        /// once the step that writes them has ended.
        packs: bool,
    },
    Single(String),
    Select {
        node: u32,
        mode: u32,
        a0: String,
        a1: String,
        o0: String,
        input: u32,
    },
    Scatter {
        copy: String,
        rmw: String,
        base_len: Vec<Dimension>,
        result: u32,
    },
    Reduce {
        tag: u8,
        dtype: u8,
        input: u32,
        result: u32,
        len: Vec<Dimension>,
        split: bool,
        two_level: String,
    },
    Argmax {
        text: String,
        input: u32,
    },
}

struct PendingFinal {
    tag: u8,
    dtype: u8,
    input: u32,
    result: u32,
    plane: usize,
    input_ptr: String,
    result_ptr: String,
}

struct Open {
    value: u32,
    kind: StepKind,
    len: Option<Vec<Dimension>>,
    passes: String,
    writes: BTreeSet<u32>,
    prologue_writes: BTreeSet<u32>,
    loop_members: Vec<(u32, u32)>,
    loop_len: Option<Vec<Dimension>>,
    /// The nodes this pass computes: what its step publishes.
    nodes: Vec<u32>,
    /// The nodes it computes in a register alone ([`STEP_FOLD`]).
    folds: Vec<u32>,
}

struct Scheduler<'a> {
    ops: &'a [OpView],
    value_types: &'a [SymbolicType],
    alias: &'a AliasTable,
    slots: BTreeMap<u32, Slots>,
    regs: BTreeMap<u32, String>,
    cases: String,
    steps: Vec<u32>,
    pending_finals: Vec<PendingFinal>,
    pending_scalars: Vec<(u32, u32)>,
    open: Option<Open>,
    /// The nodes of `pending_finals` and `pending_scalars`: the step that
    /// inlines them computes them.
    pending_nodes: Vec<u32>,
    /// Each step's nodes, in step order (`step_node_table`).
    step_nodes: Vec<Vec<u32>>,
    /// Each step's nodes computed in a register and never written
    /// ([`STEP_FOLD`]): every reader of theirs reads the register in the
    /// same loop.
    step_folds: Vec<Vec<u32>>,
    /// Each value's readers in the region, and the values read past it.
    consumers: &'a BTreeMap<u32, usize>,
    escapes: &'a BTreeSet<u32>,
    /// The broadcasts computed in each reader's own pass, never written.
    sunk: BTreeSet<u32>,
}

/// Whether `op` reads each operand at its own element's index through the
/// direct form's loads: a loop member before it in the same pass can hand
/// it the value in a register.
fn reads_at_own_index(op: &OpView) -> bool {
    ((tags::EXP..=tags::SELECT).contains(&op.tag) || op.tag == tags::CAST)
        && !matches!(
            op.tag,
            tags::BROADCAST | tags::GATHER | tags::IOTA | tags::CONST
        )
}

impl Scheduler<'_> {
    /// A step dispatching `word`, which computes `nodes`.
    fn push_step(&mut self, word: u32, nodes: Vec<u32>, folds: Vec<u32>) {
        self.steps.push(word);
        self.step_nodes.push(nodes);
        self.step_folds.push(folds);
    }

    fn direct(&self, node: u32, base: u32) -> DirectCode {
        self.direct_with(node, base, &self.regs)
    }

    fn direct_with(&self, node: u32, base: u32, regs: &BTreeMap<u32, String>) -> DirectCode {
        direct_wide(
            &self.ops[node as usize],
            node as usize,
            base,
            &self.slots[&node],
            self.value_types,
            self.alias,
            regs,
        )
        .expect("planned as direct")
    }

    fn close_loop(&mut self) {
        let Some(o) = self.open.as_mut() else { return };
        if o.loop_members.is_empty() {
            return;
        }
        let members = core::mem::take(&mut o.loop_members);
        o.loop_len = None;
        let first = members[0].0;
        // A member's value read by a member after it at its own index is
        // handed over in a register (every member runs the same elements);
        // one read nowhere else, and not past the region, is never written.
        let forwards = |at: usize| -> usize {
            let base = members[at].1;
            members[at + 1..]
                .iter()
                .filter(|&&(node, _)| reads_at_own_index(&self.ops[node as usize]))
                .map(|&(node, _)| {
                    self.ops[node as usize]
                        .reads()
                        .filter(|&arg| self.alias.resolve(arg) == base)
                        .count()
                })
                .sum()
        };
        let mut held: BTreeMap<u32, String> = BTreeMap::new();
        let mut folds: Vec<u32> = Vec::new();
        // The values never written: a reader handed one in a register names
        // no bytes of it either.
        let mut unwritten: Vec<String> = Vec::new();
        let mut pre = String::new();
        let mut body = String::new();
        for (at, &(node, base)) in members.iter().enumerate() {
            let code = if reads_at_own_index(&self.ops[node as usize]) && !held.is_empty() {
                let mut regs = self.regs.clone();
                regs.extend(held.iter().map(|(&value, bits)| (value, bits.clone())));
                self.direct_with(node, base, &regs)
            } else {
                self.direct(node, base)
            };
            let uses = self.consumers.get(&base).copied().unwrap_or(0);
            let forwarded = forwards(at);
            let dead = self.sunk.contains(&base)
                || (forwarded > 0 && forwarded == uses && !self.escapes.contains(&base));
            let output = format!("po0_@n{node} ");
            let forwarded_reader = reads_at_own_index(&self.ops[node as usize]);
            for line in code.pre.lines() {
                // Its result takes no bytes where never written, and a value
                // it is handed in a register is named by none of its lines.
                let unnamed = (dead && line.contains(&output))
                    || (forwarded_reader && unwritten.iter().any(|named| line.ends_with(named)));
                if !unnamed {
                    let _ = writeln!(pre, "{line}");
                }
            }
            body.push_str(&code.decl);
            let _ = writeln!(body, "      if (i < m4_n_@n{node}) {{");
            for line in code.compute.lines() {
                let _ = writeln!(body, "        {line}");
            }
            if dead {
                folds.push(node);
                unwritten.push(format!("= scratch + offsets[@v{base}];"));
            } else {
                let _ = writeln!(body, "        {}", code.store);
            }
            body.push_str("      }\n");
            if forwarded > 0 {
                let dout = wire_dtype(self.value_types, base).unwrap_or(0);
                held.insert(base, bits_of(dout, &format!("v_@n{node}")));
            }
        }
        let o = self.open.as_mut().expect("open");
        o.nodes.retain(|node| !folds.contains(node));
        o.folds.extend(folds);
        o.passes.push_str(&pre);
        let _ = writeln!(
            o.passes,
            "    for (uint i = m4_gtid; i < m4_n_@n{first}; i += m4_gthreads) {{"
        );
        o.passes.push_str(&body);
        o.passes.push_str("    }\n");
    }

    fn flush_open(&mut self) {
        self.close_loop();
        if let Some(o) = self.open.take() {
            let _ = writeln!(self.cases, "  case {}u: {{", self.steps.len());
            self.cases.push_str(&o.passes);
            self.cases.push_str("    return;\n  }\n");
            self.push_step(streamed_step(o.value, o.kind), o.nodes, o.folds);
        }
    }

    fn prologue(&mut self) -> (String, BTreeSet<u32>) {
        self.regs.clear();
        let mut text = String::new();
        let mut writes = BTreeSet::new();
        for f in core::mem::take(&mut self.pending_finals) {
            let r = format!("r_@r{}", f.result);
            let _ = writeln!(
                text,
                "    const uint {r} = m4_reduce_final({}u, {}u, {}, descriptors[@v{}].len, reinterpret_cast<const device uint*>(m4_planes + {}u * m4_plane_bytes), status, m3_threads, m4_simd_lane, m4_simd_id, m3_tgbuf);",
                f.tag, f.dtype, f.input_ptr, f.input, f.plane
            );
            let _ = writeln!(
                text,
                "    if (m4_gtid == 0u) reinterpret_cast<device uint*>({})[0] = {r};",
                f.result_ptr
            );
            self.regs.insert(f.result, r);
            writes.insert(f.result);
        }
        for (node, base) in core::mem::take(&mut self.pending_scalars) {
            text.push_str(&self.scalar_inline(node, base));
            writes.insert(base);
        }
        (text, writes)
    }

    fn scalar_inline(&mut self, node: u32, base: u32) -> String {
        let code = self.direct(node, base);
        let dout = wire_dtype(self.value_types, base).unwrap_or(0);
        let mut text = String::new();
        text.push_str(&code.pre);
        text.push_str(&code.decl.replace("      ", "    "));
        text.push_str("    { const uint i = 0u;\n");
        for line in code.compute.lines() {
            let _ = writeln!(text, "      {line}");
        }
        let _ = writeln!(text, "      if (m4_gtid == 0u) {} }}", code.store);
        let r = format!("r_@r{base}");
        let _ = writeln!(
            text,
            "    const uint {r} = {};",
            bits_of(dout, &format!("v_@n{node}"))
        );
        self.regs.insert(base, r);
        text
    }

    fn begin(&mut self, value: u32, kind: StepKind, len: Option<Vec<Dimension>>) {
        let (passes, prologue_writes) = self.prologue();
        let nodes = core::mem::take(&mut self.pending_nodes);
        self.open = Some(Open {
            value,
            kind,
            len,
            passes,
            writes: BTreeSet::new(),
            prologue_writes,
            loop_members: Vec::new(),
            loop_len: None,
            nodes,
            folds: Vec::new(),
        });
    }

    fn flush_pending(&mut self) {
        self.flush_open();
        if self.pending_finals.is_empty() && self.pending_scalars.is_empty() {
            return;
        }
        let value = self
            .pending_finals
            .first()
            .map(|f| f.result)
            .or_else(|| self.pending_scalars.first().map(|s| s.1))
            .unwrap_or(0);
        let (text, _) = self.prologue();
        let nodes = core::mem::take(&mut self.pending_nodes);
        let _ = writeln!(self.cases, "  case {}u: {{", self.steps.len());
        self.cases.push_str("    if (m4_group.x != 0) return;\n");
        self.cases.push_str(&text);
        self.cases.push_str("    return;\n  }\n");
        self.push_step(streamed_step(value, StepKind::Single), nodes, Vec::new());
    }

    fn reads_pending(&self, reads: &[u32]) -> bool {
        reads.iter().any(|v| {
            self.pending_finals.iter().any(|f| f.result == *v)
                || self.pending_scalars.iter().any(|s| s.1 == *v)
        })
    }

    fn ensure_open(
        &mut self,
        value: u32,
        kind: StepKind,
        len: &[Dimension],
        fits: impl Fn(&Open) -> bool,
    ) {
        if self.open.as_ref().is_some_and(|o| !fits(o)) {
            self.flush_open();
        }
        if self.open.is_none() {
            self.begin(value, kind, Some(len.to_vec()));
        }
        let o = self.open.as_mut().expect("opened");
        if o.len.is_none() {
            o.len = Some(len.to_vec());
        }
    }
}

pub(super) fn kernel_head(
    function_name: &str,
    stage: &CompiledStage,
    channel_count: usize,
    extra: &str,
) -> String {
    let mut source = String::new();
    source.push_str(RUNTIME_TEMPLATE);
    source.push('\n');
    source.push_str(grouped_preamble());
    source.push_str(STEP_STRUCT);
    source.push_str(BROADCAST_INDEX);
    let _ = writeln!(source, "kernel void {function_name}(");
    source.push_str("    const device uchar* lane_bytes [[buffer(0)]],\n");
    source.push_str("    const device M1ValueDesc* all_descriptors [[buffer(1)]],\n");
    source.push_str("    const device M1OpParams* params [[buffer(2)]],\n");
    source.push_str("    const device uint* offsets [[buffer(3)]],\n");
    let _ = writeln!(
        source,
        "    const device ulong* {} [[buffer({})]],",
        LANE_SCRATCH.name, LANE_SCRATCH.metal_buffer
    );
    source.push_str("    const device M3GroupLayout* layout [[buffer(5)]],\n");
    source.push_str("    const device uint* channel_bindings [[buffer(6)]],\n");
    source.push_str("    device uchar* pending_flags [[buffer(7)]],\n");
    source.push_str("    const device uint* lane_indices [[buffer(8)]],\n");
    source.push_str("    const device M3RowMeta* all_row_meta [[buffer(9)]],\n");
    source.push_str("    const device uint* row_indices [[buffer(10)]],\n");
    source.push_str("    constant M4Step& step [[buffer(11)]],\n");
    let _ = writeln!(
        source,
        "    const device M1OutputSeat* all_intrinsic_at [[buffer({M3_INTRINSIC_TABLE_BUFFER})]],"
    );
    source.push_str(&argument());
    source.push_str("    uint2 m4_group [[threadgroup_position_in_grid]],\n");
    source.push_str("    uint2 m4_groups [[threadgroups_per_grid]],\n");
    source.push_str("    uint2 m4_tid [[thread_position_in_threadgroup]],\n");
    source.push_str("    uint2 m4_threads [[threads_per_threadgroup]],\n");
    source.push_str("    uint m4_simd_lane [[thread_index_in_simdgroup]],\n");
    source.push_str("    uint m4_simd_id [[simdgroup_index_in_threadgroup]]) {\n");
    source.push_str("  const uint m3_tid = m4_tid.x;\n");
    source.push_str("  const uint m3_threads = m4_threads.x;\n");
    let _ = writeln!(
        source,
        "  threadgroup M1ArgmaxCandidate m3_tgbuf[{METAL_M3_REGION_THREADS}];"
    );
    source.push_str(extra);
    source.push_str("  const uint dispatch_lane = m4_group.y;\n");
    source.push_str("  if (dispatch_lane >= layout->lane_count) return;\n");
    source.push_str("  const uint lane_index = lane_indices[dispatch_lane];\n");
    source.push_str(
        "  const device M3LaneHeader* header = \
         reinterpret_cast<const device M3LaneHeader*>(lane_bytes);\n",
    );
    source.push_str(
        "  const device M3LaneRecord* lanes = \
         reinterpret_cast<const device M3LaneRecord*>(lane_bytes + sizeof(M3LaneHeader));\n",
    );
    source.push_str(
        "  const device M3LaneChannelSlot* slots = \
         reinterpret_cast<const device M3LaneChannelSlot*>(lane_bytes + \
         sizeof(M3LaneHeader) + header->lane_count * sizeof(M3LaneRecord));\n",
    );
    source.push_str("  const M3LaneRecord lane = lanes[lane_index];\n");
    source.push_str("  const M3RowMeta row_meta = all_row_meta[lane_index];\n");
    source.push_str(
        "  device M1Status* status = \
         reinterpret_cast<device M1Status*>(lane.commit_slot);\n",
    );
    source.push_str("  if (status->state != 1) return;\n");
    let _ = writeln!(
        source,
        "  if (m3_threads > {METAL_M3_REGION_THREADS}u) {{ \
         if (m3_tid == 0 && m4_group.x == 0) m1_fault(status, {M3_THREADS_EXCEEDED:#X}u); return; }}"
    );
    source.push_str(
        "  const device M1ValueDesc* descriptors = all_descriptors + \
         dispatch_lane * layout->value_count;\n",
    );
    source.push_str(
        "  const device M1OpParams* lane_params = params + \
         dispatch_lane * layout->reserved2;\n",
    );
    source.push_str(
        "  device uchar* scratch = reinterpret_cast<device uchar*>(lane_scratch[dispatch_lane]);\n",
    );
    source.push_str("  device uchar* temporary = scratch + layout->temporary_offset;\n");
    source.push_str(
        "  const device bfloat* logits = \
         reinterpret_cast<const device bfloat*>(lane.logits_base);\n",
    );
    emit_intrinsic_table(&mut source, stage);
    for channel in 0..channel_count {
        let _ = writeln!(
            source,
            "  const uint dense_{channel} = channel_bindings[dispatch_lane * layout->reserved0 + {channel}];"
        );
        let _ = writeln!(
            source,
            "  const M3LaneChannelSlot channel_{channel} = slots[lane.channel_slot_offset + dense_{channel}];"
        );
        let _ = writeln!(
            source,
            "  const uint pending_index_{channel} = lane.channel_slot_offset + dense_{channel};"
        );
        let _ = writeln!(
            source,
            "  const device uchar* current_{channel} = reinterpret_cast<const device uchar*>(\
             pending_flags[pending_index_{channel}] != 0 ? channel_{channel}.pending_cell : \
             channel_{channel}.committed_cell);"
        );
        let _ = writeln!(
            source,
            "  device uchar* pending_{channel} = reinterpret_cast<device uchar*>(\
             channel_{channel}.pending_cell);"
        );
    }
    source.push_str("  const uint m4_gtid = m4_group.x * m3_threads + m3_tid;\n");
    source.push_str("  const uint m4_gthreads = m4_groups.x * m3_threads;\n");

    source
}

#[allow(clippy::too_many_lines)]
pub fn emit_streamed_region(
    function_name: &str,
    stage: &CompiledStage,
    region: &Region,
    rows: &Rows,
) -> Result<(String, Vec<u32>), EmitError> {
    if !library_region_valid(stage, region) {
        return Err(EmitError::LibraryRegionAbiInvalid(RegionForm::GroupedFused));
    }
    let ops: Vec<OpView> = OpView::of_all(&stage.normalized.ops);
    outputs_bindable(&ops, region)?;
    let bases = result_bases(&ops);
    let channel_count = used_channel_slots(&ops);
    let value_types = &stage.normalized.value_types;

    let has_select = ops.iter().zip(0u32..).any(|(op, node)| {
        region.nodes.iter().any(|n| n.index() as u32 == node)
            && op.tag == tags::PIVOT_THRESHOLD
            && matches!(
                op.pred_tag,
                predicate_tags::RANK_LE | predicate_tags::CUMMASS_LE
            )
    });
    let extra = if has_select {
        "  threadgroup atomic_uint m4_sel_tg_hist[768];\n  threadgroup uint m4_sel_scan[1024];\n"
    } else {
        ""
    };
    let mut source = kernel_head(function_name, stage, channel_count, extra);

    // The values read where they lie ([`Rows`]) this region computes, and
    // each node of it reading one with the chain it evaluates.
    let owned: Vec<usize> = region
        .nodes
        .iter()
        .map(|node| node.index())
        .filter(|&node| rows.computes(node))
        .collect();
    let reading: Vec<(usize, u32, Vec<usize>)> = region
        .nodes
        .iter()
        .map(|node| node.index())
        .filter(|&node| !rows.computes(node))
        .filter_map(|node| {
            let first = *ops.get(node)?.args.first()?;
            rows.read_in_place(first)?;
            Some((node, first, rows.chain(stage, first)))
        })
        .collect();
    let read_chain: Vec<usize> = reading
        .iter()
        .flat_map(|(_, _, chain)| chain.iter().copied())
        .collect::<BTreeSet<usize>>()
        .into_iter()
        .collect();
    if !read_chain.is_empty() {
        source.push_str(&rows.kernel_lines(stage, &read_chain));
    }

    let escapes = crate::codegen::alias::escaping_values(region);
    let covers =
        |source: u32, result: u32| crate::codegen::alias::covers(value_types, source, result);
    let is_view_reshape = |node: usize| -> bool {
        let Some(op) = ops.get(node) else {
            return false;
        };
        op.tag == tags::RESHAPE
            && op.results == 1
            && op.args.len() == 1
            && !escapes.contains(&bases[node])
            && covers(op.args[0], bases[node])
    };
    let mut alias = AliasTable::new();
    for &node in &region.nodes {
        let node = node.index();
        if is_view_reshape(node) {
            let arg = ops[node].args[0];
            alias.elide(bases[node], arg);
        }
    }
    let mut consumers: BTreeMap<u32, usize> = BTreeMap::new();
    for &node in &region.nodes {
        if is_view_reshape(node.index()) {
            continue;
        }
        if let Some(op) = ops.get(node.index()) {
            for arg in op.reads() {
                *consumers.entry(alias.resolve(arg)).or_insert(0) += 1;
            }
        }
    }
    let mut fused_argmax: BTreeMap<usize, usize> = BTreeMap::new();
    let mut elided_gather: BTreeSet<usize> = BTreeSet::new();
    for &node in &region.nodes {
        let node = node.index();
        let Some(op) = ops.get(node) else { continue };
        if op.tag != tags::REDUCE_ARGMAX || op.args.len() != 1 {
            continue;
        }
        let source_value = alias.resolve(op.args[0]);
        if consumers.get(&source_value).copied().unwrap_or(0) != 1
            || escapes.contains(&source_value)
        {
            continue;
        }
        let producer = region.nodes.iter().map(|n| n.index()).find(|&n| {
            bases[n] == source_value
                && ops.get(n).is_some_and(|p| {
                    p.tag == tags::OUTPUT && addressed_slot(stage, p, bases[n]).is_none()
                })
        });
        if let Some(producer) = producer {
            fused_argmax.insert(node, producer);
            elided_gather.insert(producer);
        }
    }
    let region_nodes: Vec<usize> = region
        .nodes
        .iter()
        .map(|n| n.index())
        .filter(|&node| !rows.computes(node))
        .collect();
    let log_softmax = match_log_softmax(
        &region_nodes,
        &ops,
        &bases,
        &alias,
        &consumers,
        &escapes,
        // Any float the guest wire carries: the fold loads through the
        // runtime's dtype-aware reads and stores as every streamed op does.
        |v| {
            value_types.get(v as usize).is_some_and(|ty| {
                matches!(
                    ty.dtype,
                    eta_ir::Dtype::F32 | eta_ir::Dtype::F16 | eta_ir::Dtype::Bf16
                ) && eta_ir::types::to_wire(ty.dtype).is_some()
            })
        },
        |v| length_key(value_types, v),
    );
    let folded: BTreeSet<usize> = log_softmax
        .iter()
        .flat_map(|chain| {
            let mut nodes: Vec<usize> = chain
                .into_sum
                .iter()
                .chain(chain.into_out.iter())
                .copied()
                .collect();
            if let Some(added) = chain.added {
                nodes.extend([chain.out, added.broadcast]);
            }
            nodes
        })
        .collect();
    let value_ptr = |value: u32| format!("scratch + offsets[@v{value}]");
    let argmax_over_f32 = |op: &OpView| -> bool {
        op.args
            .first()
            .and_then(|&arg| value_types.get(alias.resolve(arg) as usize))
            .is_some_and(|ty| ty.dtype == eta_ir::Dtype::F32)
    };
    // Lengths one same-index op ties: its operands that are not one element
    // are read at its own element, so each is as long as its result,
    // whatever dims spell it (a symbolic row count beside a static one). The
    // passes compare a length's class, its first spelling.
    let mut classes: Vec<Vec<Vec<Dimension>>> = Vec::new();
    for &node in &region.nodes {
        let node = node.index();
        let (Some(op), Some(&base)) = (ops.get(node), bases.get(node)) else {
            continue;
        };
        if !reads_at_own_index(op) {
            continue;
        }
        let out = length_key(value_types, alias.resolve(base));
        if out.is_empty() {
            continue;
        }
        for arg in op.reads() {
            let key = length_key(value_types, alias.resolve(arg));
            if key.is_empty() || key == out || key.len() != out.len() {
                continue;
            }
            let at = |classes: &Vec<Vec<Vec<Dimension>>>, key: &Vec<Dimension>| {
                classes.iter().position(|class| class.contains(key))
            };
            match (at(&classes, &out), at(&classes, &key)) {
                (Some(a), Some(b)) if a != b => {
                    let (keep, fold) = (a.min(b), a.max(b));
                    let folded = classes.remove(fold);
                    classes[keep].extend(folded);
                }
                (Some(_), Some(_)) => {}
                (Some(a), None) => classes[a].push(key),
                (None, Some(b)) => classes[b].push(out.clone()),
                (None, None) => classes.push(vec![out.clone(), key]),
            }
        }
    }
    let key_of = |value: u32| {
        let key = length_key(value_types, value);
        classes
            .iter()
            .find(|class| class.contains(&key))
            .map_or(key, |class| class[0].clone())
    };

    let mut planned: Vec<(u32, Plan)> = Vec::new();
    let mut planned_slots: BTreeMap<u32, Slots> = BTreeMap::new();
    for &node in &region.nodes {
        let node = node.index();
        let Some(op) = ops.get(node) else {
            return Err(EmitError::RegionNodeOutOfRange(RegionForm::GroupedFused));
        };
        let base = bases[node];
        if rows.computes(node) {
            continue;
        }
        if let Some(&(_, input, ref chain)) = reading.iter().find(|(reader, _, _)| *reader == node)
        {
            let node_u32 = u32::try_from(node)
                .map_err(|_| EmitError::RegionNodeOutOfRange(RegionForm::GroupedFused))?;
            let from = rows
                .read_in_place(input)
                .ok_or(EmitError::RegionNodesUnordered(RegionForm::GroupedFused))?;
            let slots = Slots::of(op, base, |value| value_ptr(alias.resolve(value)));
            let plan = match op.tag {
                tags::REDUCE_SUM | tags::REDUCE_MAX | tags::REDUCE_MIN => Plan::Reduce {
                    tag: op.tag,
                    dtype: wire_dtype(value_types, input).unwrap_or(0),
                    input,
                    result: base,
                    len: key_of(input),
                    split: false,
                    // Its level-0 load evaluates the chain where it lies.
                    two_level: format!(
                        "    m4_reduce_two_levels_by({}u, M4Load@n{from}{{m4_rows}}, {}, temporary, descriptors[@v{input}], step.level, m4_group.x, m3_tid, m3_threads, m3_tgbuf, m4_simd_lane, m4_simd_id);\n",
                        op.tag, slots.o0
                    ),
                },
                tags::GATHER_ROW => {
                    // The runtime's row gather (`0x61`), its element read
                    // where it lies.
                    let index = *op
                        .args
                        .get(1)
                        .ok_or(EmitError::RegionNodesUnordered(RegionForm::GroupedFused))?;
                    let store = if wire_dtype(value_types, base) == Some(3) {
                        format!("m1_store_b(go, r, ok && m4_r@n{from}(m4_rows, r, uint(c)))")
                    } else {
                        format!(
                            "m1_store_fd(go, r, ok ? float(m4_r@n{from}(m4_rows, r, uint(c))) : 0.0f, descriptors[@v{base}].dtype)"
                        )
                    };
                    let mut reads = rows.roots(stage, chain);
                    reads.push(alias.resolve(index));
                    Plan::Generic {
                        text: format!(
                            "    {{ const M1ValueDesc gd = descriptors[@v{input}]; const uint gx = descriptors[@v{index}].dtype; device uchar* go = {};\n      for (uint r = m4_gtid; r < gd.dims[0]; r += m4_gthreads) {{ const long c = m1_load_index({}, r, gx); const bool ok = c >= 0 && uint(c) < gd.dims[1]; {store}; }} }}\n",
                            slots.o0, slots.a1
                        ),
                        reads,
                        writes: base,
                        len: key_of(base),
                        cross: true,
                    }
                }
                _ => return Err(EmitError::RegionNodesUnordered(RegionForm::GroupedFused)),
            };
            planned.push((node_u32, plan));
            continue;
        }
        if elided_gather.contains(&node) || is_view_reshape(node) || folded.contains(&node) {
            continue;
        }
        if let Some(chain) = log_softmax
            .iter()
            .find(|chain| chain.sum == node || chain.planned_at() == node)
        {
            let node_u32 = u32::try_from(node)
                .map_err(|_| EmitError::RegionNodeOutOfRange(RegionForm::GroupedFused))?;
            let (x, m, s) = (value_ptr(chain.x), value_ptr(chain.m), value_ptr(chain.s));
            let row_desc = format!("descriptors[lane_params[@p{}].a0]", chain.max);
            if chain.sum == node {
                // sum(exp(x - max[row])) from x itself: its level-0 load
                // centres and exponentiates, so neither is written.
                planned.push((
                    node_u32,
                    Plan::Reduce {
                        tag: tags::REDUCE_SUM,
                        dtype: 0,
                        input: chain.x,
                        result: chain.s,
                        len: key_of(chain.x),
                        split: false,
                        two_level: format!(
                            "    m4_reduce_two_levels({}u, {x}, {s}, temporary, {row_desc}, step.level, m4_group.x, m3_tid, m3_threads, m3_tgbuf, m4_simd_lane, m4_simd_id, {m}, descriptors[@v{}].dtype);\n",
                            tags::REDUCE_SUM,
                            chain.m
                        ),
                    },
                ));
            } else {
                // (x - max[row]) - log(sum[row]), plus a row's added value
                // where the chain ends in one: the chain's own order, in one
                // pass over x.
                let y = value_ptr(bases[node]);
                let out = bases[node];
                let (added_decl, added) = match chain.added {
                    Some(added) => (
                        format!(
                            " const device uchar* la = {}; const M1ValueDesc la_from = descriptors[@v{}]; const M1ValueDesc la_to = descriptors[@v{}]; const M4Spread la_spread = m4_spread_of(la_from, la_to);",
                            value_ptr(added.row),
                            added.row,
                            added.spread
                        ),
                        if added.left {
                            (
                                "m1_load_f(la, la_from.len == 1u ? 0u : m4_spread_index(la_spread, la_from, la_to, i), la_from.dtype) + (",
                                ")",
                            )
                        } else {
                            (
                                "(",
                                ") + m1_load_f(la, la_from.len == 1u ? 0u : m4_spread_index(la_spread, la_from, la_to, i), la_from.dtype)",
                            )
                        },
                    ),
                    None => (String::new(), ("", "")),
                };
                let (open_add, close_add) = added;
                let mut reads = vec![chain.x, chain.m, chain.s];
                reads.extend(chain.added.map(|added| added.row));
                planned.push((
                    node_u32,
                    Plan::Generic {
                        text: format!(
                            "    {{ const device uchar* lx = {x}; const device uchar* lm = {m}; const device uchar* ls = {s};{added_decl} device uchar* ly = {y};\n      const uint lxd = descriptors[@v{xv}].dtype, lmd = descriptors[@v{mv}].dtype, lsd = descriptors[@v{sv}].dtype;\n      const uint m4_n_@n{node} = descriptors[@v{out}].len; const uint m4_last_@n{node} = {row_desc}.last;\n      uint lrow = 0xFFFFFFFFu; float lmax = 0.0f, llog = 0.0f;\n      for (uint i = m4_gtid; i < m4_n_@n{node}; i += m4_gthreads) {{ const uint row = i / m4_last_@n{node}; if (row != lrow) {{ lrow = row; lmax = m1_load_f(lm, row, lmd); llog = precise::log(m1_load_f(ls, row, lsd)); }} m1_store_f(ly, i, {open_add}(m1_load_f(lx, i, lxd) - lmax) - llog{close_add}); }} }}\n",
                            xv = chain.x,
                            mv = chain.m,
                            sv = chain.s
                        ),
                        reads,
                        writes: out,
                        len: key_of(out),
                        cross: true,
                    },
                ));
            }
            continue;
        }
        let node_u32 = u32::try_from(node)
            .map_err(|_| EmitError::RegionNodeOutOfRange(RegionForm::GroupedFused))?;
        if let Some(&producer) = fused_argmax.get(&node) {
            let slots = Slots::of(op, base, |value| value_ptr(alias.resolve(value)));
            let mut body = String::new();
            emit_logits_argmax(&mut body, value_ref(bases[producer]), &slots.o0);
            planned.push((node_u32, Plan::Single(body)));
            continue;
        }
        let mut slots = Slots::of(op, base, |value| value_ptr(alias.resolve(value)));
        let reads: Vec<u32> = op.reads().map(|a| alias.resolve(a)).collect();
        if op.tag == tags::OUTPUT {
            let single_row = key_of(base).len() <= 1;
            let mut body = String::new();
            let desc = value_ref(base);
            match addressed_slot(stage, op, base) {
                Some(slot) => emit_addressed_gather(
                    &mut body,
                    op,
                    desc,
                    slot,
                    &slots.o0,
                    "m4_gtid",
                    "m4_gthreads",
                ),
                None => emit_logits_gather(&mut body, desc, &slots.o0, "m4_gtid", "m4_gthreads"),
            }
            planned.push((
                node_u32,
                Plan::Gather {
                    text: body,
                    writes: base,
                    single_row,
                },
            ));
            continue;
        }
        if op.tag == tags::GUMBEL_ARGMAX
            && let Some(&state) = op.args.get(3)
        {
            // The rng state, the fourth operand, rides in `o1`: the op
            // has one result.
            slots.o1 = value_ptr(alias.resolve(state));
        }
        if op.tag == tags::CHAN_TAKE || op.tag == tags::CHAN_READ {
            slots.a0 = format!("current_{}", op.chan);
        } else if op.tag == tags::CHAN_PUT {
            slots.o0 = format!("pending_{}", op.chan);
        }
        let kind = op_step_kind(op.tag, op.pred_tag, argmax_over_f32(op));
        let generic_wide = format!(
            "    ptir_m1_execute_part({}u, status, descriptors, lane_params + @p{node}, {}, {}, {}, {}, {}, temporary, m4_gtid, m4_gthreads);\n",
            op.tag, slots.a0, slots.a1, slots.a2, slots.o0, slots.o1
        );
        // Reductions dispatch and size scratch from the descriptor the shader reads.
        let input = op.args.first().copied().unwrap_or(base);
        let plan = match kind {
            StepKind::Single if is_streamed_select(op.tag, op.pred_tag) => Plan::Select {
                node: node_u32,
                mode: u32::from(op.pred_tag == predicate_tags::CUMMASS_LE),
                a0: slots.a0.clone(),
                a1: slots.a1.clone(),
                o0: slots.o0.clone(),
                input: reads.first().copied().unwrap_or(base),
            },
            StepKind::Single if matches!(op.tag, tags::SCATTER_ADD | tags::SCATTER_SET) => {
                Plan::Scatter {
                    copy: format!(
                        "    m1_copy_typed_range({}, {}, descriptors[lane_params[@p{node}].a0].len, descriptors[lane_params[@p{node}].a0].dtype, m4_gtid, m4_gthreads);\n",
                        slots.a0, slots.o0
                    ),
                    rmw: format!(
                        "    if (m4_group.x != 0) return;\n    if (m3_tid == 0) m1_scatter_rmw({}u, {}, {}, {}, descriptors[lane_params[@p{node}].a0], descriptors[lane_params[@p{node}].a1], descriptors[lane_params[@p{node}].a2]);\n",
                        op.tag, slots.a1, slots.a2, slots.o0
                    ),
                    base_len: reads.first().map_or_else(Vec::new, |&v| key_of(v)),
                    result: base,
                }
            }
            StepKind::Wide if op.tag == tags::CHAN_PUT => Plan::Put {
                text: format!(
                    "{generic_wide}    if (m4_gtid == 0) pending_flags[pending_index_{}] = 1;\n",
                    op.chan
                ),
                value: reads.first().copied().unwrap_or(base),
                len: reads.first().map_or_else(Vec::new, |&v| key_of(v)),
                packs: reads
                    .first()
                    .and_then(|&v| wire_dtype(value_types, v))
                    .is_some_and(|dtype| dtype == 3),
            },
            StepKind::Wide => {
                let probe = BTreeMap::new();
                if direct_wide(op, node, base, &slots, value_types, &alias, &probe).is_some() {
                    let len = key_of(base);
                    planned_slots.insert(node_u32, slots);
                    Plan::Direct {
                        base,
                        scalar: len.is_empty(),
                        len,
                        cross: if matches!(op.tag, tags::BROADCAST | tags::GATHER) {
                            reads.first().copied().into_iter().collect()
                        } else {
                            Vec::new()
                        },
                        reads,
                    }
                } else {
                    let same_index = (tags::EXP..=tags::SELECT).contains(&op.tag)
                        || matches!(
                            op.tag,
                            tags::RNG
                                | tags::RNG_KEYED
                                | tags::RESHAPE
                                | tags::CHAN_TAKE
                                | tags::CHAN_READ
                                | tags::BROADCAST
                        );
                    Plan::Generic {
                        text: generic_wide,
                        reads,
                        writes: base,
                        len: key_of(base),
                        cross: !same_index || op.tag == tags::BROADCAST,
                    }
                }
            }
            StepKind::Single => {
                let mut body = String::from("    if (m4_group.x != 0) return;\n");
                let _ = writeln!(
                    body,
                    "    ptir_m1_execute_mt({}u, status, descriptors, lane_params + @p{node}, {}, {}, {}, {}, {}, temporary, m3_tid, m3_threads, m3_tgbuf);",
                    op.tag, slots.a0, slots.a1, slots.a2, slots.o0, slots.o1
                );
                if op.tag == tags::CHAN_PUT {
                    let _ = writeln!(
                        body,
                        "    if (m3_tid == 0) pending_flags[pending_index_{}] = 1;",
                        op.chan
                    );
                }
                Plan::Single(body)
            }
            StepKind::Reduce => {
                let dtype = wire_dtype(value_types, input).unwrap_or(3);
                let len = key_of(input);
                let two_level = format!(
                    "    m4_reduce_two_levels({}u, {}, {}, temporary, descriptors[lane_params[@p{node}].a0], step.level, m4_group.x, m3_tid, m3_threads, m3_tgbuf, m4_simd_lane, m4_simd_id);\n",
                    op.tag, slots.a0, slots.o0
                );
                planned_slots.insert(node_u32, slots);
                Plan::Reduce {
                    tag: op.tag,
                    dtype,
                    input,
                    result: base,
                    split: len.len() <= 1 && dtype != 3,
                    len,
                    two_level,
                }
            }
            StepKind::Argmax if op.tag == tags::GUMBEL_ARGMAX => Plan::Argmax {
                text: format!(
                    "    if (step.level == 0u) m4_gumbel_partial({}, {}, {}, {}, temporary, descriptors[lane_params[@p{node}].a0], descriptors[lane_params[@p{node}].a1], descriptors[lane_params[@p{node}].a2], descriptors[lane_params[@p{node}].imm], m4_group.x, m4_groups.x, m3_tid, m3_threads, m3_tgbuf);\n    else {{ if (m4_group.x != 0) return; m4_argmax_final(temporary, {}, descriptors[lane_params[@p{node}].a0], step.groups, m3_tid, m3_threads, m3_tgbuf); }}\n",
                    slots.a0, slots.a1, slots.a2, slots.o1, slots.o0
                ),
                input,
            },
            StepKind::Argmax => Plan::Argmax {
                text: format!(
                    "    if (step.level == 0u) m4_argmax_partial({}, temporary, descriptors[lane_params[@p{node}].a0], m4_group.x, m4_groups.x, m3_tid, m3_threads, m3_tgbuf);\n    else {{ if (m4_group.x != 0) return; m4_argmax_final(temporary, {}, descriptors[lane_params[@p{node}].a0], step.groups, m3_tid, m3_threads, m3_tgbuf); }}\n",
                    slots.a0, slots.o0
                ),
                input,
            },
            StepKind::Partial => unreachable!("op_step_kind never answers Partial"),
        };
        planned.push((node_u32, plan));
    }

    let select_count = planned
        .iter()
        .filter(|(_, plan)| matches!(plan, Plan::Select { .. }))
        .count();
    let select_bytes = select_count * SELECT_BYTES;
    let split_count = planned
        .iter()
        .filter(|(_, plan)| matches!(plan, Plan::Reduce { split: true, .. }))
        .count()
        .min(MAX_SPLIT_REDUCTIONS);
    if split_count > 0 {
        let _ = writeln!(
            source,
            "  device uchar* m4_planes = temporary + {select_bytes}u;\n  const uint m4_plane_bytes = ((layout->scratch_stride - layout->temporary_offset - {select_bytes}u) / {split_count}u) & ~15u;"
        );
    }

    let mut sched = Scheduler {
        ops: &ops,
        value_types,
        alias: &alias,
        slots: planned_slots,
        regs: BTreeMap::new(),
        cases: String::new(),
        steps: Vec::new(),
        pending_finals: Vec::new(),
        pending_scalars: Vec::new(),
        open: None,
        pending_nodes: Vec::new(),
        step_nodes: Vec::new(),
        step_folds: Vec::new(),
        consumers: &consumers,
        escapes: &escapes,
        sunk: BTreeSet::new(),
    };
    // A broadcast whose every reader is a same-index member of its length,
    // and read past none of the region, is computed in each reader's own
    // pass from its source, handed over in a register and never written:
    // its readers' passes, not a pass of its own, bear it.
    let mut sunk: BTreeMap<u32, (u32, u32, Vec<u32>)> = BTreeMap::new();
    for (node, plan) in &planned {
        let Plan::Direct {
            base,
            scalar: false,
            len,
            reads,
            ..
        } = plan
        else {
            continue;
        };
        if ops
            .get(*node as usize)
            .is_none_or(|op| op.tag != tags::BROADCAST)
            || escapes.contains(base)
        {
            continue;
        }
        let mut readers = 0usize;
        let mut all_fit = true;
        for (reader, reader_plan) in &planned {
            let Some(op) = ops.get(*reader as usize) else {
                continue;
            };
            let reads_it = op
                .reads()
                .filter(|&arg| alias.resolve(arg) == *base)
                .count();
            if reads_it == 0 {
                continue;
            }
            match reader_plan {
                Plan::Direct {
                    scalar: false,
                    len: reader_len,
                    ..
                } if reads_at_own_index(op) && reader_len == len => {
                    readers += reads_it;
                }
                _ => all_fit = false,
            }
        }
        if all_fit && readers > 0 && consumers.get(base).copied().unwrap_or(0) == readers {
            sunk.insert(*base, (*node, *base, reads.clone()));
        }
    }
    sched.sunk = sunk.keys().copied().collect();
    let mut planes_used = 0usize;
    let mut select_used = 0usize;
    for (node, plan) in &planned {
        let node = *node;
        match plan {
            Plan::Direct {
                base,
                scalar: true,
                reads,
                cross,
                ..
            } => {
                let wrote = sched
                    .open
                    .as_ref()
                    .is_some_and(|o| reads.iter().any(|v| o.writes.contains(v)));
                let _ = cross;
                if sched.open.is_some() && !wrote {
                    sched.close_loop();
                    let text = sched.scalar_inline(node, *base);
                    let o = sched.open.as_mut().expect("open");
                    o.passes.push_str(&text);
                    o.prologue_writes.insert(*base);
                    o.nodes.push(node);
                } else {
                    if wrote {
                        sched.flush_open();
                    }
                    sched.pending_scalars.push((node, *base));
                    sched.pending_nodes.push(node);
                }
            }
            Plan::Direct {
                base,
                len,
                reads,
                cross,
                ..
            } => {
                if sunk.contains_key(base) {
                    continue;
                }
                // The broadcasts it reads that its pass computes: each one's
                // source is read at another element, so it must not be one
                // this pass writes.
                let carried: Vec<(u32, u32, Vec<u32>)> = ops[node as usize]
                    .reads()
                    .map(|arg| alias.resolve(arg))
                    .filter_map(|value| sunk.get(&value).cloned())
                    .fold(Vec::new(), |mut held, one| {
                        if !held.iter().any(|h: &(u32, u32, Vec<u32>)| h.0 == one.0) {
                            held.push(one);
                        }
                        held
                    });
                let sources: Vec<u32> = carried.iter().flat_map(|c| c.2.iter().copied()).collect();
                let regs = sched.regs.clone();
                sched.ensure_open(*base, StepKind::Wide, len, |o| {
                    o.len.as_ref().is_none_or(|l| l == len)
                        && !cross.iter().chain(&sources).any(|v| o.writes.contains(v))
                        && !reads
                            .iter()
                            .chain(&sources)
                            .any(|v| o.prologue_writes.contains(v) && !regs.contains_key(v))
                });
                if sched
                    .open
                    .as_ref()
                    .is_some_and(|o| o.loop_len.as_ref().is_some_and(|l| l != len))
                {
                    sched.close_loop();
                }
                let o = sched.open.as_mut().expect("opened");
                if o.loop_len.is_none() {
                    o.loop_len = Some(len.clone());
                }
                for (b_node, b_base, _) in &carried {
                    if !o.loop_members.iter().any(|&(member, _)| member == *b_node) {
                        o.loop_members.push((*b_node, *b_base));
                        o.nodes.push(*b_node);
                    }
                }
                o.loop_members.push((node, *base));
                o.writes.insert(*base);
                o.nodes.push(node);
            }
            Plan::Gather {
                text,
                writes,
                single_row,
            } => {
                let len = key_of(*writes);
                sched.ensure_open(*writes, StepKind::Wide, &len, |o| {
                    o.len.as_ref().is_none_or(|l| *l == len)
                });
                sched.close_loop();
                let o = sched.open.as_mut().expect("opened");
                o.passes.push_str(text);
                o.nodes.push(node);
                if *single_row {
                    o.writes.insert(*writes);
                } else {
                    sched.flush_open();
                }
            }
            Plan::Generic {
                text,
                reads,
                writes,
                len,
                cross,
            } => {
                if sched.open.is_none() && sched.reads_pending(reads) {
                    sched.flush_pending();
                }
                sched.ensure_open(*writes, StepKind::Wide, len, |o| {
                    o.len.as_ref().is_none_or(|l| l == len)
                        && !(*cross && reads.iter().any(|v| o.writes.contains(v)))
                        && !reads.iter().any(|v| o.prologue_writes.contains(v))
                });
                sched.close_loop();
                let o = sched.open.as_mut().expect("opened");
                o.passes.push_str(text);
                o.writes.insert(*writes);
                o.nodes.push(node);
            }
            Plan::Put {
                text,
                value,
                len,
                packs,
            } => {
                // A packing put reads cells across threads: never in the
                // step whose threads write them (a grid has no barrier).
                if *packs
                    && sched
                        .open
                        .as_ref()
                        .is_some_and(|o| o.writes.contains(value))
                {
                    sched.flush_open();
                }
                sched.ensure_open(*value, StepKind::Wide, len, |o| {
                    o.len.as_ref().is_none_or(|l| l == len || len.is_empty())
                        && !(*packs && o.writes.contains(value))
                });
                sched.close_loop();
                let o = sched.open.as_mut().expect("opened");
                o.passes.push_str(text);
                o.nodes.push(node);
            }
            Plan::Reduce {
                tag,
                dtype,
                input,
                result,
                len,
                split,
                two_level,
            } => {
                if *split && planes_used < split_count {
                    let source = sched.alias.resolve(*input);
                    if sched.open.is_none() && sched.reads_pending(&[source]) {
                        sched.flush_pending();
                    }
                    sched.ensure_open(*input, StepKind::Partial, len, |o| {
                        o.len.as_ref().is_none_or(|l| l == len)
                            && !o.prologue_writes.contains(&source)
                    });
                    sched.close_loop();
                    let plane = planes_used;
                    planes_used += 1;
                    let (input_ptr, result_ptr) = {
                        let slots = &sched.slots[&node];
                        (slots.a0.clone(), slots.o0.clone())
                    };
                    let o = sched.open.as_mut().expect("opened");
                    o.nodes.push(node);
                    let _ = writeln!(
                        o.passes,
                        "    m4_reduce_partial({tag}u, {dtype}u, {input_ptr}, reinterpret_cast<device uint*>(m4_planes + {plane}u * m4_plane_bytes), descriptors[@v{input}].len, m4_gtid, m4_gthreads, m4_simd_lane);"
                    );
                    sched.flush_open();
                    sched.pending_nodes.push(node);
                    sched.pending_finals.push(PendingFinal {
                        tag: *tag,
                        dtype: *dtype,
                        input: *input,
                        result: *result,
                        plane,
                        input_ptr,
                        result_ptr,
                    });
                } else {
                    sched.flush_pending();
                    let _ = writeln!(sched.cases, "  case {}u: {{", sched.steps.len());
                    sched.cases.push_str(two_level);
                    sched.cases.push_str("    return;\n  }\n");
                    sched.push_step(
                        streamed_step(*input, StepKind::Reduce),
                        vec![node],
                        Vec::new(),
                    );
                }
            }
            Plan::Select {
                node,
                mode,
                a0,
                a1,
                o0,
                input,
            } => {
                sched.flush_pending();
                let q = select_used;
                select_used += 1;
                let base = format!("temporary + {}u", q * SELECT_BYTES);
                let d0 = format!("descriptors[lane_params[@p{node}].a0]");
                let d1 = format!("descriptors[lane_params[@p{node}].a1]");
                let mut case = |text: String, kind: StepKind| {
                    let _ = writeln!(sched.cases, "  case {}u: {{", sched.steps.len());
                    sched.cases.push_str(&text);
                    sched.cases.push_str("    return;\n  }\n");
                    sched.push_step(streamed_step(*input, kind), vec![*node], Vec::new());
                };
                // A radix select of the cut: four passes over the row, 8 bits
                // of the descending key each, whatever the nucleus's size
                // (the runtime's m4_sel_*); then every token's mask, and the
                // cut key's ties in index order where only some are taken.
                case(
                    format!(
                        "    m4_sel_init({base}, {o0}, {d0}, {d1}, {a1}, {mode}u, m4_gtid, m4_gthreads, status, lane_params[@p{node}]);\n"
                    ),
                    StepKind::Wide,
                );
                for pass in 0..4u32 {
                    case(
                        format!(
                            "    m4_sel_hist_pass({base}, {a0}, {d0}, {pass}u, m4_gtid, m4_gthreads, m3_tid, m3_threads, m4_sel_tg_hist);\n"
                        ),
                        StepKind::Wide,
                    );
                    case(
                        format!(
                            "    if (m4_group.x != 0) return;\n    m4_sel_pick({base}, {d0}, {mode}u, {pass}u, m3_tid, m3_threads);\n"
                        ),
                        StepKind::Single,
                    );
                }
                case(
                    format!("    m4_sel_mark({base}, {a0}, {o0}, {d0}, m4_gtid, m4_gthreads);\n"),
                    StepKind::Wide,
                );
                case(
                    format!(
                        "    if (m4_group.x != 0) return;\n    m4_sel_ties({base}, {a0}, {o0}, {d0}, m3_tid, m3_threads, m4_sel_scan);\n"
                    ),
                    StepKind::Single,
                );
            }
            Plan::Scatter {
                copy,
                rmw,
                base_len,
                result,
            } => {
                sched.ensure_open(*result, StepKind::Wide, base_len, |o| {
                    o.len.as_ref().is_none_or(|l| l == base_len)
                });
                sched.close_loop();
                let o = sched.open.as_mut().expect("opened");
                o.passes.push_str(copy);
                o.writes.insert(*result);
                o.nodes.push(node);
                sched.flush_open();
                let _ = writeln!(sched.cases, "  case {}u: {{", sched.steps.len());
                sched.cases.push_str(rmw);
                sched.cases.push_str("    return;\n  }\n");
                sched.push_step(
                    streamed_step(*result, StepKind::Single),
                    vec![node],
                    Vec::new(),
                );
            }
            Plan::Single(text) => {
                sched.flush_pending();
                let _ = writeln!(sched.cases, "  case {}u: {{", sched.steps.len());
                sched.cases.push_str(text);
                sched.cases.push_str("    return;\n  }\n");
                sched.push_step(streamed_step(0, StepKind::Single), vec![node], Vec::new());
            }
            Plan::Argmax { text, input } => {
                sched.flush_pending();
                let _ = writeln!(sched.cases, "  case {}u: {{", sched.steps.len());
                sched.cases.push_str(text);
                sched.cases.push_str("    return;\n  }\n");
                sched.push_step(
                    streamed_step(*input, StepKind::Argmax),
                    vec![node],
                    Vec::new(),
                );
            }
        }
    }
    sched.flush_pending();
    // A region all of whose nodes are read where they lie dispatches one
    // empty step, which stands for them.
    if !owned.is_empty() && sched.step_nodes.is_empty() {
        let _ = writeln!(sched.cases, "  case {}u: {{", sched.steps.len());
        sched.cases.push_str("    return;\n  }\n");
        sched.push_step(streamed_step(0, StepKind::Single), Vec::new(), Vec::new());
    }

    source.push_str("  switch (m4_step_index(step.index)) {\n");
    source.push_str(&sched.cases);
    source.push_str("  default: return;\n  }\n}\n");
    let mut table = sched.steps;
    // A chain's folded nodes are published in the step that stands for
    // them: the sum's for its centred row, the output pass's for the rest.
    let mut folded_in: Vec<Vec<u32>> = vec![Vec::new(); sched.step_nodes.len()];
    for chain in &log_softmax {
        // The output pass reads x and the max too: the centring and the
        // broadcast max hold them there, as in the sum's step.
        let mut into_out: Vec<usize> = chain.into_out.to_vec();
        into_out.extend([chain.into_sum[0], chain.into_sum[1]]);
        if let Some(added) = chain.added {
            into_out.extend([chain.out, added.broadcast]);
        }
        for (stand_in, folded) in [
            (chain.sum, chain.into_sum.to_vec()),
            (chain.planned_at(), into_out),
        ] {
            let stand_in = stand_in as u32;
            if let Some(step) = sched
                .step_nodes
                .iter()
                .position(|nodes| nodes.contains(&stand_in))
            {
                folded_in[step].extend(folded.iter().map(|&node| node as u32));
            }
        }
    }
    // A reader of a chain read where it lies stands for the chain: none of
    // it takes bytes, and what it reads is held through the reader's step.
    for (reader, _, chain) in &reading {
        let reader = u32::try_from(*reader).unwrap_or(u32::MAX);
        if let Some(step) = sched
            .step_nodes
            .iter()
            .position(|nodes| nodes.contains(&reader))
        {
            folded_in[step].extend(chain.iter().map(|&node| node as u32));
        }
    }
    // What this region computes of such a chain and reads nowhere in it,
    // its first step stands for.
    let stood_for: BTreeSet<u32> = folded_in.iter().flatten().copied().collect();
    let loose: Vec<u32> = owned
        .iter()
        .map(|&node| node as u32)
        .filter(|node| !stood_for.contains(node))
        .collect();
    if let Some(first) = folded_in.first_mut() {
        first.extend(loose);
    }
    for (step, nodes) in sched.step_nodes.iter().enumerate() {
        table.push((u32::try_from(step).unwrap_or(u32::MAX) << 8) | STEP_NODES);
        table.extend(nodes.iter().map(|&node| (node << 8) | STEP_NODE));
        table.extend(folded_in[step].iter().map(|&node| (node << 8) | STEP_FOLD));
        table.extend(
            sched.step_folds[step]
                .iter()
                .map(|&node| (node << 8) | STEP_FOLD),
        );
    }
    table.extend(
        region
            .nodes
            .iter()
            .map(|node| node.index())
            .filter(|&node| is_view_reshape(node))
            .map(|node| ((node as u32) << 8) | STEP_VIEW),
    );
    let in_place: BTreeSet<usize> = owned.iter().chain(&read_chain).copied().collect();
    table.extend(
        in_place
            .iter()
            .map(|&node| ((node as u32) << 8) | STEP_ROWS),
    );
    if !read_chain.is_empty() {
        let loads: Vec<usize> = reading
            .iter()
            .filter(|(reader, _, _)| {
                matches!(
                    ops[*reader].tag,
                    tags::REDUCE_SUM | tags::REDUCE_MAX | tags::REDUCE_MIN
                )
            })
            .filter_map(|(_, input, _)| rows.read_in_place(*input))
            .collect::<BTreeSet<usize>>()
            .into_iter()
            .collect();
        let at = source
            .find("kernel void ")
            .ok_or(EmitError::RegionNodesUnordered(RegionForm::GroupedFused))?;
        source.insert_str(at, &rows.functions(stage, &read_chain, &loads));
    }
    Ok(finish(source, table))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn streamed_every_case() {
        the_tree_has_the_levels_the_runtime_walks();
        a_step_round_trips();
        the_walks_with_state_stay_on_one_threadgroup();
        a_register_reads_as_a_memory_load_would();
    }

    fn the_tree_has_the_levels_the_runtime_walks() {
        assert_eq!(reduce_levels(0), 1);
        assert_eq!(reduce_levels(1), 1);
        assert_eq!(reduce_levels(32), 1);
        assert_eq!(reduce_levels(33), 2);
        assert_eq!(reduce_levels(1024), 2);
        assert_eq!(reduce_levels(1025), 3);
        assert_eq!(reduce_levels(248_320), 4);
    }

    fn a_step_round_trips() {
        let step = streamed_step(41, StepKind::Reduce);
        assert_eq!(step_value(step), 41);
        assert_eq!(step_kind(step), Some(StepKind::Reduce));
        assert_eq!(
            step_kind(streamed_step(3, StepKind::Partial)),
            Some(StepKind::Partial)
        );
        assert_eq!(step_kind(0xFF), None);
    }

    fn the_walks_with_state_stay_on_one_threadgroup() {
        assert_eq!(op_step_kind(tags::EXP, 0, false), StepKind::Wide);
        assert_eq!(op_step_kind(tags::CUMSUM, 0, false), StepKind::Single);
        assert_eq!(
            op_step_kind(tags::PIVOT_THRESHOLD, predicate_tags::CUMMASS_LE, false),
            StepKind::Single
        );
        assert_eq!(
            op_step_kind(tags::PIVOT_THRESHOLD, predicate_tags::PROB_GE, false),
            StepKind::Wide
        );
        assert_eq!(op_step_kind(tags::REDUCE_SUM, 0, false), StepKind::Reduce);
        assert_eq!(op_step_kind(tags::REDUCE_ARGMAX, 0, true), StepKind::Argmax);
        assert_eq!(
            op_step_kind(tags::REDUCE_ARGMAX, 0, false),
            StepKind::Single
        );
    }

    fn a_register_reads_as_a_memory_load_would() {
        assert_eq!(typed_from_bits(0, "r", 0), "as_type<float>(r)");
        assert_eq!(typed_from_bits(0, "r", 3), "(((r) != 0u) ? 1.0f : 0.0f)");
        assert_eq!(typed_from_bits(0, "r", 1), "float(int(r))");
    }
}

/// A row-wise log-softmax in a region's nodes:
/// `y = (x - b(max(x))) - b(log(sum(exp(x - b(max(x))))))`, `b` a
/// broadcast along the row, every value between `x` and `y` read only
/// inside the chain and staying in the region.
struct LogSoftmax {
    max: usize,
    sum: usize,
    out: usize,
    x: u32,
    m: u32,
    s: u32,
    /// The broadcast max, the centred row and its exponentials: the sum's
    /// level-0 load stands for them (published folded in its step).
    into_sum: [usize; 3],
    /// The log and its broadcast: the output pass stands for them.
    into_out: [usize; 2],
    /// Where the chain's only reader adds a row's value broadcast along
    /// the row (beam's scores): the output pass adds it, and the chain's
    /// own output and that broadcast are written by none.
    added: Option<Added>,
}

#[derive(Clone, Copy)]
struct Added {
    /// The add, whose value the output pass writes.
    node: usize,
    broadcast: usize,
    /// The broadcast's value, written by none: its descriptor maps an
    /// output element to `row`'s.
    spread: u32,
    /// The value broadcast.
    row: u32,
    /// The row's value is the add's left operand.
    left: bool,
}

impl LogSoftmax {
    /// The node the output pass is planned at.
    fn planned_at(&self) -> usize {
        self.added.map_or(self.out, |added| added.node)
    }
}

#[allow(clippy::too_many_arguments)]
fn match_log_softmax(
    nodes: &[usize],
    ops: &[OpView],
    bases: &[u32],
    alias: &AliasTable,
    consumers: &BTreeMap<u32, usize>,
    escapes: &BTreeSet<u32>,
    f32_value: impl Fn(u32) -> bool,
    key: impl Fn(u32) -> Vec<Dimension>,
) -> Vec<LogSoftmax> {
    let producer = |value: u32| -> Option<usize> {
        nodes
            .iter()
            .copied()
            .find(|&n| bases.get(n).is_some_and(|&b| alias.resolve(b) == value))
    };
    let op_of = |node: usize, tag: u8, arity: usize| -> Option<Vec<u32>> {
        let op = ops.get(node)?;
        (op.tag == tag && op.args.len() == arity && op.results == 1)
            .then(|| op.args.iter().map(|&a| alias.resolve(a)).collect())
    };
    let private = |value: u32, uses: usize| {
        consumers.get(&value).copied().unwrap_or(0) == uses && !escapes.contains(&value)
    };
    let mut found = Vec::new();
    for out in nodes.iter().copied() {
        let matched = (|| {
            let [c, bl] = op_of(out, tags::SUB, 2)?[..] else {
                return None;
            };
            let n_c = producer(c)?;
            let [x, bm] = op_of(n_c, tags::SUB, 2)?[..] else {
                return None;
            };
            let n_bm = producer(bm)?;
            let [m] = op_of(n_bm, tags::BROADCAST, 1)?[..] else {
                return None;
            };
            let n_max = producer(m)?;
            let [mx] = op_of(n_max, tags::REDUCE_MAX, 1)?[..] else {
                return None;
            };
            let n_bl = producer(bl)?;
            let [l] = op_of(n_bl, tags::BROADCAST, 1)?[..] else {
                return None;
            };
            let n_l = producer(l)?;
            let [s] = op_of(n_l, tags::LOG, 1)?[..] else {
                return None;
            };
            let n_s = producer(s)?;
            let [e] = op_of(n_s, tags::REDUCE_SUM, 1)?[..] else {
                return None;
            };
            let n_e = producer(e)?;
            let [ce] = op_of(n_e, tags::EXP, 1)?[..] else {
                return None;
            };
            let y = alias.resolve(*bases.get(out)?);
            let rows = key(x);
            let (_, row_key) = rows.split_last()?;
            // Rows of an f32 matrix; max and sum one a row.
            let row_wise = rows.len() > 1
                && [x, c, e, y].iter().all(|&v| f32_value(v) && key(v) == rows)
                && [m, s].iter().all(|&v| f32_value(v) && key(v) == row_key);
            (mx == x
                && ce == c
                && row_wise
                && private(m, 1)
                && private(bm, 1)
                && private(c, 2)
                && private(e, 1)
                && private(s, 1)
                && private(l, 1)
                && private(bl, 1))
            .then_some(LogSoftmax {
                max: n_max,
                sum: n_s,
                out,
                x,
                m,
                s,
                into_sum: [n_bm, n_c, n_e],
                into_out: [n_l, n_bl],
                added: None,
            })
        })()
        .map(|mut chain| {
            chain.added = (|| {
                let y = alias.resolve(*bases.get(out)?);
                if !private(y, 1) {
                    return None;
                }
                let node = nodes
                    .iter()
                    .copied()
                    .find(|&n| op_of(n, tags::ADD, 2).is_some_and(|args| args.contains(&y)))?;
                let args = op_of(node, tags::ADD, 2)?;
                let left = args[1] == y;
                let other = if left { args[0] } else { args[1] };
                let broadcast = producer(other)?;
                let [row] = op_of(broadcast, tags::BROADCAST, 1)?[..] else {
                    return None;
                };
                let sum_out = alias.resolve(*bases.get(node)?);
                // The added value is read through the broadcast's own index
                // map, so its rows need not be the chain's as written.
                (private(other, 1) && f32_value(row) && f32_value(sum_out)).then_some(Added {
                    node,
                    broadcast,
                    spread: other,
                    row,
                    left,
                })
            })();
            chain
        });
        found.extend(matched);
    }
    found
}
