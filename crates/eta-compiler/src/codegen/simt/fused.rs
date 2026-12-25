use crate::codegen::error::{EmitError, EmitterKind, ValueLayoutSite};
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;
use core::fmt::Write as _;
use eta_ir::Dtype;
use eta_ir::op::{Op, tags};

use crate::plan::{CompiledStage, Dimension, LANE_TABLE_ABI_VERSION, Region};

use crate::codegen::op_view::{OpView, output_slot, reads_readout_plane, result_bases};
use crate::codegen::slots::Slots;

use super::runtime::{Dialect, runtime_source};
use super::singleton::valid_identifier;
use super::validate::validate_generated_region;

pub(super) const PROLOGUE: &str = include_str!("../../../runtime/cuda/fused_block0.cuh");
pub(super) const SIGNATURE: &str = include_str!("../../../runtime/cuda/fused_block1.cuh");
pub(super) const PREAMBLE: &str = include_str!("../../../runtime/cuda/fused_block2.cuh");
/// The helpers a region whose rows split across blocks streams with.
const SPLIT_ROW: &str = include_str!("../../../runtime/cuda/split_row.cuh");

pub(crate) fn output_pitch(stage: &CompiledStage) -> u32 {
    eta_ir::op::output_pitch(&stage.normalized.ops)
}

fn parallel_elementwise(tag: u8) -> bool {
    matches!(
        tag,
        tags::EXP
            | tags::LOG
            | tags::NEG
            | tags::RECIP
            | tags::SIN
            | tags::COS
            | tags::SQRT
            | tags::RSQRT
            | tags::ABS
            | tags::SIGN
            | tags::CAST
            | tags::ADD
            | tags::SUB
            | tags::MUL
            | tags::DIV
            | tags::MAX_ELEM
            | tags::MIN_ELEM
            | tags::GT
            | tags::GE
            | tags::EQ
            | tags::NE
            | tags::LT
            | tags::LE
            | tags::AND
            | tags::OR
            | tags::NOT
            | tags::REM
            | tags::SELECT
            | tags::IOTA
            | tags::MASK_APPLY_PACKED
            | tags::CAUSAL_MASK
            | tags::SLIDING_WINDOW_MASK
            | tags::SINK_WINDOW_MASK
            | tags::RNG
            | tags::RNG_KEYED
    )
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct RowShape {
    fixed_rows: u64,
    row_extent: u32,
    width: u32,
}

fn row_shape(dims: &[Dimension]) -> Option<RowShape> {
    let mut shape = RowShape {
        fixed_rows: 1,
        row_extent: u32::MAX,
        width: 1,
    };
    if dims.len() >= 2 {
        for dimension in &dims[..dims.len() - 1] {
            match dimension {
                Dimension::Symbolic(role) => {
                    if shape.row_extent != u32::MAX {
                        return None;
                    }
                    shape.row_extent = *role as u32;
                }
                Dimension::Static(value) => {
                    if *value == 0 || shape.fixed_rows > u64::MAX / *value as u64 {
                        return None;
                    }
                    shape.fixed_rows *= *value as u64;
                }
            }
        }
    }
    if let Some(last) = dims.last() {
        let Dimension::Static(width) = last else {
            return None;
        };
        if *width == 0 {
            return None;
        }
        shape.width = *width;
    }
    Some(shape)
}

pub(crate) struct ArgmaxScan {
    pub(crate) intrinsic: Vec<u16>,
    pub(crate) skipped: Vec<u8>,
    pub(crate) source_value: Vec<u32>,
    pub(crate) requires_single_row: Vec<u8>,
    pub(crate) gumbel: Vec<Option<GumbelChain>>,
}

impl ArgmaxScan {
    /// The intrinsic each argmax reads directly, a plain scan's or a fused
    /// Gumbel draw's: the argmaxes the row streams must leave to this
    /// emitter. A Gumbel draw's operands are skipped, so a stream that took
    /// its argmax would scan a row nothing wrote, and answer index 0 every
    /// fire.
    pub(crate) fn claimed(&self) -> Vec<u16> {
        self.intrinsic
            .iter()
            .zip(&self.gumbel)
            .map(|(&intrinsic, gumbel)| gumbel.map_or(intrinsic, |chain| chain.intrinsic))
            .collect()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct GumbelChain {
    pub(crate) intrinsic: u16,
    pub(crate) state: u32,
    pub(crate) divisor: Option<u32>,
    pub(crate) noise: u32,
    /// Where the chain's values are bf16, each rounded once as its store
    /// would round it ([`GUMBEL_ROUND_LOGITS`] and its kin): the fused draw
    /// stores none of them and lands what the op-by-op chain lands.
    pub(crate) rounding: u32,
}

/// The logits are cast to bf16 before the draw.
pub(crate) const GUMBEL_ROUND_LOGITS: u32 = 1;
/// The scaled logits are bf16.
pub(crate) const GUMBEL_ROUND_SCALED: u32 = 2;
/// The perturbed row is bf16.
pub(crate) const GUMBEL_ROUND_PERTURBED: u32 = 4;
/// The divisor is a gumbel_argmax's scale: the draw multiplies by it.
pub(crate) const GUMBEL_SCALE: u32 = 8;

pub(crate) fn analyze_direct_argmax(
    stage: &CompiledStage,
    region: &Region,
    bases: &[u32],
) -> ArgmaxScan {
    let ops: Vec<OpView> = OpView::of_all(&stage.normalized.ops);
    let value_count = stage.normalized.value_types.len();
    let mut producers = vec![u32::MAX; value_count];
    let mut consumers: Vec<Vec<u32>> = vec![Vec::new(); value_count];
    for (node, op) in ops.iter().enumerate() {
        for result in 0..op.results {
            producers[(bases[node] + result) as usize] = node as u32;
        }
        for argument in op.reads() {
            consumers[argument as usize].push(node as u32);
        }
    }
    let mut analysis = ArgmaxScan {
        intrinsic: vec![u16::MAX; ops.len()],
        skipped: vec![0; ops.len()],
        source_value: vec![u32::MAX; ops.len()],
        requires_single_row: vec![0; ops.len()],
        gumbel: vec![None; ops.len()],
    };
    let single_consumer = |value: u32, consumer: u32| -> bool {
        (value as usize) < producers.len()
            && producers[value as usize] != u32::MAX
            && consumers[value as usize].len() == 1
            && consumers[value as usize][0] == consumer
    };
    let one_element = |value: u32| -> bool {
        stage
            .normalized
            .value_types
            .get(value as usize)
            .is_some_and(|ty| {
                ty.dims
                    .iter()
                    .all(|dim| matches!(dim, Dimension::Static(1)))
            })
    };

    for &node in &region.nodes {
        let node = node.index();
        let reduction = &ops[node];
        let draw = reduction.tag == tags::GUMBEL_ARGMAX;
        if !(reduction.tag == tags::REDUCE_ARGMAX || draw && reduction.args.len() == 4)
            || reduction.args.is_empty()
        {
            continue;
        }
        let mut value = reduction.args[0];
        let mut expected_consumer = node as u32;
        let mut chain: Vec<u32> = Vec::new();
        let mut gumbel: Option<(u32, Option<u32>, u32, u32)> = None;
        let bf16_value = |v: u32| stage.normalized.value_types[v as usize].dtype == Dtype::Bf16;
        // The draw's operands: the logits it perturbs, the value whose
        // descriptor gives its noise lanes' row, its rng state, the nodes it
        // takes in, the node that reads the logits, and the rounding so far.
        let mut operands: Option<(u32, u32, u32, Vec<u32>, u32, u32)> = None;
        // A draw's own divisor where it is not one: the fused draw's.
        let mut draw_divisor: Option<u32> = None;
        if draw {
            // A gumbel_argmax that keeps every lane, at a scale of one or one
            // it multiplies by: the fused draw's own form (its lanes are
            // f32, never rounded).
            let (logits, keep, divisor, state) = (
                reduction.args[0],
                reduction.args[1],
                reduction.args[2],
                reduction.args[3],
            );
            let constant = |v: u32, kept: &dyn Fn(&OpView) -> bool| {
                producers[v as usize] != u32::MAX && {
                    let op = &ops[producers[v as usize] as usize];
                    op.tag == tags::CONST && kept(op)
                }
            };
            let every_lane = constant(keep, &|op| {
                op.lit_dtype == eta_ir::types::wire_dtype(Dtype::Bool) && op.lit_bits != 0
            });
            let unit = constant(divisor, &|op| {
                op.lit_dtype == eta_ir::types::wire_dtype(Dtype::F32)
                    && op.lit_bits == 1.0f32.to_bits()
            });
            if every_lane && !unit && one_element(divisor) {
                draw_divisor = Some(divisor);
            }
            if every_lane && (unit || draw_divisor.is_some()) {
                // A constant the draw alone reads is taken in with it; a
                // divisor the fused draw reads keeps its bytes.
                let taken: &[u32] = if unit { &[keep, divisor] } else { &[keep] };
                let head = taken
                    .iter()
                    .copied()
                    .filter(|&v| {
                        single_consumer(v, node as u32)
                            && ops[producers[v as usize] as usize].tag == tags::CONST
                    })
                    .map(|v| producers[v as usize])
                    .collect();
                let rounding = if draw_divisor.is_some() {
                    GUMBEL_SCALE
                } else {
                    0
                };
                operands = Some((logits, logits, state, head, node as u32, rounding));
            }
        } else if single_consumer(value, node as u32)
            && ops[producers[value as usize] as usize].tag == tags::ADD
        {
            let add = producers[value as usize];
            let add_op = &ops[add as usize];
            if add_op.args.len() == 2 {
                let is_gumbel = |v: u32| {
                    single_consumer(v, add)
                        && ops[producers[v as usize] as usize].tag == tags::RNG_KEYED
                        && ops[producers[v as usize] as usize].kind == 1
                        && !ops[producers[v as usize] as usize].args.is_empty()
                };
                let (logits, noise) = if is_gumbel(add_op.args[1]) {
                    (add_op.args[0], Some(add_op.args[1]))
                } else if is_gumbel(add_op.args[0]) {
                    (add_op.args[1], Some(add_op.args[0]))
                } else {
                    (add_op.args[0], None)
                };
                if let Some(noise) = noise {
                    let rounding = if bf16_value(value) {
                        GUMBEL_ROUND_PERTURBED
                    } else {
                        0
                    };
                    let rng = producers[noise as usize];
                    let state = ops[rng as usize].args[0];
                    operands = Some((logits, noise, state, vec![add, rng], add, rounding));
                }
            }
        }
        if let Some((logits, noise, state, mut head, mut consumer, mut rounding)) = operands {
            let mut divisor = draw_divisor;
            let mut source = logits;
            if divisor.is_none() && single_consumer(logits, consumer) {
                let scale = producers[logits as usize];
                let scale_op = &ops[scale as usize];
                if scale_op.tag == tags::DIV
                    && scale_op.args.len() == 2
                    && one_element(scale_op.args[1])
                {
                    divisor = Some(scale_op.args[1]);
                    source = scale_op.args[0];
                    consumer = scale;
                    head.push(scale);
                    if bf16_value(logits) {
                        rounding |= GUMBEL_ROUND_SCALED;
                    }
                }
            }
            // The model's row cast to bf16 on its way in.
            if single_consumer(source, consumer) {
                let cast = producers[source as usize];
                let cast_op = &ops[cast as usize];
                if cast_op.tag == tags::CAST
                    && bf16_value(source)
                    && cast_op.args.len() == 1
                    && stage.normalized.value_types[cast_op.args[0] as usize].dtype == Dtype::F32
                {
                    rounding |= GUMBEL_ROUND_LOGITS;
                    head.push(cast);
                    consumer = cast;
                    source = cast_op.args[0];
                }
            }
            // A bf16 row nothing here casts is another op's: its own bytes,
            // which the fused draw does not read.
            let model_row = !bf16_value(source);
            if model_row && single_consumer(source, consumer) {
                gumbel = Some((state, divisor, noise, rounding));
                chain.extend(head);
                value = source;
                expected_consumer = consumer;
            }
        }
        // A draw the fused form does not take runs as its own op.
        if draw && gumbel.is_none() {
            continue;
        }
        while (value as usize) < producers.len()
            && producers[value as usize] != u32::MAX
            && consumers[value as usize].len() == 1
            && consumers[value as usize][0] == expected_consumer
        {
            let producer = producers[value as usize];
            let op = &ops[producer as usize];
            chain.push(producer);
            if op.tag == tags::RESHAPE && !op.args.is_empty() {
                expected_consumer = producer;
                value = op.args[0];
                continue;
            }
            if !reads_readout_plane(stage, op, bases[producer as usize]) {
                break;
            }
            let source_shape =
                row_shape(&stage.normalized.value_types[bases[producer as usize] as usize].dims);
            let reduction_shape =
                row_shape(&stage.normalized.value_types[reduction.args[0] as usize].dims);
            let exact_shape = source_shape.is_some() && reduction_shape == source_shape;
            let runtime_single_row = match (source_shape, reduction_shape) {
                (Some(source), Some(target)) => {
                    source.width == target.width
                        && source.fixed_rows == 1
                        && target.fixed_rows == 1
                        && source.row_extent != u32::MAX
                        && target.row_extent == u32::MAX
                }
                _ => false,
            };
            if let Some((state, divisor, noise, rounding)) = gumbel {
                if exact_shape || runtime_single_row {
                    analysis.gumbel[node] = Some(GumbelChain {
                        intrinsic: output_slot(stage, op),
                        state,
                        divisor,
                        noise,
                        rounding,
                    });
                    for &skipped in &chain {
                        analysis.skipped[skipped as usize] = 1;
                    }
                }
                break;
            }
            if exact_shape || runtime_single_row {
                analysis.intrinsic[node] = output_slot(stage, op);
                analysis.source_value[node] = bases[producer as usize];
                analysis.requires_single_row[node] = u8::from(runtime_single_row);
                for &skipped in &chain {
                    analysis.skipped[skipped as usize] = 1;
                }
            }
            break;
        }
    }
    analysis
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct TopKDirect {
    pub(crate) intrinsic: u16,
    pub(crate) node: u32,
    pub(crate) divisor: Option<u32>,
    /// The row is multiplied by `divisor` (a temperature's reciprocal), not
    /// divided.
    pub(crate) scales: bool,
}

pub(crate) fn analyze_direct_topk(stage: &CompiledStage) -> Vec<Option<TopKDirect>> {
    let ops: Vec<OpView> = OpView::of_all(&stage.normalized.ops);
    let index = crate::plan::StageIndex::of(&stage.normalized);
    (0..ops.len())
        .map(|node| {
            let direct = crate::plan::direct_topk(
                &stage.normalized,
                &index,
                crate::plan::NodeIndex(node as u32),
            )?;
            let producer = direct.intrinsic.index();
            Some(TopKDirect {
                intrinsic: output_slot(stage, &ops[producer]),
                node: producer as u32,
                divisor: direct.divisor,
                scales: direct.scales,
            })
        })
        .collect()
}

pub(crate) fn row_geometry(stage: &CompiledStage, region: &Region) -> Option<(u64, u32)> {
    region
        .row_value
        .and_then(|witness| stage.normalized.value_types.get(witness as usize))
        .and_then(|ty| crate::plan::value_rows(&ty.dims))
        .filter(|&(fixed, extent)| !(fixed == 1 && extent == u32::MAX))
}

/// Each value's row kind in a row-parallel region, as the planner views it
/// (`plan::row_views`): 1 a row, 2 an element, 0 whole.
pub(crate) fn row_kinds(stage: &CompiledStage, region: &Region, geometry: (u64, u32)) -> Vec<u8> {
    crate::plan::row_views(&stage.normalized, region, geometry)
        .into_iter()
        .map(|view| view as u8)
        .collect()
}

/// The narrowest row a single-row region streams: below it a value is a
/// small vector (an RNG state, a top-k list), not a row.
const SINGLE_ROW_WIDTH: u32 = 64;

/// Row kinds of a region that is one row — a decode lane's sampler, its
/// values vocabulary-wide rows and scalars: every value `[1, .., 1, W]` of a
/// wide static `W` is the row, every one-element value a scalar. `None` if
/// the region has no such row.
fn single_row_kinds(stage: &CompiledStage, region: &Region) -> Option<Vec<u8>> {
    if region.kind != crate::plan::RegionKind::Generated {
        return None;
    }
    // These index a value's leading axes, which a row's descriptor drops.
    let shaped: Vec<u32> = stage
        .normalized
        .ops
        .iter()
        .flat_map(|op| match *op {
            Op::Gather { src, .. } => vec![src],
            Op::ScatterAdd { base, .. } | Op::ScatterSet { base, .. } => vec![base],
            Op::Transpose(value) => vec![value],
            Op::MatMul(a, b) => vec![a, b],
            _ => Vec::new(),
        })
        .collect();
    let kinds: Vec<u8> = stage
        .normalized
        .value_types
        .iter()
        .enumerate()
        .map(|(value, ty)| {
            if ty.dims.len() > 1 && shaped.contains(&(value as u32)) {
                return 0;
            }
            let Some((last, leading)) = ty.dims.split_last() else {
                return 2;
            };
            let unit = |d: &Dimension| matches!(d, Dimension::Static(1));
            match last {
                Dimension::Static(width)
                    if *width >= SINGLE_ROW_WIDTH && leading.iter().all(unit) =>
                {
                    1
                }
                _ if ty.dims.iter().all(unit) => 2,
                _ => 0,
            }
        })
        .collect();
    kinds.contains(&1).then_some(kinds)
}

/// How a region's values sit in rows when it streams: the row geometry of a
/// row-parallel region, or one row for a single-row region.
pub(crate) fn stream_rows(stage: &CompiledStage, region: &Region) -> Option<Vec<u8>> {
    match row_geometry(stage, region) {
        Some(geometry) => Some(row_kinds(stage, region, geometry)),
        None => single_row_kinds(stage, region),
    }
}

/// Whether a region's kernel leaves `node` out: an operand of an argmax
/// that scans the model's row where it lies (`skipped`), so nothing writes
/// its result. A reshape among them is still met, the view or the copy it
/// is.
pub(super) fn left_out(skipped: &[u8], ops: &[OpView], node: usize) -> bool {
    skipped[node] != 0 && ops[node].tag != tags::RESHAPE
}

/// Whether `op` is a reshape `region`'s kernel copies nothing for: its
/// result (`base`) is its source's bytes, and the kernel reads them there.
pub(super) fn is_view(stage: &CompiledStage, region: &Region, op: &OpView, base: u32) -> bool {
    op.tag == tags::RESHAPE
        && !op.args.is_empty()
        && crate::codegen::alias::covers(&stage.normalized.value_types, op.args[0], base)
        && (!region.outputs.contains(&base) || output_view_read_in_place(stage, region, base))
}

/// Whether `base`, a view of a model output another region reads, is read
/// there in place (`stream::read_in_place_beyond`), so no bytes of it are
/// kept for that region.
pub(super) fn output_view_read_in_place(stage: &CompiledStage, region: &Region, base: u32) -> bool {
    !region.sinks.iter().any(|sink| sink.value == base)
        && super::stream::read_in_place_beyond(stage, region, base)
}

/// Whether `node` is an argmax `region`'s kernel scans from the model's
/// row, its operand's bytes in scratch unread.
pub(super) fn scans_model_row(direct: &ArgmaxScan, ops: &[OpView], node: usize) -> bool {
    matches!(ops[node].tag, tags::REDUCE_ARGMAX | tags::GUMBEL_ARGMAX)
        && (direct.gumbel[node].is_some() || direct.intrinsic[node] != u16::MAX)
}

/// Whether `op` (result `base`) is a reshape a single-row region copies,
/// whose result only later regions read: its blocks copy it a stretch each
/// (`ptir_split_copy`), none reading another's.
fn copies_apart(
    stage: &CompiledStage,
    region: &Region,
    ops: &[OpView],
    op: &OpView,
    base: u32,
) -> bool {
    op.tag == tags::RESHAPE
        && !op.args.is_empty()
        && row_geometry(stage, region).is_none()
        && !region
            .nodes
            .iter()
            .any(|node| ops[node.index()].reads().any(|arg| arg == base))
}

/// Whether `region`'s rows may each run across several blocks of their lane
/// (the launcher gives it its rows times a split, `rows_per_lane`): it
/// streams its rows, every stream split-safe ([`super::stream::Streams::split_safe`]:
/// maps, broadcasts, model-row reads and reductions of wide static rows),
/// and its other ops read and write no row (scalars a block computes alike
/// in every block: a take or read of a channel's cell among them, a copy of
/// the cell every block makes alike), none a put, an output, a random draw
/// or a scatter.
#[must_use]
pub fn splits_rows(stage: &CompiledStage, region: &Region) -> bool {
    if region.kind != crate::plan::RegionKind::Generated
        || validate_generated_region(stage, region).is_err()
    {
        return false;
    }
    let Some(kinds) = stream_rows(stage, region) else {
        return false;
    };
    let ops: Vec<OpView> = OpView::of_all(&stage.normalized.ops);
    let bases = result_bases(&ops);
    let direct = analyze_direct_argmax(stage, region, &bases);
    let claimed = direct.claimed();
    let skipped = direct.skipped;
    let direct_topk = analyze_direct_topk(stage);
    let streams = super::stream::Streams::new(
        stage,
        region,
        &ops,
        &bases,
        &kinds,
        &claimed,
        &skipped,
        &direct_topk,
    );
    let row = |value: u32| kinds.get(value as usize).copied() == Some(1);
    let mut streamed = false;
    let mut at = 0usize;
    while at < streams.order.len() {
        let node = streams.order[at];
        if left_out(&skipped, &ops, node) {
            at += 1;
            continue;
        }
        if let Some((covered, safe)) = streams.split_safe(at) {
            if !safe {
                return false;
            }
            streamed = true;
            at += covered;
            continue;
        }
        let op = &ops[node];
        let base = bases[node];
        at += 1;
        if is_view(stage, region, op, base) {
            continue;
        }
        if copies_apart(stage, region, &ops, op, base) {
            streamed = true;
            continue;
        }
        let touches_row =
            op.args.iter().any(|&arg| row(arg)) || (0..op.results).any(|result| row(base + result));
        if touches_row
            || matches!(
                op.tag,
                tags::CHAN_PUT
                    | tags::OUTPUT
                    | tags::RNG
                    | tags::RNG_KEYED
                    | tags::SCATTER_ADD
                    | tags::SCATTER_SET
            )
        {
            return false;
        }
    }
    streamed
}

/// The launches (phases) a region whose rows split runs in: one, and one
/// more past each stream that reduces or argmaxes (`emit_stream` begins a
/// phase there). 1 for a region whose rows do not split.
#[must_use]
pub fn split_phases(stage: &CompiledStage, region: &Region) -> u32 {
    if !splits_rows(stage, region) {
        return 1;
    }
    let Some(kinds) = stream_rows(stage, region) else {
        return 1;
    };
    let ops: Vec<OpView> = OpView::of_all(&stage.normalized.ops);
    let bases = result_bases(&ops);
    let direct = analyze_direct_argmax(stage, region, &bases);
    let claimed = direct.claimed();
    let skipped = direct.skipped;
    let direct_topk = analyze_direct_topk(stage);
    let mut streams = super::stream::Streams::new(
        stage,
        region,
        &ops,
        &bases,
        &kinds,
        &claimed,
        &skipped,
        &direct_topk,
    );
    streams.split = true;
    let mut phases = 1u32;
    let mut at = 0usize;
    while at < streams.order.len() {
        let node = streams.order[at];
        if left_out(&skipped, &ops, node) {
            at += 1;
            continue;
        }
        match streams.meets_after(at) {
            Some((covered, meets)) => {
                phases += u32::from(meets);
                at += covered;
            }
            None => at += 1,
        }
    }
    phases
}

pub fn emit_fused_region(
    dialect: Dialect,
    entry_name: &str,
    stage: &CompiledStage,
    region: &Region,
    rows: &super::rows::Rows,
) -> Result<String, EmitError> {
    if !valid_identifier(entry_name) {
        return Err(EmitError::EntryNameNotCIdentifier(EmitterKind::CudaFused));
    }
    validate_generated_region(stage, region)?;

    let ops: Vec<OpView> = OpView::of_all(&stage.normalized.ops);
    let bases = result_bases(&ops);
    let next_value: u32 = ops.iter().map(|op| op.results).sum();
    if next_value as usize != stage.normalized.value_types.len() {
        return Err(EmitError::NormalizedValueLayoutMismatch(
            ValueLayoutSite::CudaFusedStage,
        ));
    }

    let mut aliases = crate::codegen::alias::AliasTable::new();
    let direct = analyze_direct_argmax(stage, region, &bases);
    let claimed = direct.claimed();
    let skipped = direct.skipped;

    let split = splits_rows(stage, region);
    let mut source = runtime_source(dialect);
    let stream_kinds = stream_rows(stage, region);
    let row_parallel = stream_kinds.is_some();
    let row_kinds: Vec<u8> = stream_kinds.unwrap_or_default();
    // Each block narrows the values of its own row. A single-row region's
    // values already are its one row, at row 0: they keep the dims they
    // declare, which the ops that are not streams (a transpose, a gather
    // along axis 0) index by. The table of which values a block narrows is
    // read by value index, so it lies in constant memory: a kernel-local
    // array indexed at run time is placed in a thread's private memory,
    // which a HIP kernel asks the runtime to grow at its first launch.
    let row_count = row_kinds.len().max(1);
    if row_parallel {
        let narrowed = row_geometry(stage, region).is_some();
        let kinds: Vec<String> = row_kinds
            .iter()
            .map(|&k| format!("{}u", if narrowed { k } else { 0 }))
            .collect();
        let kinds = if kinds.is_empty() {
            "0u".to_string()
        } else {
            kinds.join(", ")
        };
        let _ = writeln!(
            source,
            "__constant__ m1_u8 ptir_rowkind[{row_count}u] = {{{kinds}}};"
        );
    }
    if split {
        // The helpers go before the entry the prologue's last line opens.
        let entry = PROLOGUE.rfind("extern \"C\"").unwrap_or(PROLOGUE.len());
        source.push_str(&PROLOGUE[..entry]);
        source.push_str(dialect.lane);
        source.push_str(super::sampler::LANE_ARENA);
        source.push_str(SPLIT_ROW);
        source.push_str(&PROLOGUE[entry..]);
    } else {
        source.push_str(PROLOGUE);
    }
    source.push_str(entry_name);
    source.push_str(SIGNATURE);
    let _ = write!(source, "{LANE_TABLE_ABI_VERSION}");
    source.push_str(PREAMBLE);
    emit_table_staging(&mut source, ops.len(), next_value as usize);

    if row_parallel {
        let count = row_count;
        let narrowed = row_geometry(stage, region).is_some();
        // A split row's block: its row, its part of the row's split, the
        // row's work (its first block's temporary area) and its meeting word.
        let row_index = if split { "ptir_row" } else { "lane_row" };
        if split {
            // (the value whose rows the launcher counts its blocks by)
            let rows = match region.row_value {
                Some(value) if narrowed => format!("descriptors[{value}u].rows"),
                _ => "1u".to_string(),
            };
            let _ = writeln!(source, "  const m1_u32 ptir_rows = {rows};");
            source.push_str(
                "  const m1_u32 ptir_split = ptir_rows != 0u && lane_blocks >= 2u * ptir_rows ? lane_blocks / ptir_rows : 1u;\n",
            );
            source.push_str("  const m1_u32 ptir_row = lane_row / ptir_split;\n");
            source.push_str("  const m1_u32 ptir_part = lane_row % ptir_split;\n");
            // The row's shared work, where a reduction keeps its partials.
            let reduces = region.nodes.iter().any(|node| {
                matches!(
                    ops[node.index()].tag,
                    tags::REDUCE_SUM | tags::REDUCE_MAX | tags::REDUCE_MIN
                )
            });
            if reduces {
                source.push_str(
                    "  m1_u8* ptir_row_work = scratch + temporary_offset + (m1_u64)ptir_row * temporary_stride;\n",
                );
            }
            source.push_str(
                "  m1_u32* ptir_meet_word = reinterpret_cast<m1_u32*>(lane_arenas + (m1_u64)dispatch_lane * M1_LANE_SPAN(1u)) + ptir_row;\n",
            );
        }
        let _ = writeln!(source, "  __shared__ M1ValueDesc ptir_rowdesc[{count}u];");
        let _ = writeln!(source, "  __shared__ m1_u64 ptir_rowshift[{count}u];");
        let _ = writeln!(
            source,
            "  for (m1_u32 v = threadIdx.x; v < value_count && v < {count}u; v += blockDim.x) {{"
        );
        source.push_str(
            "    M1ValueDesc d = descriptors[v];
",
        );
        source.push_str(
            "    m1_u64 shift = 0u;
",
        );
        source.push_str(
            "    const m1_u64 elem = m1_elem_bytes(d.dtype);
",
        );
        source.push_str(
            "    if (ptir_rowkind[v] == 1u) {
",
        );
        let _ = writeln!(
            source,
            "      shift = (m1_u64){row_index} * (m1_u64)d.last * elem;"
        );
        source.push_str(
            "      d.len = d.last; d.rows = 1u; d.rank = 1u; d.dims[0] = d.last;
",
        );
        let _ = writeln!(
            source,
            "      for (m1_u32 k = 1u; k < {}u; ++k) d.dims[k] = 0u;",
            eta_ir::types::MAX_RANK
        );
        source.push_str(
            "    } else if (ptir_rowkind[v] == 2u) {
",
        );
        let _ = writeln!(source, "      shift = (m1_u64){row_index} * elem;");
        source.push_str(
            "      d.len = 1u; d.rows = 1u; d.last = 1u; d.dims[0] = 1u;
",
        );
        source.push_str(
            "    }
",
        );
        source.push_str(
            "    ptir_rowdesc[v] = d;
",
        );
        source.push_str(
            "    ptir_rowshift[v] = shift;
",
        );
        source.push_str(
            "  }
",
        );
        source.push_str(
            "  __syncthreads();
",
        );
        source.push_str(
            "  descriptors = ptir_rowdesc;
",
        );
    }

    const TAIL: &str = "    __syncthreads();\n    if (status.state != 1u) {\n      if (threadIdx.x == 0u) *commit = 0u;\n      return;\n    }\n";
    let direct_topk = analyze_direct_topk(stage);
    // The values read where they lie this kernel evaluates: their lambdas
    // go here, once its streams have asked for them.
    let lambdas_at = source.len();
    let streams = row_parallel.then(|| {
        let mut streams = super::stream::Streams::new(
            stage,
            region,
            &ops,
            &bases,
            &row_kinds,
            &claimed,
            &skipped,
            &direct_topk,
        );
        streams.split = split;
        streams.rows = rows.clone();
        streams
    });

    let order: Vec<usize> = match &streams {
        Some(streams) => streams.order.clone(),
        None => region.nodes.iter().map(|n| n.index()).collect(),
    };
    let mut at = 0usize;
    while at < order.len() {
        let node = order[at];
        at += 1;
        let op = &ops[node];
        let base = bases[node];
        if left_out(&skipped, &ops, node) {
            continue;
        }
        if let Some(streams) = &streams {
            let mut pointer = |value: u32| {
                let value = aliases.resolve(value);
                format!("scratch + offsets[{value}] + ptir_rowshift[{value}]")
            };
            if let Some(covered) =
                super::stream::emit_stream(&mut source, streams, at - 1, &mut pointer, TAIL)
            {
                at += covered - 1;
                continue;
            }
            if op.tag == tags::OUTPUT && streams.intrinsic_unread(base) {
                continue;
            }
        }
        // A split row's op outside a stream runs in its region's current
        // phase (`emit_stream`'s count of the phases its meets begin).
        let chunk_at = source.len();
        let phase = streams.as_ref().filter(|_| split).map(|s| s.meets.get());
        if is_view(stage, region, op, base) {
            aliases.elide(base, op.args[0]);
            continue;
        }
        // A row's gather of a value read where it lies: the block's row's
        // element at the row's index, zero past the row.
        if let (tags::GATHER_ROW, Some(streams)) = (op.tag, &streams)
            && let Some(from) = rows.read_in_place(op.args[0])
        {
            streams.evaluated.borrow_mut().insert(op.args[0]);
            let at = aliases.resolve(op.args[1]);
            let width = stage.normalized.value_types[op.args[0] as usize]
                .dims
                .last()
                .and_then(|dim| match dim {
                    Dimension::Static(width) => Some(*width),
                    _ => None,
                })
                .expect("a value read where it lies has a static row (`rows::plane_of`)");
            let row = if split { "ptir_row" } else { "lane_row" };
            let _ = writeln!(
                source,
                "  {{\n    if (threadIdx.x == 0u) {{\n      const long long column = m1_load_index(scratch + offsets[{at}] + ptir_rowshift[{at}], 0u, descriptors[{at}u].dtype);\n      const bool valid = column >= 0 && (m1_u64)column < {width}u;\n      m1_store_f(scratch + offsets[{base}] + ptir_rowshift[{base}], 0u, valid ? ptir_r{from}({row}, (m1_u32)column) : 0.0f);\n    }}\n{TAIL}  }}"
            );
            guard_phase(&mut source, chunk_at, phase);
            continue;
        }
        if split && copies_apart(stage, region, &ops, op, base) {
            let from = aliases.resolve(op.args[0]);
            let _ = writeln!(
                source,
                "  {{\n    ptir_split_copy(scratch + offsets[{from}u], scratch + offsets[{base}u], descriptors[{base}u].len, descriptors[{base}u].dtype, ptir_part, ptir_split);\n{TAIL}  }}"
            );
            guard_phase(&mut source, chunk_at, phase);
            continue;
        }
        if matches!(op.tag, tags::SCATTER_ADD | tags::SCATTER_SET)
            && can_elide_scatter_base(stage, region, &ops, &bases, node, base)
        {
            aliases.elide(base, op.args[0]);
        }

        let resolve = |value: u32| {
            let value = aliases.resolve(value);
            if row_parallel {
                format!("scratch + offsets[{value}] + ptir_rowshift[{value}]")
            } else {
                format!("scratch + offsets[{value}]")
            }
        };
        let mut slots = Slots::of(op, base, resolve);
        let gumbel = direct.gumbel[node].map(|chain| GumbelSlots {
            intrinsic: chain.intrinsic,
            state: resolve(chain.state),
            state_desc: aliases.resolve(chain.state),
            divisor: chain.divisor.map(resolve),
            divisor_desc: chain.divisor.map(|d| aliases.resolve(d)),
            noise_desc: aliases.resolve(chain.noise),
            rounding: chain.rounding,
        });

        let state = (op.tag == tags::GUMBEL_ARGMAX)
            .then(|| op.args.get(3).map(|&v| (resolve(v), aliases.resolve(v))))
            .flatten();

        source.push_str("  {\n");
        let _ = writeln!(source, "    M1OpParams p = params[{node}u];");
        source.push_str("    p.rng_seed = 0u;\n");
        if matches!(op.tag, tags::RNG | tags::RNG_KEYED) {
            source.push_str("    p.imm3 = lane_row * descriptors[p.o0].len;\n");
        }

        if matches!(op.tag, tags::CHAN_TAKE | tags::CHAN_READ | tags::CHAN_PUT) {
            let _ = writeln!(
                source,
                "    const m1_u32 channel_index = lane.channel_slot_offset + {}u;",
                op.chan as u32
            );
            source.push_str("    const PtirLaneChannelSlot channel = channels[channel_index];\n");
            if op.tag == tags::CHAN_PUT {
                slots.o0 = "reinterpret_cast<m1_u8*>(channel.pending_cell)".to_string();
            } else {
                slots.a0 = "reinterpret_cast<const m1_u8*>(pending_flags[channel_index] != 0u ? \
                      channel.pending_cell : channel.committed_cell)"
                    .to_string();
            }
        } else if op.tag == tags::OUTPUT {
            let _ = writeln!(
                source,
                "    const m1_u32 intrinsic_index = dispatch_lane * {}u + p.intr;",
                output_pitch(stage)
            );
            source.push_str("    p.intrinsic_dtype = intrinsic_modes[intrinsic_index];\n");
            source.push_str("    p.imm = intrinsic_widths[intrinsic_index];\n");
            source.push_str("    p.intrinsic_row_stride = intrinsic_strides[intrinsic_index];\n");
            source.push_str("    p.intrinsic_row_offset = intrinsic_offsets[intrinsic_index];\n");
            source.push_str("    p.intrinsic_row_offset += lane_row;\n");
            source.push_str("    p.intrinsic_rows = intrinsic_rows[intrinsic_index];\n");
            slots.a0 =
                "reinterpret_cast<const m1_u8*>(intrinsic_bases[intrinsic_index])".to_string();
        }

        emit_body(
            &mut source,
            stage,
            op,
            node,
            &direct.intrinsic,
            &slots,
            gumbel.as_ref(),
            state,
            dialect.cut_mark,
        );

        source.push_str(TAIL);
        if op.tag == tags::CHAN_PUT {
            source.push_str("    if (threadIdx.x == 0u) pending_flags[channel_index] = 1u;\n");
            source.push_str("    __syncthreads();\n");
        }
        source.push_str("  }\n");
        guard_phase(&mut source, chunk_at, phase);
    }
    source.push_str("}\n");
    if let Some(streams) = &streams {
        let evaluated = streams.evaluated.borrow();
        if !evaluated.is_empty() {
            source.insert_str(lambdas_at, &rows.lambdas(stage, &evaluated));
        }
    }
    Ok(source)
}

/// Guards the chunk emitted at `at` (an op's block, `  {` on) to run only in
/// split phase `phase`, where the region's rows split.
fn guard_phase(source: &mut String, at: usize, phase: Option<u32>) {
    let Some(phase) = phase else { return };
    if source[at..].starts_with("  {") {
        source.insert_str(at + 2, &format!("if (ptir_phase == {phase}u) "));
    }
}

/// The most ops and values whose tables a region stages in shared memory:
/// 128 ops of params (11 KiB) and 256 values' descriptors and offsets
/// (10 KiB) at most.
const STAGED_OPS: usize = 128;
const STAGED_VALUES: usize = 256;

/// The region's op params, value descriptors and scratch offsets staged into
/// shared memory once, before the first op. Each op otherwise begins with a
/// chain of dependent global reads (its params, then the descriptors and
/// offsets they name) before it touches any data: about a microsecond an op,
/// which over a sampler's twenty-odd small ops was most of its time.
fn emit_table_staging(source: &mut String, ops: usize, values: usize) {
    if ops == 0 || values == 0 || ops > STAGED_OPS || values > STAGED_VALUES {
        return;
    }
    let _ = writeln!(source, "  __shared__ M1OpParams ptir_params[{ops}u];");
    let _ = writeln!(source, "  __shared__ M1ValueDesc ptir_descs[{values}u];");
    let _ = writeln!(source, "  __shared__ m1_u32 ptir_offsets[{values}u];");
    let _ = writeln!(
        source,
        "  for (m1_u32 i = threadIdx.x; i < {ops}u; i += blockDim.x) ptir_params[i] = params[i];"
    );
    let _ = writeln!(
        source,
        "  const bool ptir_staged = value_count == {values}u;"
    );
    source.push_str("  if (ptir_staged) {\n");
    let _ = writeln!(
        source,
        "    for (m1_u32 v = threadIdx.x; v < {values}u; v += blockDim.x) {{"
    );
    source.push_str("      ptir_descs[v] = descriptors[v];\n");
    source.push_str("      ptir_offsets[v] = offsets[v];\n");
    source.push_str("    }\n");
    source.push_str("  }\n");
    source.push_str("  __syncthreads();\n");
    source.push_str("  params = ptir_params;\n");
    source.push_str("  if (ptir_staged) {\n");
    source.push_str("    descriptors = ptir_descs;\n");
    source.push_str("    offsets = ptir_offsets;\n");
    source.push_str("  }\n");
}

struct GumbelSlots {
    intrinsic: u16,
    state: String,
    state_desc: u32,
    divisor: Option<String>,
    divisor_desc: Option<u32>,
    noise_desc: u32,
    rounding: u32,
}

#[allow(clippy::too_many_arguments)]
fn emit_body(
    source: &mut String,
    stage: &CompiledStage,
    op: &OpView,
    node: usize,
    direct_intrinsic: &[u16],
    slots: &Slots,
    gumbel: Option<&GumbelSlots>,
    state: Option<(String, u32)>,
    cut_mark: &str,
) {
    let Slots { a0, a1, a2, o0, o1 } = slots;
    let tag = op.tag;
    let fallback = |source: &mut String| {
        let _ = writeln!(
            source,
            "    if (threadIdx.x == 0u) ptir_m1_execute({tag}u, &status, descriptors, &p, {a0}, {a1}, {a2}, {o0}, {o1}, temporary);"
        );
    };

    if tag == tags::CONST {
        source.push_str("    const M1ValueDesc out = descriptors[p.o0];\n");
        source.push_str("    for (m1_u32 i = threadIdx.x; i < out.len; i += blockDim.x) {\n");
        let _ = writeln!(
            source,
            "      if (p.lit_dtype == 0u) m1_store_f({o0}, i, m1_bits_f32(p.lit_bits));"
        );
        let _ = writeln!(
            source,
            "      else if (p.lit_dtype == 1u) m1_store_i({o0}, i, m1_bits_i32(p.lit_bits));"
        );
        let _ = writeln!(
            source,
            "      else if (p.lit_dtype == 2u) m1_store_u({o0}, i, p.lit_bits);"
        );
        let _ = writeln!(source, "      else m1_store_b({o0}, i, p.lit_bits != 0u);");
        source.push_str("    }\n");
    } else if matches!(tag, tags::CHAN_TAKE | tags::CHAN_READ) {
        source.push_str("    const M1ValueDesc out = descriptors[p.o0];\n");
        let _ = writeln!(
            source,
            "    ptir_parallel_copy({a0}, {o0}, out.len, out.dtype);"
        );
    } else if tag == tags::CHAN_PUT {
        emit_chan_put(source, op, a0, o0);
    } else if tag == tags::OUTPUT {
        if op.dtype == eta_ir::types::wire_dtype(Dtype::I32) {
            fallback(source);
        } else {
            let _ = writeln!(
                source,
                "    ptir_parallel_intrinsic({a0}, {o0}, descriptors[p.o0], p);"
            );
        }
    } else if tag == tags::BROADCAST {
        let _ = writeln!(
            source,
            "    ptir_parallel_broadcast({a0}, {o0}, descriptors[p.a0], descriptors[p.o0]);"
        );
    } else if tag == tags::RESHAPE {
        source.push_str("    const M1ValueDesc out = descriptors[p.o0];\n");
        let _ = writeln!(
            source,
            "    ptir_parallel_copy({a0}, {o0}, out.len, out.dtype);"
        );
    } else if tag == tags::TRANSPOSE {
        let _ = writeln!(
            source,
            "    ptir_parallel_transpose(&status, {a0}, {o0}, descriptors[p.a0], descriptors[p.o0]);"
        );
    } else if matches!(tag, tags::REDUCE_SUM | tags::REDUCE_MAX | tags::REDUCE_MIN) {
        if eta_ir::types::is_float(stage.normalized.value_types[op.args[0] as usize].dtype) {
            let _ = writeln!(
                source,
                "    ptir_parallel_reduce_f32({tag}u, {a0}, {o0}, temporary, descriptors[p.a0]);"
            );
        } else {
            fallback(source);
        }
    } else if tag == tags::REDUCE_ARGMAX || (tag == tags::GUMBEL_ARGMAX && gumbel.is_some()) {
        if let Some(chain) = gumbel {
            let _ = writeln!(
                source,
                "    const m1_u32 gumbel_intrinsic_index = dispatch_lane * {}u + {}u;",
                output_pitch(stage),
                chain.intrinsic
            );
            source.push_str(
                "    ptir_fast_gumbel_argmax_intrinsic(
",
            );
            source.push_str(
                "        reinterpret_cast<const m1_u8*>(intrinsic_bases[gumbel_intrinsic_index]),
",
            );
            let _ = writeln!(source, "        {o0},");
            source.push_str(
                "        descriptors[p.a0],
",
            );
            source.push_str(
                "        intrinsic_modes[gumbel_intrinsic_index],
",
            );
            source.push_str(
                "        intrinsic_strides[gumbel_intrinsic_index],
",
            );
            source.push_str(
                "        intrinsic_offsets[gumbel_intrinsic_index] + lane_row,
",
            );
            source.push_str("        intrinsic_rows[gumbel_intrinsic_index],\n");
            let _ = writeln!(source, "        {},", chain.state);
            let _ = writeln!(source, "        descriptors[{}u],", chain.state_desc);
            match (&chain.divisor, chain.divisor_desc) {
                (Some(divisor), Some(desc)) => {
                    let _ = writeln!(source, "        {divisor},");
                    let _ = writeln!(source, "        descriptors[{desc}u],");
                }
                _ => {
                    source.push_str(
                        "        nullptr,
",
                    );
                    source.push_str(
                        "        descriptors[p.a0],
",
                    );
                }
            }
            let _ = writeln!(
                source,
                "        lane_row * descriptors[{}u].len,",
                chain.noise_desc
            );
            let _ = writeln!(source, "        {}u);", chain.rounding);
        } else if direct_intrinsic[node] != u16::MAX {
            let _ = writeln!(
                source,
                "    const m1_u32 direct_intrinsic_index = dispatch_lane * {}u + {}u;",
                output_pitch(stage),
                direct_intrinsic[node]
            );
            source.push_str("    ptir_fast_argmax_intrinsic(\n");
            source.push_str(
                "        reinterpret_cast<const m1_u8*>(intrinsic_bases[direct_intrinsic_index]),\n",
            );
            let _ = writeln!(source, "        {o0},");
            source.push_str("        descriptors[p.a0],\n");
            source.push_str("        intrinsic_modes[direct_intrinsic_index],\n");
            source.push_str("        intrinsic_strides[direct_intrinsic_index],\n");
            source.push_str("        intrinsic_offsets[direct_intrinsic_index] + lane_row,\n");
            source.push_str("        intrinsic_rows[direct_intrinsic_index]);\n");
        } else {
            let _ = writeln!(
                source,
                "    ptir_fast_argmax({a0}, {o0}, descriptors[p.a0]);"
            );
        }
    } else if tag == tags::GUMBEL_ARGMAX {
        // The fourth operand, the rng state, rides in `imm` (`OpParams`);
        // the noise lanes run on from this block's row.
        let (state, state_desc) = state.expect("a gumbel_argmax names its state");
        let _ = writeln!(
            source,
            "    ptir_gumbel_argmax({a0}, {a1}, {a2}, {state}, {o0}, descriptors[p.a0], descriptors[p.a1], descriptors[p.a2], descriptors[{state_desc}u], lane_row * descriptors[p.a0].len);"
        );
    } else if matches!(tag, tags::GATHER | tags::GATHER_ROW) {
        let _ = writeln!(
            source,
            "    ptir_parallel_gather({tag}u, {a0}, {a1}, {o0}, descriptors[p.a0], descriptors[p.a1], descriptors[p.o0]);"
        );
    } else if matches!(tag, tags::SCATTER_ADD | tags::SCATTER_SET) {
        if a0 != o0 {
            let _ = writeln!(
                source,
                "    ptir_parallel_copy({a0}, {o0}, descriptors[p.a0].len, descriptors[p.a0].dtype);"
            );
            source.push_str("    __syncthreads();\n");
        }
        let integer_add = tag == tags::SCATTER_ADD
            && matches!(
                stage.normalized.value_types[op.args[0] as usize].dtype,
                Dtype::I32 | Dtype::U32
            );
        if integer_add {
            let _ = writeln!(
                source,
                "    ptir_parallel_scatter_add_int({a1}, {a2}, {o0}, descriptors[p.a0], descriptors[p.a1], descriptors[p.a2]);"
            );
        } else {
            let _ = writeln!(
                source,
                "    if (threadIdx.x == 0u) ptir_scatter_updates({tag}u, {a1}, {a2}, {o0}, descriptors[p.a0], descriptors[p.a1], descriptors[p.a2]);"
            );
        }
    } else if tag == tags::PIVOT_THRESHOLD && op.pred_tag == 1 {
        source.push_str(cut_mark);
        let _ = writeln!(
            source,
            "    ptir_parallel_pivot_cummass({a0}, {a1}, {o0}, descriptors[p.a0], descriptors[p.a1]);"
        );
    } else if tag == tags::PIVOT_THRESHOLD {
        let _ = writeln!(
            source,
            "    ptir_parallel_pivot({a0}, {a1}, {o0}, descriptors[p.a0], descriptors[p.a1], p);"
        );
    } else if parallel_elementwise(tag) {
        let _ = writeln!(
            source,
            "    ptir_parallel_elementwise({tag}u, &status, descriptors, p, {a0}, {a1}, {a2}, {o0});"
        );
    } else {
        fallback(source);
    }
}

fn emit_chan_put(source: &mut String, op: &OpView, a0: &str, o0: &str) {
    let tag = op.tag;
    source.push_str("    const M1ValueDesc input = descriptors[p.a0];\n");
    source.push_str("    const m1_u32 logical_bytes = input.len * m1_elem_bytes(input.dtype);\n");
    source.push_str("    if (logical_bytes > p.sink_bytes) {\n");
    let _ = writeln!(
        source,
        "      if (threadIdx.x == 0u) m1_fault(&status, {tag}u);"
    );
    source.push_str("    } else {\n");
    let _ = writeln!(
        source,
        "      const bool sample_output = (lane.sample_output_channel_mask & (1ull << {}u)) != 0ull;",
        op.chan as u32
    );
    source.push_str(
        "      const m1_u8* committed = reinterpret_cast<const m1_u8*>(channel.committed_cell);\n",
    );
    source.push_str("      const m1_u32 element_bytes = m1_elem_bytes(input.dtype);\n");
    source.push_str("      m1_u32 elements_per_validity_row = 0u;\n");
    source.push_str("      if (lane.token_count != 0u) {\n");
    source.push_str(
        "        if (input.rows == lane.token_count) elements_per_validity_row = input.last;\n",
    );
    source.push_str(
        "        else if (input.len == lane.token_count) elements_per_validity_row = 1u;\n",
    );
    source.push_str("      }\n");
    source.push_str(
        "      if (lane_active && (lane_row_valid == nullptr || elements_per_validity_row == 0u) && logical_bytes == p.sink_bytes) {\n"
    );
    let _ = writeln!(
        source,
        "        ptir_parallel_copy({a0}, {o0}, input.len, input.dtype);"
    );
    source.push_str("      } else {\n");
    source.push_str(
        "      for (m1_u32 byte = threadIdx.x; byte < p.sink_bytes; byte += blockDim.x) {\n",
    );
    source.push_str("        if (byte >= logical_bytes) {\n");
    let _ = writeln!(source, "          {o0}[byte] = 0u;");
    source.push_str("          continue;\n");
    source.push_str("        }\n");
    source.push_str("        bool row_active = lane_active;\n");
    source
        .push_str("        if (lane_row_valid != nullptr && elements_per_validity_row != 0u) {\n");
    source.push_str("          const m1_u32 element = byte / element_bytes;\n");
    source.push_str("          const m1_u32 row = element / elements_per_validity_row;\n");
    source.push_str(
        "          if (row < lane.token_count) row_active = lane_row_valid[lane.row_valid_offset + row] != 0u;\n",
    );
    source.push_str("        }\n");
    let _ = writeln!(source, "        if (row_active) {o0}[byte] = ({a0})[byte];");
    let _ = writeln!(
        source,
        "        else if (sample_output) {o0}[byte] = 0xffu;"
    );
    let _ = writeln!(
        source,
        "        else if (committed != nullptr) {o0}[byte] = committed[byte];"
    );
    let _ = writeln!(
        source,
        "        else if (threadIdx.x == 0u) m1_fault(&status, {tag}u);"
    );
    source.push_str("      }\n");
    source.push_str("      }\n");
    source.push_str("    }\n");
}

pub(super) fn can_elide_scatter_base(
    stage: &CompiledStage,
    region: &Region,
    ops: &[OpView],
    bases: &[u32],
    node: usize,
    base: u32,
) -> bool {
    if region.kind != crate::plan::RegionKind::Generated || row_geometry(stage, region).is_some() {
        return false;
    }
    let op = &ops[node];
    if !matches!(op.tag, tags::SCATTER_ADD | tags::SCATTER_SET) || op.args.len() != 3 {
        return false;
    }
    let src = op.args[0];
    if src == op.args[1] || src == op.args[2] {
        return false;
    }
    if region.outputs.contains(&base)
        || region.outputs.contains(&src)
        || region.inputs.contains(&src)
        || region.sinks.iter().any(|s| s.value == src)
    {
        return false;
    }
    if !crate::codegen::alias::covers(&stage.normalized.value_types, src, base) {
        return false;
    }
    let produced_in_region = region.nodes.iter().any(|&n| {
        let idx = n.index();
        let b = bases[idx];
        src >= b && src < b + ops[idx].results
    });
    if !produced_in_region {
        return false;
    }
    ops.iter()
        .enumerate()
        .all(|(i, other)| i == node || !other.reads().any(|a| a == src))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codegen::layout::{HOST_SHARED, LANE_CHANNEL_SLOT, LANE_RECORD, LANE_TABLE_HEADER};

    #[test]
    fn cuda_runtime_lane_table_matches_layout() {
        for declared in HOST_SHARED {
            let expected = declared.emit_cuda();
            assert!(
                PROLOGUE.contains(&expected),
                "fused_block0.cuh has drifted from layout.rs for {}; expected:\n{expected}",
                declared.c_name
            );
        }
        for (declared, note) in [
            (LANE_TABLE_HEADER, "lane header ABI"),
            (LANE_RECORD, "lane record ABI"),
            (LANE_CHANNEL_SLOT, "lane channel ABI"),
        ] {
            let expected = declared.emit_cuda_size_assert(note);
            assert!(
                PROLOGUE.contains(&expected),
                "fused_block0.cuh size assert has drifted; expected:\n{expected}"
            );
        }
    }
}
