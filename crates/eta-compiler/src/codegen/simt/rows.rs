//! Values read where they lie: a row-local chain over the readout plane
//! that no kernel writes.
//!
//! A scoring epilogue reads the logits only through row reductions, a
//! row's gather and a row's top-k of an elementwise function of them: a
//! log-softmax and what it scores, a rank among the row. Written out, each
//! link of the chain that another region reads is a `[rows, vocab]` plane
//! of the lane's scratch, so a long prompt's pass takes scratch a row's
//! vocabulary a row. None of those planes is needed: every reader takes one
//! element at a time, which it can compute from the logits where the
//! readout landed them, the per-row values the chain's broadcasts carry,
//! and single values.
//!
//! [`Rows::of`] finds the values a stage computes that way: a plane of f32
//! or bool values (two axes, its row static and more than one element) of a
//! row-parallel region, which that region's streams compute in registers,
//! that is the readout plane itself or an elementwise op or a broadcast of
//! such values, per-row and single values, every reader of which is
//! another such value, a stream's reduction along the row, a row's gather
//! or a select's top-k. No kernel writes one, so it takes no bytes; a
//! reader evaluates it at `(row, column)` through the lambdas of
//! [`Rows::lambdas`], each op computed by the stream's own formula
//! ([`super::stream::formula`]), so a value read where it lies equals the
//! one that would have been written. The values a chain reads in scratch
//! (its roots) are held through each launch that reads it
//! ([`Rows::holds`]).

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::Write as _;

use eta_ir::Dtype;
use eta_ir::op::tags;

use super::stream::{Streams, c_type, code, convert, formula, letter};
use crate::codegen::op_view::{OpView, reads_readout_plane, result_bases};
use crate::plan::{CompiledStage, Dimension, LibraryOp, Region, RegionKind, SymbolicType};

/// The values of a stage read where they lie, by the node computing each.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Rows {
    /// Each such value's node.
    producer: BTreeMap<u32, usize>,
}

impl Rows {
    /// No value read where it lies: every value written, as before.
    #[must_use]
    pub fn none() -> Self {
        Self::default()
    }

    /// The values `stage` reads where they lie (the module's rule).
    #[must_use]
    pub fn of(stage: &CompiledStage) -> Self {
        let ops: Vec<OpView> = OpView::of_all(&stage.normalized.ops);
        let bases = result_bases(&ops);
        let types = &stage.normalized.value_types;
        let regions = &stage.fused.regions;
        let mut home: BTreeMap<usize, usize> = BTreeMap::new();
        for (index, region) in regions.iter().enumerate() {
            for node in &region.nodes {
                home.insert(node.index(), index);
            }
        }
        // Each row-parallel region's row kinds and its streams' roles, where
        // its rows are narrowed to a block's row.
        let direct_topk = super::fused::analyze_direct_topk(stage);
        let mut shapes: BTreeMap<usize, Shape> = BTreeMap::new();
        for (index, region) in regions.iter().enumerate() {
            if region.kind != RegionKind::Generated
                || super::validate::validate_generated_region(stage, region).is_err()
                || super::fused::row_geometry(stage, region).is_none()
            {
                continue;
            }
            let Some(kinds) = super::fused::stream_rows(stage, region) else {
                continue;
            };
            let direct = super::fused::analyze_direct_argmax(stage, region, &bases);
            shapes.insert(
                index,
                Shape {
                    claimed: direct.claimed(),
                    skipped: direct.skipped,
                    kinds,
                },
            );
        }
        let streams_of = |index: usize| -> Option<Streams<'_>> {
            let shape = shapes.get(&index)?;
            Some(Streams::new(
                stage,
                &regions[index],
                &ops,
                &bases,
                &shape.kinds,
                &shape.claimed,
                &shape.skipped,
                &direct_topk,
            ))
        };
        let streams: BTreeMap<usize, Streams<'_>> = shapes
            .keys()
            .filter_map(|&index| Some((index, streams_of(index)?)))
            .collect();
        let sunk: BTreeSet<u32> = regions
            .iter()
            .flat_map(|region| region.sinks.iter().map(|sink| sink.value))
            .collect();
        let mut readers: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
        for (node, op) in ops.iter().enumerate() {
            for value in op.reads() {
                readers.entry(value).or_default().push(node);
            }
        }
        let kind = |node: usize, value: u32| -> Option<u8> {
            let shape = shapes.get(home.get(&node)?)?;
            shape.kinds.get(value as usize).copied()
        };
        let mut nodes: BTreeSet<usize> = (0..ops.len())
            .filter(|&node| {
                let value = bases[node];
                let Some(streams) = home.get(&node).and_then(|index| streams.get(index)) else {
                    return false;
                };
                kind(node, value) == Some(1)
                    && !sunk.contains(&value)
                    && computes_in_place(stage, &ops[node], value, types)
                    && streams.computes_in_registers(node)
            })
            .collect();
        // The values those nodes read that some kernel writes plainly: what
        // a chain may read in scratch.
        let written: BTreeSet<u32> = nodes
            .iter()
            .flat_map(|&node| ops[node].reads())
            .filter(|&value| root_written(stage, &ops, &bases, &home, value))
            .collect();
        // A value stays read where it lies while every reader of it takes it
        // so and every value it reads is one, a written per-row value or a
        // written single one: drop the rest until none is dropped.
        loop {
            let produced: BTreeSet<u32> = nodes.iter().map(|&node| bases[node]).collect();
            let dropped: Vec<usize> = nodes
                .iter()
                .copied()
                .filter(|&node| {
                    let value = bases[node];
                    let reads_another = ops[node].reads().any(|arg| {
                        !produced.contains(&arg)
                            && (plane_of(&types[arg as usize]).is_some() || !written.contains(&arg))
                    });
                    let a_reader_writes = readers.get(&value).is_some_and(|readers| {
                        readers.iter().any(|&reader| {
                            !nodes.contains(&reader)
                                && !takes(stage, &ops, &home, &streams, &kind, reader, value)
                        })
                    });
                    reads_another || a_reader_writes
                })
                .collect();
            if dropped.is_empty() {
                break;
            }
            for node in dropped {
                nodes.remove(&node);
            }
        }
        // A value no reader takes saves nothing read where it lies.
        let producer = nodes
            .iter()
            .copied()
            .filter(|&node| readers.get(&bases[node]).is_some_and(|r| !r.is_empty()))
            .map(|node| (bases[node], node))
            .collect();
        Self { producer }
    }

    /// The node computing `value` where it is read, if it is one.
    #[must_use]
    pub fn read_in_place(&self, value: u32) -> Option<usize> {
        self.producer.get(&value).copied()
    }

    /// The nodes evaluating `value` at an element takes: its own and every
    /// such node it reads, in node order (each after those it reads).
    #[must_use]
    pub fn chain(&self, stage: &CompiledStage, value: u32) -> Vec<usize> {
        let ops: Vec<OpView> = OpView::of_all(&stage.normalized.ops);
        let mut chain = BTreeSet::new();
        let mut open: Vec<u32> = alloc::vec![value];
        while let Some(value) = open.pop() {
            let Some(node) = self.read_in_place(value) else {
                continue;
            };
            if chain.insert(node) {
                open.extend(ops[node].reads());
            }
        }
        chain.into_iter().collect()
    }

    /// The values `chain`'s nodes read in scratch: the per-row and single
    /// values its broadcasts and ops take.
    #[must_use]
    pub fn roots(&self, stage: &CompiledStage, chain: &[usize]) -> Vec<u32> {
        let ops: Vec<OpView> = OpView::of_all(&stage.normalized.ops);
        let roots: BTreeSet<u32> = chain
            .iter()
            .flat_map(|&node| ops[node].reads())
            .filter(|&value| self.read_in_place(value).is_none())
            .collect();
        roots.into_iter().collect()
    }

    /// The values read where they lie that `region`'s nodes read.
    #[must_use]
    pub fn read_by(&self, stage: &CompiledStage, region: &Region) -> Vec<u32> {
        let ops: Vec<OpView> = OpView::of_all(&stage.normalized.ops);
        let read: BTreeSet<u32> = region
            .nodes
            .iter()
            .flat_map(|node| ops[node.index()].reads())
            .filter(|&value| self.read_in_place(value).is_some())
            .collect();
        read.into_iter().collect()
    }

    /// What `region`'s kernel reads in scratch past its inputs to evaluate
    /// the values it reads where they lie: their chains' roots, held
    /// through its launch.
    #[must_use]
    pub fn holds(&self, stage: &CompiledStage, region: &Region) -> Vec<u32> {
        let mut holds = BTreeSet::new();
        for value in self.read_by(stage, region) {
            holds.extend(self.roots(stage, &self.chain(stage, value)));
        }
        holds.into_iter().collect()
    }

    /// The lambdas evaluating `values` (each one read where it lies) at
    /// `(row, column)` of its plane, `ptir_r{node}`, each before those that
    /// call it, with the readout planes' places they read. A kernel's text
    /// right after its lane's tables are staged.
    #[must_use]
    pub fn lambdas(&self, stage: &CompiledStage, values: &BTreeSet<u32>) -> String {
        let ops: Vec<OpView> = OpView::of_all(&stage.normalized.ops);
        let bases = result_bases(&ops);
        let types = &stage.normalized.value_types;
        let dtype = |value: u32| types[value as usize].dtype;
        let chain: BTreeSet<usize> = values
            .iter()
            .flat_map(|&value| self.chain(stage, value))
            .collect();
        let pitch = super::fused::output_pitch(stage);
        let mut text = String::new();
        for node in chain {
            let op = &ops[node];
            let value = bases[node];
            let own = dtype(value);
            if op.tag == tags::OUTPUT {
                // The readout plane where it landed, as a stream reads the
                // output's row (`intrinsic_read`), at the plane's row.
                let width = plane_of(&types[value as usize]).map_or(0, |(_, width)| width);
                let _ = writeln!(
                    text,
                    "  const m1_u32 ptir_ri{node} = dispatch_lane * {pitch}u + params[{node}u].intr;"
                );
                let _ = writeln!(
                    text,
                    "  const m1_u8* ptir_rb{node} = reinterpret_cast<const m1_u8*>(intrinsic_bases[ptir_ri{node}]);"
                );
                let _ = writeln!(
                    text,
                    "  const m1_u32 ptir_rs{node} = intrinsic_strides[ptir_ri{node}] == 0u ? {width}u : intrinsic_strides[ptir_ri{node}];"
                );
                let _ = writeln!(
                    text,
                    "  const m1_u64 ptir_rf{node} = (m1_u64)intrinsic_offsets[ptir_ri{node}] + (m1_u64)params[{node}u].imm2;"
                );
                let _ = writeln!(
                    text,
                    "  auto ptir_r{node} = [&](m1_u32 row, m1_u32 col) -> float {{ return m1_intrinsic_row_load(ptir_rb{node}, ptir_rf{node} + row, col, ptir_rs{node}, intrinsic_modes[ptir_ri{node}], intrinsic_rows[ptir_ri{node}]); }};"
                );
                continue;
            }
            let mut read = |arg: u32, want: Dtype| -> String {
                if let Some(from) = self.read_in_place(arg) {
                    return convert(&format!("ptir_r{from}(row, col)"), dtype(arg), want);
                }
                // A per-row value along its plane's row, or a single one.
                let at = match per_row(types, arg, value) {
                    Some(Along::Row) => "row",
                    _ => "0u",
                };
                format!(
                    "m1_load_{}(scratch + offsets[{arg}], {at}, {}u)",
                    letter(want),
                    code(dtype(arg))
                )
            };
            let expr = formula(op, own, &|v| dtype(v), &mut read);
            let _ = writeln!(
                text,
                "  auto ptir_r{node} = [&](m1_u32 row, m1_u32 col) -> {} {{ return {expr}; }};",
                c_type(own)
            );
        }
        text
    }
}

/// What a row-parallel region's streams are built over: its values' row
/// kinds, and the argmaxes its kernel scans in place.
struct Shape {
    kinds: Vec<u8>,
    claimed: Vec<u16>,
    skipped: Vec<u8>,
}

/// Whether node `reader` takes `value` where it lies.
fn takes(
    stage: &CompiledStage,
    ops: &[OpView],
    home: &BTreeMap<usize, usize>,
    streams: &BTreeMap<usize, Streams<'_>>,
    kind: &dyn Fn(usize, u32) -> Option<u8>,
    reader: usize,
    value: u32,
) -> bool {
    let op = &ops[reader];
    let first = op.args.first() == Some(&value);
    let only_first = first && op.args.iter().skip(1).all(|&arg| arg != value);
    let types = &stage.normalized.value_types;
    let Some(&index) = home.get(&reader) else {
        return false;
    };
    match op.tag {
        // A stream's reduction along the row, which reads its operand as a
        // stream reads it.
        tags::REDUCE_SUM | tags::REDUCE_MAX | tags::REDUCE_MIN => {
            first
                && streams
                    .get(&index)
                    .is_some_and(|s| s.reduces_in_stream(reader))
        }
        // A row's gather in a row-parallel region: one element of the
        // block's row, at the row's index.
        tags::GATHER_ROW => {
            let base = result_bases(ops)[reader];
            only_first
                && streams.contains_key(&index)
                && types[value as usize].dtype == Dtype::F32
                && kind(reader, value) == Some(1)
                && op
                    .args
                    .get(1)
                    .is_some_and(|&at| kind(reader, at) == Some(2))
                && kind(reader, base) == Some(2)
        }
        // A select's top-k of the row.
        tags::TOP_K => {
            let region = &stage.fused.regions[index];
            first
                && region.kind == RegionKind::Library(LibraryOp::TopK)
                && super::order::is_order_region(stage, region)
                && types[value as usize].dtype == Dtype::F32
                && (1..=super::order::TOP_K_SELECT_MAX).contains(&op.imm)
        }
        _ => false,
    }
}

/// Whether `root`, a value a chain reads in scratch, is one some kernel
/// writes plainly: not a view (whose bytes a region may take as its
/// source's), produced by a node of a generated region.
fn root_written(
    stage: &CompiledStage,
    ops: &[OpView],
    bases: &[u32],
    home: &BTreeMap<usize, usize>,
    root: u32,
) -> bool {
    let Some(node) = (0..ops.len()).find(|&node| {
        let base = bases[node];
        root >= base && root < base + ops[node].results
    }) else {
        return false;
    };
    ops[node].tag != tags::RESHAPE
        && home
            .get(&node)
            .is_some_and(|&index| stage.fused.regions[index].kind == RegionKind::Generated)
        && !super::stream::spent_values_with(
            stage,
            &stage.fused.regions[home[&node]],
            &Rows::none(),
        )
        .contains(&root)
}

/// Where a broadcast's source, or an op's operand, lies along the row of
/// the plane `result`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Along {
    /// One value a row.
    Row,
    /// One value for every row.
    One,
}

/// How `source` lies along the `[rows, width]` plane `result`, where it is
/// a row's value or one: its dims, padded to two with trailing ones as a
/// broadcast aligns them, `[rows, 1]` or `[1, 1]`.
fn per_row(types: &[SymbolicType], source: u32, result: u32) -> Option<Along> {
    let source = types.get(source as usize)?;
    let (rows, _) = plane_of(types.get(result as usize)?)?;
    let one = Dimension::Static(1);
    let dims: Vec<Dimension> = match source.dims.len() {
        0 => alloc::vec![one, one],
        1 => alloc::vec![source.dims[0], one],
        2 => source.dims.clone(),
        _ => return None,
    };
    match (dims[0], dims[1]) {
        (first, last) if last == one && first == one => Some(Along::One),
        (first, last) if last == one && same_rows(first, rows) => Some(Along::Row),
        _ => None,
    }
}

/// A value's rows and the elements of a row, where it is a plane of rows
/// more than one element wide.
fn plane_of(ty: &SymbolicType) -> Option<(Dimension, u32)> {
    match ty.dims[..] {
        [rows, Dimension::Static(width)] if width > 1 => Some((rows, width)),
        _ => None,
    }
}

/// Whether two row counts are one: equal, or one of them the bind's.
fn same_rows(a: Dimension, b: Dimension) -> bool {
    a == b || matches!(a, Dimension::Symbolic(_)) || matches!(b, Dimension::Symbolic(_))
}

/// Whether `value` holds one element.
fn single(types: &[SymbolicType], value: u32) -> bool {
    types.get(value as usize).is_some_and(|ty| {
        ty.dims
            .iter()
            .all(|&dimension| dimension == Dimension::Static(1))
    })
}

/// Whether `op`, its result `value`, can be computed where it is read: a
/// plane of f32 or bool, the readout plane or an elementwise op or a
/// broadcast the stream computes, over planes of its own shape, per-row
/// values (a broadcast's) and single values.
fn computes_in_place(
    stage: &CompiledStage,
    op: &OpView,
    value: u32,
    types: &[SymbolicType],
) -> bool {
    let Some(ty) = types.get(value as usize) else {
        return false;
    };
    let Some(plane) = plane_of(ty) else {
        return false;
    };
    if op.results != 1 || !matches!(ty.dtype, Dtype::F32 | Dtype::Bool) {
        return false;
    }
    let same_plane = |arg: u32| {
        types
            .get(arg as usize)
            .and_then(plane_of)
            .is_some_and(|(rows, width)| width == plane.1 && same_rows(rows, plane.0))
    };
    let operands_fit = || {
        op.args
            .iter()
            .all(|&arg| same_plane(arg) || single(types, arg))
    };
    match op.tag {
        tags::OUTPUT => ty.dtype == Dtype::F32 && reads_readout_plane(stage, op, value),
        tags::EXP
        | tags::LOG
        | tags::RECIP
        | tags::SIN
        | tags::COS
        | tags::SQRT
        | tags::RSQRT
        | tags::NEG
        | tags::ABS
        | tags::SIGN
        | tags::CAST
        | tags::ADD
        | tags::SUB
        | tags::MUL
        | tags::DIV
        | tags::MAX_ELEM
        | tags::MIN_ELEM
        | tags::REM
        | tags::GT
        | tags::GE
        | tags::EQ
        | tags::NE
        | tags::LT
        | tags::LE
        | tags::AND
        | tags::OR
        | tags::NOT
        | tags::SELECT => operands_fit(),
        tags::BROADCAST => op
            .args
            .first()
            .is_some_and(|&source| per_row(types, source, value).is_some()),
        _ => false,
    }
}
