//! Values read where they lie: a row-local chain over a readout plane that
//! no step writes.
//!
//! A stage's epilogue often reads the logits only through row reductions,
//! a row's gather and a row's top-k of some elementwise function of them: a
//! log-softmax and what it scores, a rank among the row. Written out, each
//! link of that chain is a `[rows, vocab]` plane of the lane's scratch, so
//! the scratch grows by planes a row and a long prompt's scoring pass no
//! longer fits the segment it must lie in. None of those planes is needed:
//! every reader takes one element of the chain at a time, which it can
//! compute from the logits where the readout landed them, the per-row
//! values the chain's broadcasts carry, and constants.
//!
//! [`Rows::of`] finds the values a stage computes that way: a
//! two-dimensional f32 or bool value, its last axis the row (more than one
//! element), that is the readout plane itself or an elementwise op, a
//! broadcast or a view of such values and of stored ones, every reader of
//! which is another such value, a reduction along the row, a row's gather
//! or a row's top-k. No step writes one, and a reader evaluates it at
//! `(row, column)` through [`Rows::functions`], each op's element computed
//! as the streamed form's direct pass computes it ([`direct_wide`]), so a
//! value read where it lies equals the one that would have been written.
//! Each reader's step publishes the chain as folded (its results take no
//! bytes, and what it reads is held through that step) and as read where
//! it lies ([`super::streamed::STEP_ROWS`]): a stage none of whose regions
//! may take another form, since no other form computes such a value.

use alloc::collections::{BTreeMap, BTreeSet};
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::Write as _;

use eta_ir::Dtype;
use eta_ir::op::tags;

use super::streamed::{bits_of, direct_wide, msl_type, wire_dtype};
use crate::codegen::alias::AliasTable;
use crate::codegen::fault::FUSED_GEOMETRY_MISMATCH;
use crate::codegen::op_view::{OpView, reads_readout_plane, result_bases};
use crate::codegen::slots::Slots;
use crate::plan::{CompiledStage, Dimension, LibraryOp, RegionKind, SymbolicType};

/// The values of a stage read where they lie, by the node computing each.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Rows {
    /// The nodes whose (one) result no step writes.
    nodes: BTreeSet<usize>,
    /// The node each of those results is computed by.
    producer: BTreeMap<u32, usize>,
}

/// How a reader takes a value read where it lies.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Reader {
    /// Another such value, or a row's reduction, gather or top-k.
    Takes,
    /// Anything else: the value has to be written.
    Writes,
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
        let mut kind_of: BTreeMap<usize, RegionKind> = BTreeMap::new();
        for region in &stage.fused.regions {
            for node in &region.nodes {
                kind_of.insert(node.index(), region.kind);
            }
        }
        let sunk: BTreeSet<u32> = stage
            .fused
            .regions
            .iter()
            .flat_map(|region| region.sinks.iter().map(|sink| sink.value))
            .collect();
        let mut readers: BTreeMap<u32, Vec<usize>> = BTreeMap::new();
        for (node, op) in ops.iter().enumerate() {
            for value in op.reads() {
                readers.entry(value).or_default().push(node);
            }
        }
        let mut nodes: BTreeSet<usize> = (0..ops.len())
            .filter(|&node| {
                kind_of.get(&node) == Some(&RegionKind::Generated)
                    && computes_in_place(stage, &ops[node], bases[node], types)
                    && !sunk.contains(&bases[node])
            })
            .collect();
        // A value stays read where it lies while every reader of it takes it
        // so: drop the rest until none is dropped.
        loop {
            let dropped: Vec<usize> = nodes
                .iter()
                .copied()
                .filter(|&node| {
                    let value = bases[node];
                    readers.get(&value).is_some_and(|readers| {
                        readers.iter().any(|&reader| {
                            reader_of(&ops, &kind_of, &nodes, reader, value) == Reader::Writes
                        })
                    })
                })
                .collect();
            if dropped.is_empty() {
                break;
            }
            for node in dropped {
                nodes.remove(&node);
            }
        }
        // A value no reader takes is written as before: reading it where it
        // lies saves nothing.
        let read: BTreeSet<usize> = nodes
            .iter()
            .copied()
            .filter(|&node| readers.get(&bases[node]).is_some_and(|r| !r.is_empty()))
            .collect();
        let producer = read.iter().map(|&node| (bases[node], node)).collect();
        Self {
            nodes: read,
            producer,
        }
    }

    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.nodes.is_empty()
    }

    /// Whether node `node`'s result is read where it lies.
    #[must_use]
    pub fn computes(&self, node: usize) -> bool {
        self.nodes.contains(&node)
    }

    /// Whether `region` computes a value read where it lies or reads one:
    /// a region only the streamed form may run.
    #[must_use]
    pub fn involves(&self, stage: &CompiledStage, region: &crate::plan::Region) -> bool {
        let ops: Vec<OpView> = OpView::of_all(&stage.normalized.ops);
        region.nodes.iter().map(|node| node.index()).any(|node| {
            self.computes(node)
                || ops
                    .get(node)
                    .is_some_and(|op| op.reads().any(|value| self.read_in_place(value).is_some()))
        })
    }

    /// The node computing `value` where it is read, if it is one.
    #[must_use]
    pub fn read_in_place(&self, value: u32) -> Option<usize> {
        self.producer.get(&value).copied()
    }

    /// The nodes reading `value` at an element evaluates: its own and every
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

    /// The values `chain`'s nodes read that are written: what a reader of
    /// the chain reads in its step.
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

    /// The readout planes `chain` reads where the readout landed them: what
    /// a kernel reading it checks against the lane's rows first.
    #[must_use]
    pub fn planes(&self, stage: &CompiledStage, chain: &[usize]) -> Vec<u32> {
        let ops: Vec<OpView> = OpView::of_all(&stage.normalized.ops);
        let bases = result_bases(&ops);
        chain
            .iter()
            .filter(|&&node| ops[node].tag == tags::OUTPUT)
            .map(|&node| bases[node])
            .collect()
    }

    /// The text before a kernel that reads `chain`: a function a node,
    /// `m4_r{node}(rows, row, column)`, its element at that place, each
    /// computed as the direct pass computes it; and for every node of
    /// `loads`, `M4Load{node}`, a reduction's load of it.
    #[must_use]
    pub fn functions(&self, stage: &CompiledStage, chain: &[usize], loads: &[usize]) -> String {
        let ops: Vec<OpView> = OpView::of_all(&stage.normalized.ops);
        let bases = result_bases(&ops);
        let types = &stage.normalized.value_types;
        // A reshape's bytes are its source's (a view takes none of its own,
        // and the lifetimes hold a reshape's source as the reshape): a
        // stored value is read where its source lies.
        let mut viewed: BTreeMap<u32, u32> = BTreeMap::new();
        for (node, op) in ops.iter().enumerate() {
            if op.tag == tags::RESHAPE
                && !self.computes(node)
                && let Some(&source) = op.args.first()
            {
                viewed.insert(bases[node], source);
            }
        }
        let stored = |mut value: u32| {
            while let Some(&source) = viewed.get(&value) {
                value = source;
            }
            value
        };
        let mut text = String::new();
        for &node in chain {
            let op = &ops[node];
            let value = bases[node];
            let own = wire_dtype(types, value).unwrap_or(0);
            let _ = writeln!(
                text,
                "inline {} m4_r\u{1}n{node}(const thread M4Rows& e, uint row, uint col) {{",
                msl_type(own)
            );
            if op.tag == tags::OUTPUT {
                // The readout plane where it landed: a row's logits at the
                // row the lane's readout table names, as the gather into
                // scratch reads them.
                text.push_str(
                    "  return float(e.logits[ulong(e.row_indices[e.row_base + row]) + col]);\n}\n",
                );
                continue;
            }
            text.push_str(
                "  const device M1ValueDesc* descriptors = e.descriptors;\n  \
                 const device M1OpParams* lane_params = e.lane_params;\n  \
                 device uchar* scratch = e.scratch;\n  \
                 const device uint* offsets = e.offsets;\n  \
                 const device uint* region_refs = e.region_refs;\n",
            );
            let _ = writeln!(
                text,
                "  const uint i = row * descriptors[\u{1}v{value}].last + col;"
            );
            let mut regs: BTreeMap<u32, String> = BTreeMap::new();
            for read in op.reads() {
                if let Some(from) = self.read_in_place(read) {
                    let dtype = wire_dtype(types, read).unwrap_or(0);
                    regs.insert(
                        read,
                        bits_of(dtype, &format!("m4_r\u{1}n{from}(e, row, col)")),
                    );
                }
            }
            let row_scalar = (op.tag == tags::BROADCAST)
                .then(|| op.args.first().copied())
                .flatten()
                .filter(|&source| !regs.contains_key(&source))
                .and_then(|source| per_row(types, source, value).map(|at| (source, at)));
            if let Some((source, at)) = row_scalar {
                // A row's value (or one for the stage) along the row: read
                // once at its own place, no index map walked.
                let index = match at {
                    Along::Row => "row",
                    Along::One => "0u",
                };
                let dtype = wire_dtype(types, source).unwrap_or(0);
                let load = match own {
                    3 => "m1_load_b",
                    _ => "m1_load_f",
                };
                let _ = writeln!(
                    text,
                    "  return {load}(scratch + offsets[\u{1}v{}], {index}, {dtype}u);\n}}",
                    stored(source)
                );
                continue;
            }
            let slots = Slots::of(op, value, |read| {
                format!("scratch + offsets[\u{1}v{}]", stored(read))
            });
            let code = direct_wide(op, node, value, &slots, types, &AliasTable::new(), &regs)
                .expect("a node read where it lies is one the direct pass computes");
            for line in code.pre.lines() {
                // The direct pass names its own result's bytes: this one has
                // none.
                if line.contains(&format!("po0_\u{1}n{node} ")) {
                    continue;
                }
                let _ = writeln!(text, "{line}");
            }
            text.push_str(&code.decl);
            for line in code.compute.lines() {
                let _ = writeln!(text, "  {line}");
            }
            let _ = writeln!(text, "  return v_\u{1}n{node};\n}}");
        }
        for &node in loads {
            let value = bases[node];
            let own = wire_dtype(types, value).unwrap_or(0);
            let _ = writeln!(
                text,
                "struct M4Load\u{1}n{node} {{\n  M4Rows e;\n  uint bits(uint row, uint at) const {{ \
                 return {}; }}\n}};",
                bits_of(own, &format!("m4_r\u{1}n{node}(e, row, at)"))
            );
        }
        text
    }

    /// The lines a kernel reading `chain` opens with: the places its
    /// functions read from, and, for each readout plane it reads where it
    /// lies, the check the gather into scratch makes of it.
    #[must_use]
    pub fn kernel_lines(&self, stage: &CompiledStage, chain: &[usize]) -> String {
        let mut text = String::from(
            "  const M4Rows m4_rows = {scratch, offsets, descriptors, lane_params, logits, \
             row_indices, row_meta.offset, region_refs};\n",
        );
        for plane in self.planes(stage, chain) {
            let _ = writeln!(
                text,
                "  {{ const M1ValueDesc rd = descriptors[\u{1}v{plane}]; const uint rv = layout->vocab; \
                 const uint rw = rd.last == 0u ? rv : rd.last;\n    \
                 if (rv == 0u || rw == 0u || rv < rw || rd.len % rw != 0u || rd.len / rw > \
                 row_meta.count) {{ if (m4_group.x == 0u && m3_tid == 0u) m1_fault(status, \
                 {FUSED_GEOMETRY_MISMATCH:#X}u); return; }} }}"
            );
        }
        text
    }
}

/// Where a broadcast's source lies along its result's row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Along {
    /// One value a row.
    Row,
    /// One value for every row.
    One,
}

/// How `source`, broadcast to the `[rows, width]` plane `result`, lies
/// along it, where it is a row's value or one: its dims, padded to two
/// with trailing ones as a broadcast aligns them, `[rows, 1]` or `[1, 1]`.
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
        (first, last) if last == one && first == one && rows != one => Some(Along::One),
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

/// Whether `value` is a plane of the same rows and row as `of`.
fn same_plane(types: &[SymbolicType], value: u32, of: u32) -> bool {
    let (Some(a), Some(b)) = (
        types.get(value as usize).and_then(plane_of),
        types.get(of as usize).and_then(plane_of),
    ) else {
        return false;
    };
    a.1 == b.1 && same_rows(a.0, b.0)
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
/// plane of f32 or bool, the readout plane or an elementwise op, broadcast
/// or view the direct pass computes, over planes of its own rows and
/// single values.
fn computes_in_place(
    stage: &CompiledStage,
    op: &OpView,
    value: u32,
    types: &[SymbolicType],
) -> bool {
    let Some(ty) = types.get(value as usize) else {
        return false;
    };
    if op.results != 1 || plane_of(ty).is_none() || !matches!(ty.dtype, Dtype::F32 | Dtype::Bool) {
        return false;
    }
    let operands_fit = || {
        op.args
            .iter()
            .all(|&arg| same_plane(types, arg, value) || single(types, arg))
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
        tags::RESHAPE => op
            .args
            .first()
            .is_some_and(|&source| same_plane(types, source, value)),
        tags::BROADCAST => op.args.first().is_some_and(|&source| {
            same_plane(types, source, value) || per_row(types, source, value).is_some()
        }),
        _ => false,
    }
}

/// How node `reader` takes `value`, while `nodes` are read where they lie.
fn reader_of(
    ops: &[OpView],
    kind_of: &BTreeMap<usize, RegionKind>,
    nodes: &BTreeSet<usize>,
    reader: usize,
    value: u32,
) -> Reader {
    if nodes.contains(&reader) {
        return Reader::Takes;
    }
    let op = &ops[reader];
    let first = op.args.first() == Some(&value);
    let only_first = first && op.args.iter().skip(1).all(|&arg| arg != value);
    let kind = kind_of.get(&reader).copied();
    let takes = match op.tag {
        tags::REDUCE_SUM | tags::REDUCE_MAX | tags::REDUCE_MIN => {
            first && kind == Some(RegionKind::Generated)
        }
        tags::GATHER_ROW => only_first && kind == Some(RegionKind::Generated),
        tags::TOP_K => first && kind == Some(RegionKind::Library(LibraryOp::TopK)),
        _ => false,
    };
    if takes { Reader::Takes } else { Reader::Writes }
}
