use core::ops::Range;

use crate::error::KernelError;
use crate::fire::{MaskSpan, WindowTable};
use poem_compiler::{CompiledModel, Fallback, Phase, PqTree, Region};
use poem_ir::{ClassSet, Node, Operands, RowAxis, Trace, Ty, ValueId};

#[must_use]
pub fn answers(compiled: &CompiledModel, axis: RowAxis, nodes: Range<u32>) -> Vec<Fallback> {
    let Some(table) = compiled.fallback_for(axis) else {
        return Vec::new();
    };
    let mut found: Vec<Fallback> = Vec::new();
    for row in &table.rows {
        if !nodes.contains(&row.node) || found.contains(&row.fallback) {
            continue;
        }
        found.push(row.fallback);
    }
    found
}

#[must_use]
fn answer_at(
    compiled: &CompiledModel,
    axis: RowAxis,
    nodes: Range<u32>,
    bucket: u32,
) -> Option<Fallback> {
    compiled
        .fallback_for(axis)?
        .rows
        .iter()
        .find(|row| nodes.contains(&row.node) && row.buckets.contains(&bucket))
        .map(|row| row.fallback)
}

/// Whether the runs of a region of `mask` are copied together at `bucket`:
/// the answer is its mask's, whichever region of it the table names.
#[must_use]
pub fn copies(compiled: &CompiledModel, axis: RowAxis, mask: &ClassSet, bucket: u32) -> bool {
    of_mask(compiled, axis, mask).any(|region| {
        answer_at(compiled, axis, region.nodes.clone(), bucket) == Some(Fallback::Copy)
    })
}

/// The regions [`copies`] answers for at some bucket, each kind once, by its
/// axis and mask: what a load lays room for. Found in one pass over the
/// regions, a load asking it of every one.
#[must_use]
pub fn ever_copied(compiled: &CompiledModel) -> Vec<(RowAxis, &ClassSet)> {
    let mut found: Vec<(RowAxis, &ClassSet)> = Vec::new();
    for (at, region) in compiled.template().iter().enumerate() {
        let axis = compiled.axis_of(at);
        let copied = compiled.fallback_for(axis).is_some_and(|table| {
            (table.rows.iter())
                .any(|row| row.fallback == Fallback::Copy && region.nodes.contains(&row.node))
        });
        if copied && !found.contains(&(axis, &region.mask)) {
            found.push((axis, &region.mask));
        }
    }
    found
}

fn of_mask<'a>(
    compiled: &'a CompiledModel,
    axis: RowAxis,
    mask: &'a ClassSet,
) -> impl Iterator<Item = &'a Region> {
    (compiled.template().iter().enumerate())
        .filter(move |(at, region)| &region.mask == mask && compiled.axis_of(*at) == axis)
        .map(|(_, region)| region)
}

pub trait Serve {
    fn copies(&self, _region: &Region) -> bool {
        false
    }

    fn gather(&mut self, _region: &Region) -> Result<(), KernelError> {
        Err(unserved("gather"))
    }

    fn scatter(&mut self, _region: &Region) -> Result<(), KernelError> {
        Err(unserved("scatter"))
    }
}

fn unserved(half: &'static str) -> KernelError {
    KernelError::Backend {
        op: "fallback.copy",
        detail: format!("this backend answered `Serve::copies` but publishes no row {half}"),
    }
}

#[must_use]
pub fn grouped(compiled: &CompiledModel, axis: RowAxis, nodes: Range<u32>) -> bool {
    compiled.fallback_for(axis).is_some_and(|table| {
        table
            .rows
            .iter()
            .any(|row| nodes.contains(&row.node) && row.fallback == Fallback::Grouped)
    })
}

#[must_use]
pub fn bound(compiled: &CompiledModel, axis: RowAxis, mask: &ClassSet) -> u32 {
    let Some(order) = compiled.order_for(axis) else {
        return 1;
    };
    let classes = compiled.classes.classes.len();
    let order = order.class_order(&ClassSet::of(0..classes));
    let mask: Vec<u8> = mask.iter().map(|class| class as u8).collect();
    PqTree::runs(&order, &mask).max(1)
}

#[must_use]
pub fn promised(compiled: &CompiledModel, axis: RowAxis, region: &Region) -> bool {
    region.phase == Phase::Capture && answers(compiled, axis, region.nodes.clone()).is_empty()
}

/// Whether a node of `nodes` holds a value whose rows lie on `axis`: its
/// first dimension's axis. A window cuts such a value by its span on that
/// axis, and nothing else of the region reads that span.
#[must_use]
pub fn reads_axis(trace: &Trace, nodes: Range<u32>, axis: RowAxis) -> bool {
    let mut values: Vec<ValueId> = Vec::new();
    for node in nodes {
        if let Some(node) = trace.nodes.get(node as usize) {
            node.op.inputs(&mut values);
            node.op.outputs(&mut values);
        }
    }
    values.iter().any(|value| {
        matches!(
            trace.values.get(value.0 as usize).map(|decl| &decl.ty),
            Some(Ty::Tensor { shape, .. })
                if shape.first().and_then(|dim| dim.axis()) == Some(axis)
        )
    })
}

/// `region`'s span on `axis` in `table`, beside its own axis's: one run of
/// rows, or none. A mask in more runs than one is refused (`Err` with their
/// count) only where the region reads a value on `axis` ([`reads_axis`]): a
/// region that reads none never asks that span, so how its classes lie there
/// does not matter (a token region of adapted classes beside pictures of
/// classes it does not hold).
///
/// # Errors
///
/// The runs of `region`'s mask on `axis`, where it reads a value there and
/// they are more than one.
pub fn side_span(
    trace: &Trace,
    table: &WindowTable,
    region: &Region,
    axis: RowAxis,
) -> Result<MaskSpan, usize> {
    let mut spans = Vec::new();
    side_runs(trace, table, region, axis, &mut spans)?;
    Ok(if spans.len() == 1 {
        spans[0]
    } else {
        MaskSpan::default()
    })
}

/// The token rows a region laid on another axis reads: from the first row of
/// its classes to past their last, in whatever runs they lie. Such a region
/// finds each row through a token grid, which holds rows of the fire.
#[must_use]
pub fn token_reach(table: &WindowTable, mask: &ClassSet) -> MaskSpan {
    let mut spans = Vec::new();
    table.spans_into(mask, &mut spans);
    let reach = |first: fn(&MaskSpan) -> (u32, u32)| {
        let at = spans.iter().map(|s| first(s).0).min().unwrap_or(0);
        let end = spans.iter().map(|s| first(s).0 + first(s).1).max();
        (at, end.unwrap_or(at) - at)
    };
    let (row_offset, rows) = reach(|s| (s.row_offset, s.rows));
    let (lane_offset, lanes) = reach(|s| (s.lane_offset, s.lanes));
    MaskSpan {
        row_offset,
        rows,
        lane_offset,
        lanes,
    }
}

/// [`side_span`]'s rule over `spans`, a buffer the caller keeps: `region`'s
/// runs on `axis` laid into it, refused as there.
///
/// # Errors
///
/// As [`side_span`].
pub fn side_runs(
    trace: &Trace,
    table: &WindowTable,
    region: &Region,
    axis: RowAxis,
    spans: &mut Vec<MaskSpan>,
) -> Result<(), usize> {
    table.spans_into(&region.mask, spans);
    if spans.len() > 1 && reads_axis(trace, region.nodes.clone(), axis) {
        return Err(spans.len());
    }
    Ok(())
}

/// The classes whose going lays `mask` in one run of `table` (one run,
/// though a region's bound may allow more: a net refuses to one run), of
/// the fewest lanes of two: those of the mask past its first run, or those
/// of no class of it laid between its runs. Empty where it is one run
/// already.
#[must_use]
pub fn breaking(table: &WindowTable, mask: &ClassSet) -> Vec<u32> {
    let mut laid: Vec<u32> = table
        .present_in_order()
        .filter(|&class| table.class(class as usize).rows > 0)
        .collect();
    laid.sort_by_key(|&class| table.class(class as usize).row_offset);
    let held = |class: &u32| mask.contains(*class as usize);
    let (Some(first), Some(last)) = (laid.iter().position(held), laid.iter().rposition(held))
    else {
        return Vec::new();
    };
    let first_run = laid[first..].iter().take_while(|c| held(c)).count();
    let later: Vec<u32> = laid[first + first_run..=last]
        .iter()
        .copied()
        .filter(held)
        .collect();
    let between: Vec<u32> = laid[first..=last]
        .iter()
        .copied()
        .filter(|c| !held(c))
        .collect();
    let lanes =
        |classes: &[u32]| -> u32 { classes.iter().map(|&c| table.class(c as usize).lanes).sum() };
    if lanes(&between) < lanes(&later) {
        between
    } else {
        later
    }
}

/// Whether `runs` runs of `region`'s rows on its own axis are refused: a
/// region P4 promised one launch, or more runs than its bound. `Some` with
/// what P4 counted where promised.
#[must_use]
pub fn own_runs_refused(
    compiled: &CompiledModel,
    axis: RowAxis,
    region: &Region,
    runs: usize,
) -> Option<Option<u32>> {
    if runs <= 1 {
        return None;
    }
    let bound = bound(compiled, axis, &region.mask);
    let promised = promised(compiled, axis, region);
    (promised || runs > bound as usize).then_some(promised.then_some(bound))
}

#[must_use]
pub fn fragmentable(compiled: &CompiledModel) -> usize {
    let mut seen: Vec<&ClassSet> = Vec::new();
    for (at, region) in compiled.template().iter().enumerate() {
        if bound(compiled, compiled.axis_of(at), &region.mask) > 1 && !seen.contains(&&region.mask)
        {
            seen.push(&region.mask);
        }
    }
    seen.len()
}

#[must_use]
pub fn max_runs(compiled: &CompiledModel) -> u32 {
    compiled
        .template()
        .iter()
        .enumerate()
        .map(|(at, region)| bound(compiled, compiled.axis_of(at), &region.mask))
        .max()
        .unwrap_or(1)
        .max(1)
}

#[must_use]
pub fn operands(nodes: &[Node], region: &Region) -> Option<(Vec<ValueId>, Vec<ValueId>)> {
    let mut ins: Vec<ValueId> = Vec::new();
    let mut outs: Vec<ValueId> = Vec::new();
    for node in region.nodes.clone() {
        let node = nodes.get(node as usize)?;
        node.op.inputs(&mut ins);
        node.op.outputs(&mut outs);
    }
    Some((ins, outs))
}

pub use poem_compiler::copy::Carries;

/// Whether `region` can run over a gathered copy of its lanes' rows
/// ([`poem_compiler::copy::carried`]).
fn copyable(trace: &Trace, region: &Region, carries: Carries) -> bool {
    poem_compiler::copy::carried(trace, region.nodes.clone(), carries)
}

#[must_use]
/// Whether every region of class set `mask` is [`copyable`] over a copy
/// carrying `carries`.
pub fn copyable_mask(
    trace: &Trace,
    compiled: &CompiledModel,
    mask: &ClassSet,
    carries: Carries,
) -> bool {
    compiled
        .template()
        .iter()
        .filter(|region| &region.mask == mask)
        .all(|region| copyable(trace, region, carries))
}

#[must_use]
/// The class sets whose copies gather rows ([`copyable_mask`], `carries` as
/// there).
pub fn gathers(trace: &Trace, compiled: &CompiledModel, carries: Carries) -> usize {
    let mut sets: Vec<&ClassSet> = Vec::new();
    for region in compiled.template() {
        let owed = compiled
            .fallback
            .rows
            .iter()
            .any(|row| region.nodes.contains(&row.node) && row.fallback == Fallback::Copy);
        if !owed || sets.contains(&&region.mask) {
            continue;
        }
        if copyable_mask(trace, compiled, &region.mask, carries) {
            sets.push(&region.mask);
        }
    }
    sets.len()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fire::fixture::{Build, fact};
    use poem_compiler::{Budget, DeviceProfile, compile};
    use poem_ir::Guard;

    fn crossing() -> Build {
        let mut b = Build::new();
        let x = b.input(8);
        let mut v = b.op(x, 4, Guard::Always);
        let xor = Guard::or(Guard::and(fact(0), !fact(1)), Guard::and(!fact(0), fact(1)));
        for axis in [fact(0), fact(1), xor] {
            let taken = b.op(v, 4, axis.clone());
            let other = b.op(v, 4, !axis.clone());
            v = b.merge(&[(taken, axis.clone()), (other, !axis)], 4);
        }
        let y = b.op(v, 4, Guard::Always);
        b.out(y);
        b
    }

    fn region(nodes: Range<u32>, mask: &[usize]) -> Region {
        Region {
            nodes,
            mask: ClassSet::of(mask.iter().copied()),
            phase: Phase::Capture,
            axis: Some(RowAxis::Tokens),
            lowering: poem_compiler::Lowering::AlwaysLaunch,
            stream: 0,
            wait: Vec::new(),
            open: None,
            close: None,
            collective: false,
            ep_collective: false,
            eager_only: false,
        }
    }

    /// A region asks a side axis's span, and so its one run, only where it
    /// reads or writes a value rowed there: a token region of classes 0 and
    /// 2, whose pictures lie apart beside class 1's, lays whole; the
    /// regions that write the patch rows and that read them are refused.
    #[test]
    fn a_side_span_is_asked_only_of_a_region_that_reads_or_writes_its_rows() {
        let mut b = Build::new();
        let x = b.input(8);
        let token = b.op(x, 4, Guard::Always);
        let written = b.op(token, 4, Guard::Always);
        let read = b.op(written, 4, Guard::Always);
        b.out(read);
        let mut trace = b.trace;
        trace.values[written.0 as usize].ty = Ty::Tensor {
            shape: vec![poem_ir::Dim::Patches, poem_ir::Dim::Const(4)],
            dtype: poem_ir::Dtype::Bf16,
        };
        let (only_tokens, writes, reads) = (0..1, 1..2, 2..3);
        assert!(!reads_axis(&trace, only_tokens.clone(), RowAxis::Patches));
        assert!(reads_axis(&trace, writes.clone(), RowAxis::Patches));
        assert!(reads_axis(&trace, reads.clone(), RowAxis::Patches));

        let lane = |row_offset: u32| crate::fire::ClassWindow {
            row_offset,
            rows: 4,
            lane_offset: row_offset / 4,
            lanes: 1,
        };
        let pictures = WindowTable::new(vec![lane(0), lane(4), lane(8)]);
        assert_eq!(
            side_span(
                &trace,
                &pictures,
                &region(only_tokens, &[0, 2]),
                RowAxis::Patches
            ),
            Ok(MaskSpan::default())
        );
        for nodes in [writes, reads] {
            assert_eq!(
                side_span(&trace, &pictures, &region(nodes, &[0, 2]), RowAxis::Patches),
                Err(2)
            );
        }
        let reading = region(2..3, &[0, 1]);
        assert_eq!(
            side_span(&trace, &pictures, &reading, RowAxis::Patches),
            Ok(crate::fire::ClassWindow {
                row_offset: 0,
                rows: 8,
                lane_offset: 0,
                lanes: 2,
            })
        );
    }

    /// A mask in two runs is laid in one by the fewer lanes of two: the one
    /// lane laid between them before the two of its second run, its second
    /// run's two before the three laid between, and its one before them.
    #[test]
    fn a_mask_is_laid_in_one_run_by_the_fewer_lanes_of_two() {
        let lanes = |widths: &[u32]| {
            let mut at = 0;
            WindowTable::new(
                widths
                    .iter()
                    .map(|&lanes| {
                        let window = crate::fire::ClassWindow {
                            row_offset: at,
                            rows: lanes,
                            lane_offset: at,
                            lanes,
                        };
                        at += lanes;
                        window
                    })
                    .collect(),
            )
        };
        let mask = ClassSet::of([0, 2, 3]);
        assert_eq!(breaking(&lanes(&[1, 1, 1, 1]), &mask), vec![1]);
        assert_eq!(breaking(&lanes(&[1, 3, 1, 1]), &mask), vec![2, 3]);
        assert_eq!(breaking(&lanes(&[1, 3, 1, 0]), &mask), vec![2]);
        assert!(breaking(&lanes(&[1, 0, 1, 1]), &mask).is_empty());
    }

    #[test]
    fn the_bound_is_the_run_count_p4_measured_on_the_order_it_shipped() {
        let b = crossing();
        let wide = Budget {
            max_lanes: 8,
            max_tokens: 4096,
            buckets: vec![64, 4096],
            readouts_per_lane: poem_compiler::arena::READOUTS_PER_LANE,
            lane_readouts: 0,
        };
        let compiled =
            compile(&b.trace, &wide, &DeviceProfile::default()).expect("the fixture bakes");

        let mut checked = 0;
        for (at, region) in compiled.template().iter().enumerate() {
            let axis = compiled.axis_of(at);
            let stated = answers(&compiled, axis, region.nodes.clone())
                .into_iter()
                .find_map(|answer| match answer {
                    Fallback::Split { r } => Some(r),
                    _ => None,
                });
            if let Some(stated) = stated {
                assert_eq!(
                    bound(&compiled, axis, &region.mask),
                    stated,
                    "{:?}",
                    region.nodes
                );
                assert!(
                    stated > 1,
                    "a withdrawn consumer costs more than one launch"
                );
                checked += 1;
            }
        }
        assert!(checked > 0, "the fixture withdraws at least one consumer");

        for (at, region) in compiled.template().iter().enumerate() {
            let axis = compiled.axis_of(at);
            if promised(&compiled, axis, region) {
                assert_eq!(
                    bound(&compiled, axis, &region.mask),
                    1,
                    "{:?}",
                    region.nodes
                );
            }
        }
    }
}
