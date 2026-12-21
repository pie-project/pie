use poem_ir::{Operands, RowAxis, Trace, Ty, ValueId};

use crate::compiled::{Phase, Region};
use crate::error::Error;

pub(crate) fn node_axis(
    trace: &Trace,
    at: u32,
    node: &poem_ir::Node,
    outs: &mut Vec<ValueId>,
) -> Result<Option<RowAxis>, Error> {
    outs.clear();
    node.op.outputs(outs);
    let mut found = None;
    for value in outs.iter() {
        let Some(decl) = trace.values.get(value.0 as usize) else {
            continue;
        };
        let Ty::Tensor { shape, .. } = &decl.ty else {
            continue;
        };
        let Some(axis) = shape.first().and_then(|dim| dim.axis()) else {
            continue;
        };
        found = Some(match found {
            None => axis,
            Some(held) if held == axis => held,
            Some(_) => return Err(Error::TwoAxes { node: at }),
        });
    }
    Ok(found)
}

#[must_use]
pub(crate) fn axes_stated(trace: &Trace) -> Vec<RowAxis> {
    let mut axes = Vec::new();
    for decl in &trace.values {
        let Ty::Tensor { shape, .. } = &decl.ty else {
            continue;
        };
        for dim in shape {
            if let Some(axis) = dim.axis()
                && !axes.contains(&axis)
            {
                axes.push(axis);
            }
        }
    }
    axes.sort_unstable();
    axes
}

/// The row axis each capture region launches under: its own, or for one of
/// no rows of its own (a weight's cast) that an op reads, its first
/// reader's (`poem_ir::units::first_readers`), as the recorder's units lay
/// it; `None` for one no op reads.
fn reader_axes(trace: &Trace, regions: &[Region]) -> Vec<Option<RowAxis>> {
    let mut region_of = vec![0usize; trace.nodes.len()];
    for (r, region) in regions.iter().enumerate() {
        for i in region.nodes.clone() {
            if let Some(at) = region_of.get_mut(i as usize) {
                *at = r;
            }
        }
    }
    let readers = poem_ir::units::first_readers(trace);
    let mut axes: Vec<Option<RowAxis>> = regions.iter().map(|region| region.axis).collect();
    for (r, region) in regions.iter().enumerate().rev() {
        if region.axis.is_some() || region.phase != Phase::Capture {
            continue;
        }
        let reader = (region.nodes.clone())
            .filter_map(|i| readers.get(i as usize).copied().flatten())
            .map(|j| region_of[j as usize])
            .filter(|&rr| rr != r && regions[rr].phase == Phase::Capture)
            .min();
        axes[r] = reader.and_then(|rr| axes[rr]);
    }
    axes
}

pub(crate) fn partition(
    trace: &Trace,
    regions: &[Region],
) -> Result<(Vec<RowAxis>, Vec<u32>), Error> {
    let read_under = reader_axes(trace, regions);
    let mut units: Vec<RowAxis> = Vec::new();
    for (r, region) in regions.iter().enumerate() {
        if region.phase != Phase::Capture {
            continue;
        }
        let axis = read_under[r].unwrap_or(RowAxis::PRIMARY);
        if !units.contains(&axis) {
            units.push(axis);
        }
    }
    if units.is_empty() {
        units.push(RowAxis::PRIMARY);
    }

    let primary = units
        .iter()
        .position(|held| *held == RowAxis::PRIMARY)
        .unwrap_or(0) as u32;

    let unit_of_axis =
        |axis: RowAxis| units.iter().position(|held| *held == axis).unwrap_or(0) as u32;
    let mut open = 0u32;
    let mut open_mask: Option<&poem_ir::ClassSet> = None;
    let mut units_of: Vec<u32> = Vec::with_capacity(regions.len());
    for (r, region) in regions.iter().enumerate() {
        let unit = match read_under[r] {
            Some(axis) => unit_of_axis(axis),
            None if region.phase != Phase::Capture => primary,
            // A region of no rows of its own (a weight's cast, read by the
            // next reading's first kernel) launches with the unit it runs
            // under. That is the one before it only where the same classes
            // run both; where the classes change, it is the next one of the
            // same classes: under the unit before, it would see none of its
            // own classes' rows and never run.
            None if open_mask.is_some_and(|mask| *mask != region.mask) => regions[r + 1..]
                .iter()
                .filter(|later| later.phase == Phase::Capture)
                .find_map(|later| later.axis.filter(|_| later.mask == region.mask))
                .map_or(open, unit_of_axis),
            None => open,
        };
        if region.phase == Phase::Capture {
            open = unit;
            open_mask = Some(&region.mask);
        }
        units_of.push(unit);
    }

    let mut seen: Vec<u32> = Vec::new();
    let mut previous: Option<u32> = None;
    for (r, region) in regions.iter().enumerate() {
        if region.phase != Phase::Capture {
            continue;
        }
        let unit = units_of[r];
        if previous == Some(unit) {
            continue;
        }
        if seen.contains(&unit) {
            return Err(Error::UnitsInterleave {
                axis: units[unit as usize],
                unit,
                nodes: region.nodes.clone(),
                cycle: String::new(),
            });
        }
        seen.push(unit);
        previous = Some(unit);
    }

    Ok((units, units_of))
}

/// `refusal` with the dependency cycle it stands on named, where it is a
/// unit of `trace` resuming: an op of the unit's axis that
/// feeds an op of another axis, which feeds the op where the unit resumes.
#[must_use]
pub(crate) fn name_cycle(trace: &Trace, refusal: Error) -> Error {
    let Error::UnitsInterleave {
        axis,
        unit,
        nodes,
        cycle: _,
    } = refusal
    else {
        return refusal;
    };
    let cycle = cycle_of(trace, axis, &nodes).unwrap_or_else(|| {
        "nothing the ops read orders the unit's stretches, yet they were not laid as one"
            .to_string()
    });
    Error::UnitsInterleave {
        axis,
        unit,
        nodes,
        cycle,
    }
}

/// The ops closing `axis` → another → `axis` back from `resumed`.
fn cycle_of(trace: &Trace, axis: RowAxis, resumed: &core::ops::Range<u32>) -> Option<String> {
    let mut outs = Vec::new();
    let axis_at = |j: u32, outs: &mut Vec<ValueId>| {
        node_axis(trace, j, &trace.nodes[j as usize], outs)
            .ok()
            .flatten()
    };
    let mut producer: Vec<Vec<u32>> = vec![Vec::new(); trace.values.len()];
    for (v, decl) in trace.values.iter().enumerate() {
        if let poem_ir::Def::Op(i) = decl.def {
            producer[v].push(i);
        }
    }
    for v in 0..trace.values.len() {
        if let poem_ir::Def::Merge(arms) = &trace.values[v].def {
            producer[v] = arms
                .iter()
                .flat_map(|(arm, _)| producer[arm.0 as usize].clone())
                .collect();
        }
    }
    let fed_by = |j: u32| {
        let mut ins = Vec::new();
        trace.nodes[j as usize].op.inputs(&mut ins);
        ins.iter()
            .flat_map(|v| producer[v.0 as usize].iter().copied())
            .filter(|&i| i < j)
            .collect::<Vec<u32>>()
    };
    // Back from the resumed ops to the nearest op of another axis, then
    // back from it to the nearest op of this one before the resumption.
    let back = |from: Vec<u32>, hit: &dyn Fn(u32) -> bool| {
        let mut seen = std::collections::BTreeMap::new();
        let mut queue: std::collections::VecDeque<u32> = from.iter().copied().collect();
        for &j in &from {
            seen.insert(j, j);
        }
        while let Some(j) = queue.pop_front() {
            for i in fed_by(j) {
                if seen.contains_key(&i) {
                    continue;
                }
                seen.insert(i, seen[&j]);
                if hit(i) {
                    return Some((i, seen[&i]));
                }
                queue.push_back(i);
            }
        }
        None
    };
    let other = |i: u32| {
        let mut outs = Vec::new();
        axis_at(i, &mut outs).is_some_and(|held| held != axis)
    };
    let (mid, end) = back(resumed.clone().collect(), &other)?;
    let mid_axis = axis_at(mid, &mut outs)?;
    let own = |i: u32| {
        let mut outs = Vec::new();
        i < resumed.start && axis_at(i, &mut outs) == Some(axis)
    };
    let (start, _) = back(vec![mid], &own)?;
    let op = |j: u32| trace.nodes[j as usize].op.name();
    Some(format!(
        "axis {a} → {b} → {a}: op `{}` ({a}, node {start}) feeds `{}` ({b}, node {mid}), which \
         feeds `{}` ({a}, node {end})",
        op(start),
        op(mid),
        op(end),
        a = axis.name(),
        b = mid_axis.name(),
    ))
}

#[must_use]
pub(crate) fn fold_refused(units: &[RowAxis]) -> bool {
    units.len() > 1
}

#[cfg(test)]
mod tests {
    use crate::budget::{Budget, Budgets, DeviceProfile, PatchLadder};

    use crate::fixture::{Build, patch};
    use crate::{Error, compile, compile_axes};
    use poem_ir::{Guard, RowAxis};

    fn budget() -> Budget {
        Budget::new(4, 16)
    }

    fn with_patches() -> Budgets {
        Budgets::of(Budget::new(4, 16)).with_patches(PatchLadder {
            max_patches: 32,
            buckets: vec![8, 16, 32],
            max_images: 4,
        })
    }

    #[test]
    fn unit_every_case() {
        a_patch_row_against_no_patch_ceiling_is_refused_by_name();
        a_unit_whose_ops_close_a_cycle_through_another_is_refused_by_the_cycle();
        the_patch_ladder_is_its_own_ladder_and_is_refused_on_its_own_terms();
        a_patch_column_is_reserved_at_the_patch_ceiling();
        a_region_of_no_rows_runs_under_the_unit_of_its_own_classes();
        casts_ahead_of_a_patch_stem_run_with_the_tokens_that_read_them();
        a_cast_among_interleaved_readings_stays_behind_the_stem();
    }

    /// A weight's cast of no rows, `width` wide.
    fn weight_cast(b: &mut Build, width: u64) -> poem_ir::ValueId {
        use poem_ir::{Def, Dim, Dtype, Ty};
        let w = Ty::Tensor {
            shape: vec![Dim::Const(width), Dim::Const(width)],
            dtype: Dtype::Bf16,
        };
        let weight = b.value(Def::Weight(0), w.clone());
        b.shaped(weight, w, Guard::Always)
    }

    /// A weight's cast standing alone between one reading's tower (patch
    /// rows, classes 0) and the next reading's trunk (token rows, classes
    /// 1), which reads it: it runs under the trunk's unit, whose fires hold
    /// its classes' rows, not the tower's, whose fires of class 1 hold none.
    fn a_region_of_no_rows_runs_under_the_unit_of_its_own_classes() {
        use crate::compiled::{Lowering, Phase, Region};
        use poem_ir::ClassSet;

        let mut b = Build::new();
        let pixels = b.input(8);
        let tower = b.shaped(pixels, patch(8), Guard::Always);
        b.shaped(tower, patch(8), Guard::Always);
        weight_cast(&mut b, 8);
        let read = weight_cast(&mut b, 8);
        let trunk = b.op(read, 8, Guard::Always);
        let y = b.op(trunk, 8, Guard::Always);
        b.out(y);

        let region = |nodes: std::ops::Range<u32>, class: usize, axis: Option<RowAxis>| Region {
            nodes,
            mask: ClassSet::of([class]),
            phase: Phase::Capture,
            axis,
            lowering: Lowering::AlwaysLaunch,
            stream: 0,
            wait: Vec::new(),
            open: None,
            close: None,
            collective: false,
            ep_collective: false,
            eager_only: false,
        };
        let regions = [
            region(0..2, 0, Some(RowAxis::Patches)),
            region(2..3, 0, None),
            region(3..4, 1, None),
            region(4..6, 1, Some(RowAxis::Tokens)),
        ];
        let (units, units_of) = super::partition(&b.trace, &regions).expect("partitions");
        let axis_of = |r: usize| units[units_of[r] as usize];
        assert_eq!(axis_of(1), RowAxis::Patches, "the tower's own cast");
        assert_eq!(axis_of(2), RowAxis::Tokens, "the trunk's cast");
        assert_eq!(axis_of(3), RowAxis::Tokens);
    }

    /// Weights cast ahead of everything (no rows of their own), a patch
    /// stem stated next, then the token work that reads the casts: the
    /// casts run in the tokens' unit, laid beside it, and the trace compiles.
    fn casts_ahead_of_a_patch_stem_run_with_the_tokens_that_read_them() {
        let mut b = Build::new();
        let casts: Vec<_> = (0..3).map(|_| weight_cast(&mut b, 8)).collect();
        let pixels = b.input(8);
        let stem = b.shaped(pixels, patch(8), Guard::Always);
        let stem = b.shaped(stem, patch(8), Guard::Always);
        let mut x = b.op(casts[0], 8, Guard::Always);
        for &cast in &casts[1..] {
            let w = b.op(cast, 8, Guard::Always);
            let node = b.trace.nodes.len() as u32;
            let y = b.value(poem_ir::Def::Op(node), crate::fixture::act(8));
            b.trace.nodes.push(poem_ir::Node {
                op: poem_ir::Elemwise::Binary {
                    x,
                    y: w,
                    op: poem_ir::BinaryOp::Add,
                    z: y,
                }
                .into(),
                guard: Guard::Always,
            });
            x = y;
        }
        // The tokens read the stem at the end, as a trunk reads its tower.
        let node = b.trace.nodes.len() as u32;
        let joined = b.value(poem_ir::Def::Op(node), crate::fixture::act(8));
        b.trace.nodes.push(poem_ir::Node {
            op: poem_ir::Elemwise::Binary {
                x,
                y: stem,
                op: poem_ir::BinaryOp::Add,
                z: joined,
            }
            .into(),
            guard: Guard::Always,
        });
        b.out(joined);
        let trace = poem_ir::units::gather(b.trace.clone());
        assert_ne!(trace.nodes, b.trace.nodes, "the casts move to the tokens");
        compile_axes(&trace, &with_patches(), &DeviceProfile::default())
            .expect("the casts run with the tokens that read them");
    }

    /// A patch stem stated first, the token work interleaved with the rest
    /// of it, and a weight's cast the tokens read stated among them: the
    /// units are laid one stretch each, the stem first, the cast never drawn
    /// ahead of it, and the trace compiles.
    fn a_cast_among_interleaved_readings_stays_behind_the_stem() {
        let mut b = Build::new();
        let pixels = b.input(8);
        let stem = b.shaped(pixels, patch(8), Guard::Always);
        let words = b.input(8);
        let early = b.op(words, 8, Guard::Always);
        let cast = weight_cast(&mut b, 8);
        let read = b.op(cast, 8, Guard::Always);
        let stem = b.shaped(stem, patch(8), Guard::Always);
        let mut x = early;
        for y in [read, stem] {
            let node = b.trace.nodes.len() as u32;
            let z = b.value(poem_ir::Def::Op(node), crate::fixture::act(8));
            b.trace.nodes.push(poem_ir::Node {
                op: poem_ir::Elemwise::Binary {
                    x,
                    y,
                    op: poem_ir::BinaryOp::Add,
                    z,
                }
                .into(),
                guard: Guard::Always,
            });
            x = z;
        }
        b.out(x);
        let trace = poem_ir::units::gather(b.trace.clone());
        let first = format!("{:?}", trace.nodes[0].op);
        assert!(first.contains("ValueId(0)"), "the stem runs first: {first}");
        compile_axes(&trace, &with_patches(), &DeviceProfile::default())
            .expect("each unit runs as one stretch");
    }

    fn a_patch_row_against_no_patch_ceiling_is_refused_by_name() {
        let mut b = Build::new();
        let pixels = b.input(8);
        let tower = b.shaped(pixels, patch(8), Guard::Always);
        let y = b.op(tower, 8, Guard::Always);
        b.out(y);

        let refusal = compile(&b.trace, &budget(), &DeviceProfile::default())
            .expect_err("no ceiling, no load");
        assert_eq!(
            refusal,
            Error::Unsized {
                axis: RowAxis::Patches
            }
        );
        assert!(refusal.to_string().contains("patches"));
    }

    fn a_unit_whose_ops_close_a_cycle_through_another_is_refused_by_the_cycle() {
        let mut b = Build::new();
        let pixels = b.input(8);
        let tower = b.shaped(pixels, patch(8), Guard::Always);
        let trunk = b.op(tower, 8, Guard::Always);
        let again = b.shaped(trunk, patch(8), Guard::Always);
        let y = b.op(again, 8, Guard::Always);
        b.out(y);

        let refusal = compile_axes(&b.trace, &with_patches(), &DeviceProfile::default())
            .expect_err("two stretches of one axis are two execs of one name");
        let Error::UnitsInterleave {
            axis,
            unit,
            ref nodes,
            ref cycle,
        } = refusal
        else {
            panic!("refused as a unit resuming: {refusal}");
        };
        assert_eq!((axis, unit, nodes.clone()), (RowAxis::Patches, 0, 2..3));
        assert_eq!(
            cycle,
            "axis patches → tokens → patches: op `elemwise.cast` (patches, node 0) feeds \
             `elemwise.cast` (tokens, node 1), which feeds `elemwise.cast` (patches, node 2)",
            "the refusal names the cycle the axes close"
        );
        assert!(refusal.to_string().contains(cycle.as_str()));
        assert!(refusal.to_string().contains("one contiguous stretch"));
    }

    fn the_patch_ladder_is_its_own_ladder_and_is_refused_on_its_own_terms() {
        let mut b = Build::new();
        let x = b.input(8);
        let y = b.op(x, 8, Guard::Always);
        b.out(y);

        let profile = DeviceProfile::default();
        let ceiling = Budgets::of(Budget::new(4, 16)).with_patches(PatchLadder {
            max_patches: 0,
            buckets: Vec::new(),
            max_images: 4,
        });
        assert!(matches!(
            compile_axes(&b.trace, &ceiling, &profile),
            Err(Error::Budget { .. })
        ));

        let unsorted = Budgets::of(Budget::new(4, 16)).with_patches(PatchLadder {
            max_patches: 32,
            buckets: vec![8, 8],
            max_images: 4,
        });
        assert!(matches!(
            compile_axes(&b.trace, &unsorted, &profile),
            Err(Error::Budget { .. })
        ));

        let past = Budgets::of(Budget::new(4, 16)).with_patches(PatchLadder {
            max_patches: 8,
            buckets: vec![4, 12],
            max_images: 4,
        });
        assert!(matches!(
            compile_axes(&b.trace, &past, &profile),
            Err(Error::Budget { .. })
        ));
    }

    fn a_patch_column_is_reserved_at_the_patch_ceiling() {
        use crate::arena::{Placement, RowExpr};

        let mut b = Build::new();
        let pixels = b.input(8);
        let tower = b.shaped(pixels, patch(8), Guard::Always);
        let y = b.op(tower, 8, Guard::Always);
        b.out(y);

        let compiled =
            compile_axes(&b.trace, &with_patches(), &DeviceProfile::default()).expect("bakes");
        let Placement::Arena { rows, bytes, .. } = &compiled.arena.placements[tower.0 as usize]
        else {
            panic!("the tower's output is a rectangle of the arena")
        };
        assert_eq!(*rows, RowExpr::Patches);
        assert_eq!(*bytes, 32 * 8 * 2);

        let Placement::Arena { rows, bytes, .. } = &compiled.arena.placements[y.0 as usize] else {
            panic!("the trunk's output is a rectangle of the arena")
        };
        assert_eq!(*rows, RowExpr::Tokens);
        assert_eq!(*bytes, 16 * 8 * 2);

        assert!(!compiled.arena.co_tenants(tower, y));
        assert!(compiled.arena.clashes(&compiled.concurrency).is_empty());
    }
}
