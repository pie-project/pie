//! The temporal plan: a trace run as launches over time on one device —
//! regions of nodes, how each lowers (always, captured, switched), the
//! streams they fork onto, the order the request classes' graphs seriate in
//! and the arena they carve. [`crate::compile_axes`] is [`crate::analysis`]
//! then [`plan`].

use poem_ir::{ClassTable, RowAxis, Trace};

use crate::analysis::Analysis;
use crate::pq::PqTree;
use crate::{
    AxisPlan, Budgets, CompiledModel, Concurrency, DeviceProfile, Error, Region, arena, layout,
    lowering, region, stream, unit,
};

/// The temporal plan of `trace`, analysed as `analysis`, under `budgets` on
/// `profile`'s device.
pub fn plan(
    trace: &Trace,
    analysis: Analysis,
    budgets: &Budgets,
    profile: &DeviceProfile,
) -> Result<CompiledModel, Error> {
    plan_with_order(trace, analysis, budgets, profile, None, None)
}

/// [`plan`] with an optional frozen Layer 1 [`crate::ClassOrder`]. When
/// `frozen_order` is `Some`, token-axis row ordering stays locked to the
/// canonical global order while the [`crate::FallbackTable`] is computed
/// locally for `profile`.
pub fn plan_with_order(
    trace: &Trace,
    analysis: Analysis,
    budgets: &Budgets,
    profile: &DeviceProfile,
    frozen_order: Option<&crate::ClassOrder>,
    carves: Option<&arena::Carves>,
) -> Result<CompiledModel, Error> {
    let budget = &budgets.tokens;
    let Analysis {
        classes, expert, ..
    } = analysis;
    // Scheduled by dependencies (`compiler.dag_streams`): each op (or top-level
    // Cover atom) gets its lane over fine regions, then regions break only
    // where lanes change — never splitting a Cover::span.
    let lanes = if profile.dag_streams {
        let cover_of = poem_ir::cover::cover_of_node(&trace.covers, trace.nodes.len());
        let every: std::collections::BTreeSet<u32> = (0..trace.nodes.len() as u32)
            .filter(|&j| {
                j == 0
                    || cover_of[j as usize].is_none()
                    || cover_of[j as usize] != cover_of[(j - 1) as usize]
            })
            .collect();
        let mut fine = region::coalesce_breaking(trace, &classes, &every)?;
        region::hoist(trace, &mut fine)?;
        let (_, fine_units_of) = unit::partition(trace, &fine);
        lowering::lower(trace, &mut fine, &classes, budget, profile);
        Some(stream::dag_lanes(trace, &mut fine, &fine_units_of, profile))
    } else {
        None
    };
    let breaks: std::collections::BTreeSet<u32> = match &lanes {
        Some((_, breaks)) => breaks.clone(),
        None => std::collections::BTreeSet::new(),
    };
    let mut regions = region::coalesce_breaking(trace, &classes, &breaks)?;

    region::hoist(trace, &mut regions)?;

    let (units, units_of) = unit::partition(trace, &regions);

    lowering::lower(trace, &mut regions, &classes, budget, profile);

    let streams = if let Some((lanes, _)) = &lanes {
        stream::fork_dag(trace, &mut regions, &units_of, profile, Some(lanes))
    } else {
        stream::fork_with(trace, &mut regions, &units_of, profile)
    };
    let concurrency =
        Concurrency::with_pairs(&regions, trace.nodes.len(), streams.pairs.iter().copied());

    let token_regions = regions_on(&regions, &units_of, &units, RowAxis::Tokens);
    let (order, fallback) = match frozen_order {
        Some(frozen) => (
            frozen.clone(),
            layout::fallback_for_order(
                trace,
                &token_regions,
                &classes,
                frozen,
                &budget.buckets,
                budget.max_tokens,
                profile,
            ),
        ),
        None => layout::seriate(
            trace,
            &token_regions,
            &classes,
            &budget.buckets,
            budget.max_tokens,
            profile,
        ),
    };
    let patches = axis_plan(
        RowAxis::Patches,
        trace,
        &regions,
        &units_of,
        &units,
        &classes,
        budgets,
        profile,
    );
    let voxels = axis_plan(
        RowAxis::Voxels,
        trace,
        &regions,
        &units_of,
        &units,
        &classes,
        budgets,
        profile,
    );

    let every = poem_ir::ClassSet::of(0..classes.classes.len());
    let parted = (regions.iter().enumerate())
        .map(|(at, region)| {
            let order = match units[units_of[at] as usize] {
                RowAxis::Tokens => Some(&order),
                RowAxis::Patches => patches.as_ref().map(|plan| &plan.order),
                RowAxis::Voxels => voxels.as_ref().map(|plan| &plan.order),
            };
            let mask: Vec<u8> = region.mask.iter().map(|class| class as u8).collect();
            order.is_some_and(|order| PqTree::runs(&order.class_order(&every), &mask) > 1)
        })
        .collect();
    let concurrency = concurrency.over(
        parted,
        trace.platform != poem_ir::Platform::Wgpu || profile.overlap,
    );

    // Side streams only up to `forked_until` rows: the arena in order for
    // every fire, and one under the streams' concurrency at those rows' budgets
    // for the fires that fork. A fire holding voxel or patch rows never
    // forks (`backend_cuda::record::forks`), so that arena lays neither ladder.
    let (arena, arena_forked) = if lanes.is_some() && streams.forked_until > 0 {
        let until = streams.forked_until;
        let serial = concurrency.in_order();
        let main = arena::carve(trace, budgets, &classes, &serial)?;
        let mut narrow = budgets.clone();
        narrow.tokens.max_tokens = narrow.tokens.max_tokens.min(until);
        narrow.tokens.max_lanes = narrow.tokens.max_lanes.min(until);
        narrow.tokens.buckets.retain(|&b| b <= until);
        narrow.voxels = None;
        narrow.patches = None;
        let forked = match carves {
            Some(carves) => carves.carve(trace, &narrow, &classes, &concurrency)?,
            None => arena::carve(trace, &narrow, &classes, &concurrency)?,
        };
        (main, Some(forked))
    } else {
        (arena::carve(trace, budgets, &classes, &concurrency)?, None)
    };

    let voxel_growth = arena::carve_growth(
        &arena::voxel_growth(trace, &classes),
        budgets.voxels.as_ref(),
    );
    let report = crate::compiled::CompileReport::analyze(trace);
    Ok(CompiledModel {
        voxel_growth,
        max_voxels: budgets
            .voxels
            .as_ref()
            .map_or(0, |ladder| ladder.max_voxels),
        classes,
        regions,
        order,
        fallback,
        arena,
        arena_forked,
        concurrency,
        streams,
        fold_refused: unit::fold_refused(&units),
        expert,
        units,
        units_of,
        patches,
        voxels,
        report,
    })
}

fn regions_on(
    regions: &[Region],
    units_of: &[u32],
    units: &[RowAxis],
    axis: RowAxis,
) -> Vec<Region> {
    let Some(unit) = units.iter().position(|held| *held == axis) else {
        return Vec::new();
    };
    let unit = unit as u32;
    regions
        .iter()
        .enumerate()
        .filter(|(r, _)| units_of.get(*r).copied().unwrap_or(0) == unit)
        .map(|(_, region)| region.clone())
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn axis_plan(
    axis: RowAxis,
    trace: &Trace,
    regions: &[Region],
    units_of: &[u32],
    units: &[RowAxis],
    classes: &ClassTable,
    budgets: &Budgets,
    profile: &DeviceProfile,
) -> Option<AxisPlan> {
    let ladder = budgets.ladder(axis)?;
    let has_voxel_input = axis == RowAxis::Voxels
        && trace.values.iter().any(|decl| {
            matches!(
                &decl.ty,
                poem_ir::Ty::Tensor { shape, .. }
                    if shape.first().and_then(|dim| dim.axis()) == Some(RowAxis::Voxels)
            )
        });
    if !units.contains(&axis) && !has_voxel_input {
        return None;
    }
    let on_axis = regions_on(regions, units_of, units, axis);
    let (order, fallback) = layout::seriate(
        trace,
        &on_axis,
        classes,
        ladder.buckets,
        ladder.max_rows,
        profile,
    );
    Some(AxisPlan {
        axis,
        order,
        fallback,
    })
}
