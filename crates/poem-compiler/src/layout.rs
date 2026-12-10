use std::collections::BTreeMap;
use std::ops::Range;

use poem_ir::{ClassTable, Trace};

use crate::budget::DeviceProfile;
use crate::compiled::{ClassOrder, Fallback, FallbackRow, FallbackTable, Phase, Region};

use crate::pq::{Leaf, PqTree};

const MAX_SEARCH_MASKS: usize = 12;

const CROSSOVER_ROWS: f32 = 512.0;

const CROSSOVER_SMS: f32 = 82.0;

/// Device-independent canonical profile used to freeze Layer 1 [`ClassOrder`]
/// before stage projection so heterogeneous PP stages agree on token row order.
#[must_use]
pub fn canonical_profile() -> DeviceProfile {
    DeviceProfile::default()
}

/// Freezes a device-independent canonical [`ClassOrder`] for `trace`'s capture
/// regions using [`canonical_profile`]. Two shards with different local
/// [`DeviceProfile`]s always obtain the exact same [`ClassOrder`].
#[must_use]
pub fn freeze_order(trace: &Trace, regions: &[Region], classes: &ClassTable) -> ClassOrder {
    let count = classes.classes.len();
    if count == 0 {
        return ClassOrder::Identity;
    }
    let matrix = constraint_matrix(regions, count);
    let canonical = canonical_profile();
    let groupable: BTreeMap<&Vec<Leaf>, bool> = matrix.keys().map(|mask| (mask, false)).collect();
    let (tree, _) = choose(trace, regions, &matrix, &groupable, count, &canonical);
    ClassOrder::Seriated(tree)
}

/// Computes a stage-local [`FallbackTable`] under an externally frozen
/// [`ClassOrder`] using this shard's local [`DeviceProfile`], `lattice`, and
/// `ceiling`. Any constraining mask with more than 1 contiguous run under
/// `order` receives a stage-local fallback (`Grouped`, `Copy`, or `Split`).
#[must_use]
pub fn fallback_for_order(
    trace: &Trace,
    regions: &[Region],
    classes: &ClassTable,
    order: &ClassOrder,
    lattice: &[u32],
    ceiling: u32,
    profile: &DeviceProfile,
) -> FallbackTable {
    let count = classes.classes.len();
    if count == 0 {
        return FallbackTable::default();
    }
    let frontier: Vec<Leaf> = match order {
        ClassOrder::Identity => (0..count as Leaf).collect(),
        ClassOrder::Seriated(tree) => tree.frontier().to_vec(),
    };
    let matrix = constraint_matrix(regions, count);
    let mut rows: Vec<FallbackRow> = Vec::new();
    for (mask, stated_by) in &matrix {
        let runs = PqTree::runs(&frontier, mask);
        if runs <= 1 {
            continue;
        }
        let groupable = composed_of(trace, regions, stated_by, &profile.grouped);
        let copyable = copyable(trace, regions, stated_by);
        let answer = menu(runs, groupable, copyable, lattice, ceiling, profile);
        for &r in stated_by {
            for node in regions[r].nodes.clone() {
                rows.extend(answer.iter().map(|(buckets, fallback)| FallbackRow {
                    node,
                    buckets: buckets.clone(),
                    fallback: *fallback,
                }));
            }
        }
    }
    rows.sort_by_key(|row| (row.node, row.buckets.start));
    FallbackTable { rows }
}

fn constraint_matrix(regions: &[Region], count: usize) -> BTreeMap<Vec<Leaf>, Vec<usize>> {
    let mut matrix: BTreeMap<Vec<Leaf>, Vec<usize>> = BTreeMap::new();
    for (r, region) in regions.iter().enumerate() {
        if !constrains(region, count) {
            continue;
        }
        let mask: Vec<Leaf> = region.mask.iter().map(|c| c as Leaf).collect();
        matrix.entry(mask).or_default().push(r);
    }
    matrix
}

pub(crate) fn seriate(
    trace: &Trace,
    regions: &[Region],
    classes: &ClassTable,
    lattice: &[u32],
    ceiling: u32,
    profile: &DeviceProfile,
) -> (ClassOrder, FallbackTable) {
    let count = classes.classes.len();
    if count == 0 {
        return (ClassOrder::Identity, FallbackTable::default());
    }

    let matrix = constraint_matrix(regions, count);

    let groupable: BTreeMap<&Vec<Leaf>, bool> = matrix
        .iter()
        .map(|(mask, stated_by)| {
            (
                mask,
                composed_of(trace, regions, stated_by, &profile.grouped),
            )
        })
        .collect();

    let (tree, withdrawn) = choose(trace, regions, &matrix, &groupable, count, profile);

    let mut rows: Vec<FallbackRow> = Vec::new();
    for mask in &withdrawn {
        let answer = menu(
            PqTree::runs(tree.frontier(), mask),
            groupable[mask],
            copyable(trace, regions, &matrix[mask]),
            lattice,
            ceiling,
            profile,
        );
        for &r in &matrix[mask] {
            for node in regions[r].nodes.clone() {
                rows.extend(answer.iter().map(|(buckets, fallback)| FallbackRow {
                    node,
                    buckets: buckets.clone(),
                    fallback: *fallback,
                }));
            }
        }
    }
    rows.sort_by_key(|row| (row.node, row.buckets.start));

    (ClassOrder::Seriated(tree), FallbackTable { rows })
}

fn constrains(region: &Region, classes: usize) -> bool {
    region.phase == Phase::Capture && !region.mask.is_empty() && region.mask.len() < classes
}

fn composed_of(trace: &Trace, regions: &[Region], stated_by: &[usize], names: &[String]) -> bool {
    if names.is_empty() {
        return false;
    }
    stated_by.iter().all(|&r| {
        let range = &regions[r].nodes;
        range.clone().all(|node| {
            let direct = trace.nodes.get(node as usize).is_some_and(|n| {
                names
                    .iter()
                    .any(|named| named == poem_ir::Operands::name(&n.op))
            });
            if direct {
                return true;
            }
            trace.covers.iter().any(|cover| {
                cover.span.start >= range.start
                    && cover.span.end <= range.end
                    && cover.span.contains(&node)
                    && cover.candidates.iter().any(|cand| {
                        cand.call
                            .as_ref()
                            .is_some_and(|call| names.iter().any(|named| named == &call.symbol))
                    })
            })
        })
    })
}

/// Whether some engine's copy can run every region stating a mask
/// ([`crate::copy::carried`]).
fn copyable(trace: &Trace, regions: &[Region], stated_by: &[usize]) -> bool {
    stated_by
        .iter()
        .all(|&r| crate::copy::carried(trace, regions[r].nodes.clone(), crate::copy::Carries::ANY))
}

fn withdrawal_cost(
    trace: &Trace,
    regions: &[Region],
    rows: &[usize],
    groupable: bool,
    profile: &DeviceProfile,
) -> f32 {
    let discount = if groupable { GROUPED_DISCOUNT } else { 1.0 };
    let mut sum = 0.0f32;
    for &r in rows {
        let range = &regions[r].nodes;
        let mut node = range.start;
        while node < range.end {
            if let Some(n) = trace.nodes.get(node as usize) {
                sum += profile.family_us.of(&n.op);
            }
            let next = trace
                .covers
                .iter()
                .filter(|c| {
                    c.span.start == node && c.span.end <= range.end && !c.candidates.is_empty()
                })
                .map(|c| c.span.end)
                .max()
                .unwrap_or(node + 1)
                .max(node + 1);
            node = next;
        }
    }
    discount * sum
}

const GROUPED_DISCOUNT: f32 = 0.05;

fn choose(
    trace: &Trace,
    regions: &[Region],
    matrix: &BTreeMap<Vec<Leaf>, Vec<usize>>,
    groupable: &BTreeMap<&Vec<Leaf>, bool>,
    count: usize,
    profile: &DeviceProfile,
) -> (PqTree, Vec<Vec<Leaf>>) {
    let masks: Vec<&Vec<Leaf>> = matrix.keys().collect();
    let costs: Vec<f32> = masks
        .iter()
        .map(|mask| withdrawal_cost(trace, regions, &matrix[*mask], groupable[*mask], profile))
        .collect();

    if masks.len() > MAX_SEARCH_MASKS {
        return concede(&masks, &costs, count);
    }

    let mut best: Option<(f32, u32, PqTree)> = None;
    for drop in 0u32..(1 << masks.len()) {
        let cost: f32 = (0..masks.len())
            .filter(|i| drop >> i & 1 == 1)
            .map(|i| costs[i])
            .sum();
        if best.as_ref().is_some_and(|(held, _, _)| cost >= *held) {
            continue;
        }
        let mut tree = PqTree::universe(count);
        if !(0..masks.len())
            .filter(|i| drop >> i & 1 == 0)
            .all(|i| tree.reduce(masks[i]))
        {
            continue;
        }
        best = Some((cost, drop, tree));
    }

    let (_, drop, tree) = best.expect("withdrawing every mask leaves a universe tree");
    let withdrawn = (0..masks.len())
        .filter(|i| drop >> i & 1 == 1)
        .map(|i| masks[i].clone())
        .collect();
    (tree, withdrawn)
}

fn concede(masks: &[&Vec<Leaf>], costs: &[f32], count: usize) -> (PqTree, Vec<Vec<Leaf>>) {
    let mut order: Vec<usize> = (0..masks.len()).collect();
    order.sort_by(|&a, &b| {
        costs[b]
            .partial_cmp(&costs[a])
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| masks[a].cmp(masks[b]))
    });

    let mut tree = PqTree::universe(count);
    let mut withdrawn = Vec::new();
    for i in order {
        if !tree.reduce(masks[i]) {
            withdrawn.push(masks[i].clone());
        }
    }
    (tree, withdrawn)
}

fn menu(
    runs: u32,
    groupable: bool,
    copyable: bool,
    lattice: &[u32],
    ceiling: u32,
    profile: &DeviceProfile,
) -> Vec<(Range<u32>, Fallback)> {
    let lattice: &[u32] = if lattice.is_empty() {
        std::slice::from_ref(&ceiling)
    } else {
        lattice
    };
    if groupable {
        return vec![(0..lattice.len() as u32, Fallback::Grouped)];
    }
    let crossover = CROSSOVER_ROWS * profile.sms as f32 / CROSSOVER_SMS;
    let cut = if copyable {
        lattice
            .iter()
            .position(|&rows| rows as f32 >= crossover)
            .unwrap_or(lattice.len()) as u32
    } else {
        0
    };
    let end = lattice.len() as u32;

    let mut menu = Vec::with_capacity(2);
    if cut > 0 {
        menu.push((0..cut, Fallback::Copy));
    }
    if cut < end {
        menu.push((cut..end, Fallback::Split { r: runs }));
    }
    menu
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixture::{Build, fact};
    use crate::{Budget, compile};
    use poem_ir::Guard;

    #[test]
    fn more_classes_than_a_byte_names_is_refused() {
        let mut b = Build::new();
        let x = b.input(8);
        let y = b.op(x, 8, Guard::Always);
        for bit in 0..9 {
            b.append(y, fact(bit));
        }
        b.out(y);
        let refused = compile(&b.trace, &Budget::new(4, 16), &DeviceProfile::default());
        assert!(
            matches!(refused, Err(crate::Error::TooManyClasses { classes: 512 })),
            "{refused:?}"
        );
    }

    #[test]
    fn a_mask_no_copy_carries_splits_at_every_bucket() {
        // The K3 triangle below withdraws one of three masks. Written as token
        // rows, a copy carries any of them, so the small buckets copy; written
        // as a row a lane, which no copy gathers, every bucket splits.
        let triangle = |lanes: bool| {
            let mut b = Build::new();
            let x = b.input(8);
            let xor = Guard::or(Guard::and(fact(0), !fact(1)), Guard::and(!fact(0), fact(1)));
            for guard in [fact(0), fact(1), xor] {
                let y = if lanes {
                    let ty = poem_ir::Ty::Tensor {
                        shape: vec![poem_ir::Dim::Lanes, poem_ir::Dim::Const(8)],
                        dtype: poem_ir::Dtype::Bf16,
                    };
                    b.shaped(x, ty, guard)
                } else {
                    b.op(x, 8, guard)
                };
                b.out(y);
            }
            let profile = DeviceProfile {
                sms: 40,
                ..DeviceProfile::default()
            };
            compile(&b.trace, &Budget::new(4, 16), &profile)
                .expect("the triangle compiles")
                .fallback
                .rows
        };

        let carried = triangle(false);
        assert!(
            carried.iter().any(|row| row.fallback == Fallback::Copy),
            "a mask of bf16 token rows copies below the crossover: {carried:?}"
        );
        let refused = triangle(true);
        assert!(
            !refused.is_empty()
                && refused
                    .iter()
                    .all(|row| matches!(row.fallback, Fallback::Split { .. })),
            "a mask writing a row a lane splits at every bucket: {refused:?}"
        );
    }

    #[test]
    fn canonical_frozen_order_is_device_independent_with_stage_local_fallbacks() {
        // Three 2-class masks forming a K3 triangle ({1,3}, {2,3}, {1,2}) over
        // 4 classes cannot all be contiguous in any 1D order, forcing one mask
        // to withdraw into a stage-local fallback.
        let mut b = Build::new();
        let x = b.input(8);
        let xor = Guard::or(Guard::and(fact(0), !fact(1)), Guard::and(!fact(0), fact(1)));
        let a = b.op(x, 8, fact(0));
        let c = b.op(x, 8, fact(1));
        let d = b.op(x, 8, xor);
        b.out(a);
        b.out(c);
        b.out(d);

        let classes = poem_ir::resolve_classes(&b.trace).expect("classes");
        let regions = crate::region::coalesce(&b.trace, &classes).expect("regions");
        let frozen = freeze_order(&b.trace, &regions, &classes);

        let budgets = crate::Budgets::of(Budget::new(4, 16));
        let grouped_profile = DeviceProfile {
            sms: 132,
            grouped: vec!["elemwise.cast".to_string()],
            ..DeviceProfile::default()
        };
        let plain_profile = DeviceProfile {
            sms: 40,
            grouped: Vec::new(),
            ..DeviceProfile::default()
        };

        let m1 =
            crate::compile_axes_with_order(&b.trace, &budgets, &grouped_profile, Some(&frozen))
                .expect("grouped stage compiles");
        let m2 = crate::compile_axes_with_order(&b.trace, &budgets, &plain_profile, Some(&frozen))
            .expect("plain stage compiles");

        assert_eq!(m1.order, frozen, "stage 1 keeps canonical ClassOrder");
        assert_eq!(m2.order, frozen, "stage 2 keeps canonical ClassOrder");
        assert_eq!(
            m1.order, m2.order,
            "heterogeneous stages agree on ClassOrder"
        );
        assert!(
            m1.fallback
                .rows
                .iter()
                .any(|row| row.fallback == Fallback::Grouped),
            "grouped device gets stage-local Grouped fallback: {:?}",
            m1.fallback.rows
        );
        assert!(
            m2.fallback
                .rows
                .iter()
                .all(|row| row.fallback != Fallback::Grouped),
            "plain device gets non-Grouped fallback: {:?}",
            m2.fallback.rows
        );
    }
}
