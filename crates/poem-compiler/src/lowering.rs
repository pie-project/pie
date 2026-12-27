use poem_ir::{ClassTable, Def, Trace, ValueId};

use crate::budget::{Budget, DeviceProfile};
use crate::compiled::{Lowering, Region};

/// Each node's root cover ([`poem_ir::cover::cover_of_node`]), read once for
/// every region priced.
pub(crate) type Owner = [Option<poem_ir::cover::CoverId>];

pub(crate) fn region_us(
    trace: &Trace,
    owner: &Owner,
    region: &Region,
    profile: &DeviceProfile,
) -> f32 {
    if trace.covers.is_empty() {
        return region
            .nodes
            .clone()
            .filter_map(|node| trace.nodes.get(node as usize))
            .map(|node| profile.family_us.of(&node.op))
            .sum();
    }
    let mut total = 0.0f32;
    let mut j = region.nodes.start;
    while j < region.nodes.end {
        if let Some(cid) = owner.get(j as usize).copied().flatten() {
            let cover = &trace.covers[cid.0 as usize];
            if let Some(first) = cover.candidates.first() {
                total += first.cost_us;
            } else {
                total += (cover.span.start..cover.span.end)
                    .filter_map(|k| trace.nodes.get(k as usize))
                    .map(|node| profile.family_us.of(&node.op))
                    .sum::<f32>();
            }
            j = cover.span.end.max(j + 1);
        } else {
            if let Some(node) = trace.nodes.get(j as usize) {
                total += profile.family_us.of(&node.op);
            }
            j += 1;
        }
    }
    total
}

fn nodes(trace: &Trace, owner: &Owner, region: &Region) -> f32 {
    if trace.covers.is_empty() {
        #[allow(clippy::cast_precision_loss)]
        return region.nodes.len() as f32;
    }
    // Each root Cover counts as 1 launch rather than cover.span.len() launches.
    let mut launches = 0u32;
    let mut j = region.nodes.start;
    while j < region.nodes.end {
        launches += 1;
        if let Some(cid) = owner.get(j as usize).copied().flatten() {
            j = trace.covers[cid.0 as usize].span.end.max(j + 1);
        } else {
            j += 1;
        }
    }
    #[allow(clippy::cast_precision_loss)]
    {
        launches as f32
    }
}

pub(crate) fn lower(
    trace: &Trace,
    regions: &mut [Region],
    classes: &ClassTable,
    budget: &Budget,
    profile: &DeviceProfile,
) {
    let all = classes.classes.len();
    if all == 0 || regions.len() < 2 {
        return;
    }

    let owner = &poem_ir::cover::cover_of_node(&trace.covers, trace.nodes.len())[..];
    let mut claimed = vec![false; regions.len()];
    for group in switch_groups(trace, owner, regions, classes, budget, profile) {
        for (arm, &at) in group.members.iter().enumerate() {
            claimed[at] = true;
            regions[at].lowering = Lowering::Switch {
                merge: group.merge,
                #[allow(clippy::cast_possible_truncation)]
                arm: arm as u8,
                #[allow(clippy::cast_possible_truncation)]
                arms: group.members.len() as u8,
            };
        }
    }

    for (at, region) in regions.iter_mut().enumerate() {
        if claimed[at] {
            continue;
        }
        // A collective region (an expert exchange, a TP reduction, and any
        // collective the IR adds) must never be wrapped in a batch-class `If`
        // guard: its peers issue it whatever their batch (EP ranks execute
        // independent batches, including FireIdle) and would deadlock.
        if region.collective || region.ep_collective {
            continue;
        }
        if !region.windowed(all) {
            continue;
        }
        if !fat(trace, owner, region, profile) {
            continue;
        }
        if !profits(nodes(trace, owner, region), 1, profile) {
            continue;
        }
        region.lowering = Lowering::If;
    }
}

fn fat(trace: &Trace, owner: &Owner, region: &Region, profile: &DeviceProfile) -> bool {
    region_us(trace, owner, region, profile) >= profile.fat_region_us
}

fn profits(skipped: f32, arms: u8, profile: &DeviceProfile) -> bool {
    let paid = profile.cond_fixed_us + profile.cond_per_arm_us * f32::from(arms);
    skipped * profile.empty_launch_us > paid
}

struct Group {
    merge: ValueId,
    members: Vec<usize>,
}

fn switch_groups(
    trace: &Trace,
    owner: &Owner,
    regions: &[Region],
    classes: &ClassTable,
    budget: &Budget,
    profile: &DeviceProfile,
) -> Vec<Group> {
    let mut region_of = vec![usize::MAX; trace.nodes.len()];
    for (at, region) in regions.iter().enumerate() {
        for node in region.nodes.clone() {
            if let Some(slot) = region_of.get_mut(node as usize) {
                *slot = at;
            }
        }
    }
    let defines: Vec<usize> = trace
        .values
        .iter()
        .map(|decl| match decl.def {
            Def::Op(node) => region_of.get(node as usize).copied().unwrap_or(usize::MAX),
            _ => usize::MAX,
        })
        .collect();

    let mut groups = Vec::new();
    let mut taken = vec![false; regions.len()];
    for (value, decl) in trace.values.iter().enumerate() {
        let Def::Merge(arms) = &decl.def else {
            continue;
        };
        let merge = ValueId(value as u32);
        if arms.len() < 2 || arms.len() > usize::from(u8::MAX) {
            continue;
        }
        if !fire_exclusive(classes, merge, budget) {
            continue;
        }
        let members: Vec<usize> = arms
            .iter()
            .map(|(arm, _)| defines.get(arm.0 as usize).copied().unwrap_or(usize::MAX))
            .collect();
        if members.contains(&usize::MAX) {
            continue;
        }
        if members.windows(2).any(|pair| pair[1] != pair[0] + 1) {
            continue;
        }
        if members.iter().any(|&at| taken[at]) {
            continue;
        }
        let all = classes.classes.len();
        if !members.iter().all(|&at| {
            !regions[at].collective
                && !regions[at].ep_collective
                && regions[at].windowed(all)
                && fat(trace, owner, &regions[at], profile)
        }) {
            continue;
        }
        if !pairwise_disjoint(regions, &members) {
            continue;
        }
        let launches: f32 = members
            .iter()
            .map(|&at| nodes(trace, owner, &regions[at]))
            .sum();
        let widest = members
            .iter()
            .map(|&at| nodes(trace, owner, &regions[at]))
            .fold(0.0f32, f32::max);
        #[allow(clippy::cast_possible_truncation)]
        if !profits(launches - widest, members.len() as u8, profile) {
            continue;
        }
        for &at in &members {
            taken[at] = true;
        }
        groups.push(Group { merge, members });
    }
    groups
}

fn pairwise_disjoint(regions: &[Region], members: &[usize]) -> bool {
    for (at, &left) in members.iter().enumerate() {
        for &right in &members[at + 1..] {
            if !regions[left].mask.disjoint(&regions[right].mask) {
                return false;
            }
        }
    }
    true
}

fn fire_exclusive(classes: &ClassTable, merge: ValueId, budget: &Budget) -> bool {
    if budget.max_lanes <= 1 {
        return true;
    }
    let Some(arms) = classes.arms_of(merge) else {
        return false;
    };
    let mut seen: Option<u8> = None;
    for arm in arms.iter().flatten() {
        match seen {
            Some(held) if held != *arm => return false,
            _ => seen = Some(*arm),
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use poem_ir::{
        Collective, Def, Dim, Dtype, Guard, Node, Operation, RuntimeInput, Trace, Ty, ValueDecl,
        ValueId,
    };

    use crate::{Budget, DeviceProfile, Lowering, compile};

    fn guarded_ep_collective_trace() -> Trace {
        let mut trace = Trace {
            name: "ep_guard_test".into(),
            platform: poem_ir::Platform::Cuda,
            params: Vec::new(),
            caches: Vec::new(),
            values: Vec::new(),
            nodes: Vec::new(),
            outputs: Vec::new(),
            drafter: None,
            facts: poem_ir::Facts::default(),
            inputs: Vec::new(),
            covers: Vec::new(),
            cover_hints: Vec::new(),
            banks: Vec::new(),
            drafting: Default::default(),
            whole_tokens: Vec::new(),
            patches: None,
            ragged_axes: Vec::new(),
        };
        let mut add_val = |def: Def, rows: Dim, width: u64, dtype: Dtype| -> ValueId {
            let id = ValueId(trace.values.len() as u32);
            trace.values.push(ValueDecl {
                def,
                ty: Ty::Tensor {
                    shape: vec![rows, Dim::Const(width)],
                    dtype,
                },
            });
            id
        };
        let x = add_val(
            Def::Input(RuntimeInput::Tokens),
            Dim::Tokens,
            8,
            Dtype::Bf16,
        );
        let routes = add_val(
            Def::Input(RuntimeInput::Positions),
            Dim::Tokens,
            2,
            Dtype::I32,
        );
        let guard = Guard::Fact(0);

        let rows = add_val(Def::Op(0), Dim::Tokens, 8, Dtype::Bf16);
        let local = add_val(Def::Op(0), Dim::Tokens, 2, Dtype::I32);
        let origin = add_val(Def::Op(0), Dim::Tokens, 1, Dtype::I32);
        let counts = add_val(Def::Op(0), Dim::Const(4), 1, Dtype::I32);
        let dispatch = Collective::Dispatch {
            x,
            routes,
            weights: None,
            ep: 2,
            experts: 8,
            slots: 4,
            top_k: 2,
            layer: 0,
            comm: poem_ir::CommId(1),
            rows,
            local,
            row_weights: None,
            origin,
            counts,
        };
        assert!(dispatch.is_expert_exchange());
        trace.nodes.push(Node {
            op: Operation::Collective(dispatch),
            guard: guard.clone(),
        });

        let routed = add_val(Def::Op(1), Dim::TokensTimes(2), 8, Dtype::Bf16);
        let combine = Collective::Combine {
            y: rows,
            origin,
            local,
            ep: 2,
            top_k: 2,
            comm: poem_ir::CommId(1),
            routed,
        };
        assert!(combine.is_expert_exchange());
        trace.nodes.push(Node {
            op: Operation::Collective(combine),
            guard: guard.clone(),
        });

        // A second region on the complementary guard so both classes are active and lowering runs.
        let other = add_val(Def::Op(2), Dim::Tokens, 8, Dtype::Bf16);
        trace.nodes.push(Node {
            op: Operation::Elemwise(poem_ir::Elemwise::Cast { x, y: other }),
            guard: !guard.clone(),
        });

        let out = add_val(
            Def::Merge(vec![(rows, guard), (other, !Guard::Fact(0))]),
            Dim::Tokens,
            8,
            Dtype::Bf16,
        );
        trace.outputs.push(poem_ir::Output {
            name: "out".into(),
            value: out,
            grid: None,
            planes: Vec::new(),
        });
        trace
    }

    #[test]
    fn ep_collectives_are_never_wrapped_in_if_or_switch() {
        let trace = guarded_ep_collective_trace();
        // Force aggressive lowering so any eligible region would become If/Switch.
        let profile = DeviceProfile {
            fat_region_us: 0.0,
            cond_fixed_us: 0.0,
            cond_per_arm_us: 0.0,
            empty_launch_us: 100.0,
            ..DeviceProfile::default()
        };
        let compiled = compile(&trace, &Budget::new(1, 16), &profile).expect("compiles");
        assert!(crate::collectives_are_never_elided(&compiled));
        let ep_regions: Vec<_> = compiled
            .regions
            .iter()
            .filter(|r| r.ep_collective)
            .collect();
        assert!(!ep_regions.is_empty(), "expected EP collective region");
        for region in ep_regions {
            assert_eq!(region.lowering, Lowering::AlwaysLaunch);
        }
    }

    /// A TP `AllReduce` under a batch-class guard, beside a region on the
    /// complementary guard so both classes are active and lowering runs.
    fn guarded_tp_collective_trace() -> Trace {
        let mut trace = guarded_ep_collective_trace();
        trace.nodes.clear();
        trace.values.truncate(1);
        trace.outputs.clear();
        let mut add_val = |def: Def| -> ValueId {
            let id = ValueId(trace.values.len() as u32);
            trace.values.push(ValueDecl {
                def,
                ty: Ty::Tensor {
                    shape: vec![Dim::Tokens, Dim::Const(8)],
                    dtype: Dtype::Bf16,
                },
            });
            id
        };
        let x = ValueId(0);
        let guard = Guard::Fact(0);
        let h = add_val(Def::Op(0));
        let reduced = add_val(Def::Op(1));
        let other = add_val(Def::Op(2));
        let out = add_val(Def::Merge(vec![
            (reduced, guard.clone()),
            (other, !Guard::Fact(0)),
        ]));
        trace.nodes.push(Node {
            op: Operation::Elemwise(poem_ir::Elemwise::Cast { x, y: h }),
            guard: guard.clone(),
        });
        trace.nodes.push(Node {
            op: Operation::Collective(Collective::AllReduce {
                buf: h,
                comm: poem_ir::CommId::DEFAULT_TP,
                buf_out: reduced,
            }),
            guard: guard.clone(),
        });
        trace.nodes.push(Node {
            op: Operation::Elemwise(poem_ir::Elemwise::Cast { x, y: other }),
            guard: !guard,
        });
        trace.outputs.push(poem_ir::Output {
            name: "out".into(),
            value: out,
            grid: None,
            planes: Vec::new(),
        });
        trace
    }

    /// Every collective makes a collective region, which is never wrapped in a
    /// batch-class guard: a TP reduction as well as an EP exchange. A TP
    /// reduction is not an expert exchange.
    #[test]
    fn tp_collectives_are_collective_regions_never_wrapped() {
        let trace = guarded_tp_collective_trace();
        let profile = DeviceProfile {
            fat_region_us: 0.0,
            cond_fixed_us: 0.0,
            cond_per_arm_us: 0.0,
            empty_launch_us: 100.0,
            ..DeviceProfile::default()
        };
        let compiled = compile(&trace, &Budget::new(1, 16), &profile).expect("compiles");
        let tp_regions: Vec<_> = compiled.regions.iter().filter(|r| r.collective).collect();
        assert!(!tp_regions.is_empty(), "expected a collective region");
        for region in tp_regions {
            assert!(
                !region.ep_collective,
                "a TP reduction is not an expert exchange"
            );
            assert_eq!(region.lowering, Lowering::AlwaysLaunch);
        }
    }
}
