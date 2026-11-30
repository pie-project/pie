use poem_ir::{Def, Linear, Operands, Operation, RowAxis, Trace, Ty, ValueId};

use crate::compiled::{Lowering, Phase, Region};
use crate::error::Error;
use crate::unit::node_axis;
use poem_ir::ClassTable;

#[cfg(test)]
pub(crate) fn coalesce(trace: &Trace, classes: &ClassTable) -> Result<Vec<Region>, Error> {
    coalesce_breaking(trace, classes, &std::collections::BTreeSet::new())
}

/// Whether `cover` unconditionally requires [`poem_ir::ExecCapability::EagerOnly`]
/// with no [`poem_ir::ExecCapability::CaptureSafe`] candidate or child fallback
/// (Axiom 4.1).
fn cover_forces_eager(trace: &Trace, cover: &poem_ir::Cover) -> bool {
    if cover.candidates.is_empty() {
        return false;
    }
    let has_capture_safe_cand = cover
        .candidates
        .iter()
        .any(|c| c.mode == poem_ir::ExecCapability::CaptureSafe);
    if has_capture_safe_cand {
        return false;
    }
    let has_unconditional_eager = cover.candidates.iter().any(|c| {
        c.mode == poem_ir::ExecCapability::EagerOnly
            && matches!(c.guard, poem_ir::RealizeGuard::Unconditional)
    });
    if !has_unconditional_eager {
        return false;
    }
    // If any nested child cover offers a CaptureSafe realization, capture can
    // descend the laminar tree rather than forcing the entire region eager.
    let child_has_capture_safe = cover.children.iter().any(|cid| {
        trace.covers.get(cid.0 as usize).is_some_and(|child| {
            child
                .candidates
                .iter()
                .any(|c| c.mode == poem_ir::ExecCapability::CaptureSafe)
        })
    });
    !child_has_capture_safe
}

/// [`coalesce`], a region also starting at each node of `breaks`.
pub(crate) fn coalesce_breaking(
    trace: &Trace,
    classes: &ClassTable,
    breaks: &std::collections::BTreeSet<u32>,
) -> Result<Vec<Region>, Error> {
    let mut regions: Vec<Region> = Vec::new();
    let mut outs: Vec<ValueId> = Vec::new();
    let mut open_axis: Option<RowAxis> = None;
    let mut open_is_p2p = false;
    let cover_of = poem_ir::cover::cover_of_node(&trace.covers, trace.nodes.len());
    let break_after = routed_breaks(trace, &cover_of);

    for (j, node) in trace.nodes.iter().enumerate() {
        let j = j as u32;
        let phase = phase_of(trace, node, &mut outs);
        let axis = node_axis(trace, j, node, &mut outs)?;
        // Every collective, whatever it synchronises (a TP reduction, an EP
        // exchange, or a pipeline Send/Recv), makes a collective region: its
        // peers issue it whatever their batch, so it never sits under a
        // batch-class guard. Each Send/Recv forms its own collective region
        // (a Cover boundary, never coalesced with adjacent compute, and never
        // a capture split by itself: device transports stay CaptureSafe while
        // host-staged transports mark EagerOnly at engine admission).
        let collective = matches!(node.op, Operation::Collective(_));
        let is_p2p = matches!(&node.op, Operation::Collective(c) if c.is_p2p());
        let ep_collective = matches!(&node.op, Operation::Collective(c) if c.is_expert_exchange());
        let eager_only = cover_of[j as usize]
            .and_then(|cid| trace.covers.get(cid.0 as usize))
            .is_some_and(|cover| cover_forces_eager(trace, cover));
        let mask = classes.node_mask[j as usize].clone();

        // A top-level Cover::span is indivisible: never break mid-cover, and
        // refuse any cover whose nodes disagree on execution phase or class mask.
        let same_cover = j > 0
            && cover_of[j as usize].is_some()
            && cover_of[j as usize] == cover_of[(j - 1) as usize];
        if same_cover
            && let Some(open) = regions.last()
            && (open.phase != phase || open.mask != mask)
        {
            return Err(Error::HeterogeneousCover {
                cover: cover_of[j as usize].expect("same_cover").0,
                node: j,
            });
        }
        let joins = same_cover
            || (!is_p2p
                && !open_is_p2p
                && (axis.is_none() || open_axis.is_none() || open_axis == axis)
                && !(j > 0 && break_after.contains(&(j - 1)))
                && !breaks.contains(&j));
        match regions.last_mut() {
            Some(open)
                if open.phase == phase
                    && open.mask == mask
                    && (same_cover || open.eager_only == eager_only)
                    && joins =>
            {
                open.nodes.end = j + 1;
                open.collective |= collective;
                open.ep_collective |= ep_collective;
                open.eager_only |= eager_only;
                open_axis = open_axis.or(axis);
                open.axis = open_axis;
            }
            _ => {
                regions.push(Region {
                    nodes: j..j + 1,
                    mask,
                    phase,
                    axis,
                    lowering: Lowering::AlwaysLaunch,
                    stream: 0,
                    wait: Vec::new(),
                    open: None,
                    close: None,
                    collective,
                    ep_collective,
                    eager_only,
                });
                open_axis = axis;
                open_is_p2p = is_p2p;
            }
        }
    }

    Ok(regions)
}

fn routed_breaks(
    trace: &Trace,
    cover_of: &[Option<poem_ir::CoverId>],
) -> std::collections::BTreeSet<u32> {
    let clamp_end = |at: u32| -> u32 {
        match cover_of.get(at as usize).copied().flatten() {
            Some(cid) => trace.covers[cid.0 as usize].span.end - 1,
            None => at,
        }
    };
    let mut breaks = std::collections::BTreeSet::new();
    let mut outs: Vec<ValueId> = Vec::new();
    let mut ins: Vec<ValueId> = Vec::new();
    for (r, node) in trace.nodes.iter().enumerate() {
        if !is_router(node) {
            continue;
        }
        breaks.insert(clamp_end(r as u32));
        outs.clear();
        node.op.outputs(&mut outs);
        let mut last: Option<u32> = None;
        for (k, later) in trace.nodes.iter().enumerate().skip(r + 1) {
            ins.clear();
            later.op.inputs(&mut ins);
            if ins.iter().any(|id| outs.contains(id)) {
                last = Some(k as u32);
            }
        }
        if let Some(last) = last {
            breaks.insert(clamp_end(last));
        }
    }
    breaks
}

pub(crate) fn is_router(node: &poem_ir::Node) -> bool {
    matches!(
        node.op,
        Operation::Linear(Linear::MoeRoute { score, .. })
            if score != poem_ir::RouteScore::Predict
    )
}

pub(crate) fn hoist(trace: &Trace, regions: &mut Vec<Region>) -> Result<(), Error> {
    hoistable(trace)?;
    if regions
        .iter()
        .skip_while(|region| region.phase == Phase::Prepare)
        .all(|region| region.phase == Phase::Capture)
    {
        return Ok(());
    }
    let mut hoisted: Vec<Region> = Vec::with_capacity(regions.len());
    hoisted.extend(
        regions
            .iter()
            .filter(|region| region.phase == Phase::Prepare)
            .cloned(),
    );
    hoisted.extend(
        regions
            .iter()
            .filter(|region| region.phase == Phase::Capture)
            .cloned(),
    );
    *regions = hoisted;
    Ok(())
}

fn hoistable(trace: &Trace) -> Result<(), Error> {
    let prepare: Vec<bool> = {
        let mut outs = Vec::new();
        trace
            .nodes
            .iter()
            .map(|node| phase_of(trace, node, &mut outs) == Phase::Prepare)
            .collect()
    };

    let mut inputs = Vec::new();
    let mut stack: Vec<ValueId> = Vec::new();
    let mut seen: Vec<bool> = vec![false; trace.values.len()];
    for (at, node) in trace.nodes.iter().enumerate() {
        if !prepare[at] {
            continue;
        }
        inputs.clear();
        node.op.inputs(&mut inputs);
        seen.iter_mut().for_each(|slot| *slot = false);
        stack.extend_from_slice(&inputs);
        while let Some(value) = stack.pop() {
            match seen.get_mut(value.0 as usize) {
                Some(slot) if !*slot => *slot = true,
                _ => continue,
            }
            match trace.values.get(value.0 as usize).map(|decl| &decl.def) {
                Some(Def::Op(by)) => {
                    if !prepare.get(*by as usize).copied().unwrap_or(false) {
                        return Err(Error::HoistBlocked {
                            node: at as u32,
                            value,
                            produced_by: *by,
                        });
                    }
                }
                Some(Def::Merge(arms)) => stack.extend(arms.iter().map(|(arm, _)| *arm)),
                _ => {}
            }
        }
    }
    Ok(())
}

fn phase_of(trace: &Trace, node: &poem_ir::Node, outs: &mut Vec<ValueId>) -> Phase {
    outs.clear();
    node.op.outputs(outs);
    let host = outs.iter().any(|v| {
        trace
            .values
            .get(v.0 as usize)
            .is_some_and(|decl| matches!(decl.ty, Ty::Struct(_)))
    });
    if host { Phase::Prepare } else { Phase::Capture }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixture::{Build, fact};
    use poem_ir::{Guard, resolve_classes};

    fn regions_of(b: &Build) -> Vec<Region> {
        let classes = resolve_classes(&b.trace).expect("the fixture plans resolve");
        coalesce(&b.trace, &classes).expect("the fixture coalesces")
    }

    #[test]
    fn region_every_case() {
        a_plan_build_over_an_activation_is_refused_rather_than_hoisted();
        a_plan_build_reading_a_merge_of_activations_is_refused_through_the_phi();
    }

    fn a_plan_build_over_an_activation_is_refused_rather_than_hoisted() {
        let mut b = Build::new();
        let x = b.input(4);
        let computed = b.op(x, 4, Guard::Always);
        let plan = b.prepare_over(computed, Guard::Always);
        let o = b.decode(computed, plan, Guard::Always);
        b.out(o);

        let mut regions = regions_of(&b);
        let stood = regions.clone();
        let refusal = hoist(&b.trace, &mut regions).expect_err("an activation blocks the hoist");
        assert_eq!(
            refusal,
            Error::HoistBlocked {
                node: 1,
                value: computed,
                produced_by: 0,
            },
        );
        assert_eq!(regions, stood, "a refused plan leaves the table untouched");
        assert!(refusal.to_string().contains("host work"));
    }

    fn a_plan_build_reading_a_merge_of_activations_is_refused_through_the_phi() {
        let mut b = Build::new();
        let x = b.input(4);
        let d = b.op(x, 4, fact(0));
        let p = b.op(x, 4, !fact(0));
        let m = b.merge(&[(d, fact(0)), (p, !fact(0))], 4);
        let plan = b.prepare_over(m, Guard::Always);
        let o = b.decode(m, plan, Guard::Always);
        b.out(o);

        let mut regions = regions_of(&b);
        let refusal = hoist(&b.trace, &mut regions).expect_err("the arms are activations too");
        assert!(matches!(refusal, Error::HoistBlocked { node: 2, .. }));
    }

    #[test]
    fn cover_with_mismatched_guard_or_phase_is_not_silently_merged() {
        let mut b = Build::new();
        let x = b.input(4);
        let y0 = b.op(x, 4, Guard::Always);
        let y1 = b.op(y0, 4, fact(0));
        let alt = b.op(y0, 4, !fact(0));
        let m = b.merge(&[(y1, fact(0)), (alt, !fact(0))], 4);
        b.out(m);
        b.trace.covers.push(poem_ir::Cover {
            span: 0..2,
            children: Vec::new(),
            ins: vec![x],
            outs: vec![y1],
            candidates: Vec::new(),
        });
        let classes = resolve_classes(&b.trace).expect("classes resolve");
        assert_ne!(
            classes.node_mask[0], classes.node_mask[1],
            "fixture must produce distinct class masks for Always vs fact(0)"
        );
        let err = coalesce(&b.trace, &classes)
            .expect_err("heterogeneous-guard cover must be rejected rather than merged");
        assert_eq!(err, Error::HeterogeneousCover { cover: 0, node: 1 });

        // Also verify mismatched execution phase (Capture + Prepare) inside one cover is rejected.
        let mut b2 = Build::new();
        let x2 = b2.input(4);
        let c0 = b2.op(x2, 4, Guard::Always);
        let p1 = b2.prepare_over(c0, Guard::Always);
        let o2 = b2.decode(c0, p1, Guard::Always);
        b2.out(o2);
        b2.trace.covers.push(poem_ir::Cover {
            span: 0..2,
            children: Vec::new(),
            ins: vec![x2],
            outs: vec![c0, p1],
            candidates: Vec::new(),
        });
        let classes2 = resolve_classes(&b2.trace).expect("classes2 resolve");
        let err2 = coalesce(&b2.trace, &classes2)
            .expect_err("heterogeneous-phase cover must be rejected rather than merged");
        assert_eq!(err2, Error::HeterogeneousCover { cover: 0, node: 1 });
    }

    #[test]
    fn eager_only_cover_marks_region_eager_unless_capture_safe_fallback_exists() {
        use poem_ir::{
            Binding, BindingId, Cover, CoverId, ExecCapability, Realization, RealizeGuard,
        };

        // 1. Unconditional EagerOnly with no CaptureSafe fallback -> region.eager_only == true.
        let mut b = Build::new();
        let x = b.input(4);
        let y0 = b.op(x, 4, Guard::Always);
        let y1 = b.op(y0, 4, Guard::Always);
        let y2 = b.op(y1, 4, Guard::Always);
        b.out(y2);
        b.trace.covers.push(Cover {
            span: 1..2,
            children: Vec::new(),
            ins: vec![y0],
            outs: vec![y1],
            candidates: vec![Realization {
                guard: RealizeGuard::Unconditional,
                mode: ExecCapability::EagerOnly,
                binding: Binding::Pack(BindingId(0)),
                may_decline: false,
                scratch: Default::default(),
                aliases: Vec::new(),
                layout_reqs: Vec::new(),
                synth: None,
                call: None,
                cost_us: 1.0,
            }],
        });
        let regions = regions_of(&b);
        assert_eq!(regions.len(), 3, "eager cover splits into its own region");
        assert!(!regions[0].eager_only);
        assert!(regions[1].eager_only);
        assert!(!regions[2].eager_only);

        // 2. Adding a CaptureSafe child or fallback candidate keeps the region capturable!
        b.trace.covers[0].candidates.push(Realization {
            guard: RealizeGuard::Unconditional,
            mode: ExecCapability::CaptureSafe,
            binding: Binding::Pack(BindingId(1)),
            may_decline: false,
            scratch: Default::default(),
            aliases: Vec::new(),
            layout_reqs: Vec::new(),
            synth: None,
            call: None,
            cost_us: 1.5,
        });
        let regions_fallback = regions_of(&b);
        assert!(
            regions_fallback.iter().all(|r| !r.eager_only),
            "cover with CaptureSafe fallback must stay capturable"
        );

        // 3. EagerOnly parent with CaptureSafe child cover also stays capturable via descent.
        let mut b3 = Build::new();
        let x3 = b3.input(4);
        let a = b3.op(x3, 4, Guard::Always);
        let c = b3.op(a, 4, Guard::Always);
        b3.out(c);
        b3.trace.covers = vec![
            Cover {
                span: 0..2,
                children: vec![CoverId(1)],
                ins: vec![x3],
                outs: vec![c],
                candidates: vec![Realization {
                    guard: RealizeGuard::Unconditional,
                    mode: ExecCapability::EagerOnly,
                    binding: Binding::Pack(BindingId(0)),
                    may_decline: false,
                    scratch: Default::default(),
                    aliases: Vec::new(),
                    layout_reqs: Vec::new(),
                    synth: None,
                    call: None,
                    cost_us: 1.0,
                }],
            },
            Cover {
                span: 0..1,
                children: vec![],
                ins: vec![x3],
                outs: vec![a],
                candidates: vec![Realization {
                    guard: RealizeGuard::Unconditional,
                    mode: ExecCapability::CaptureSafe,
                    binding: Binding::Pack(BindingId(1)),
                    may_decline: false,
                    scratch: Default::default(),
                    aliases: Vec::new(),
                    layout_reqs: Vec::new(),
                    synth: None,
                    call: None,
                    cost_us: 1.2,
                }],
            },
        ];
        let regions3 = regions_of(&b3);
        assert!(regions3.iter().all(|r| !r.eager_only));
    }

    #[test]
    fn send_and_recv_each_form_a_standalone_capture_safe_collective_region() {
        use poem_ir::{Collective, CommId, Dim, Dtype, Elemwise, Guard, Operation, Ty, UnaryOp};

        let mut b = Build::new();
        let x = b.input(4);
        let a = b.op(x, 4, Guard::Always);
        // Emit a Send and a Recv surrounded by ordinary compute nodes under the same guard.
        b.trace.nodes.push(poem_ir::Node {
            op: Operation::Collective(Collective::Send {
                x: a,
                comm: CommId(100),
                dst_stage: 1,
                tag: 0,
            }),
            guard: Guard::Always,
            layer: None,
        });
        let r = ValueId(b.trace.values.len() as u32);
        b.trace.values.push(poem_ir::ValueDecl {
            def: poem_ir::Def::Op(b.trace.nodes.len() as u32),
            ty: Ty::Tensor {
                dtype: Dtype::Bf16,
                shape: vec![Dim::Tokens, Dim::Const(4)],
            },
        });
        b.trace.nodes.push(poem_ir::Node {
            op: Operation::Collective(Collective::Recv {
                comm: CommId(100),
                src_stage: 0,
                tag: 0,
                y: r,
            }),
            guard: Guard::Always,
            layer: None,
        });
        let y = ValueId(b.trace.values.len() as u32);
        b.trace.values.push(poem_ir::ValueDecl {
            def: poem_ir::Def::Op(b.trace.nodes.len() as u32),
            ty: Ty::Tensor {
                dtype: Dtype::Bf16,
                shape: vec![Dim::Tokens, Dim::Const(4)],
            },
        });
        b.trace.nodes.push(poem_ir::Node {
            op: Operation::Elemwise(Elemwise::Unary {
                x: r,
                op: UnaryOp::Abs,
                y,
            }),
            guard: Guard::Always,
            layer: None,
        });
        b.out(y);

        let regions = regions_of(&b);
        assert_eq!(regions.len(), 4, "compute | Send | Recv | compute");
        assert!(!regions[0].collective);
        assert_eq!(regions[1].nodes, 1..2);
        assert!(regions[1].collective);
        assert!(!regions[1].ep_collective);
        assert!(!regions[1].eager_only);
        assert_eq!(regions[2].nodes, 2..3);
        assert!(regions[2].collective);
        assert!(!regions[2].ep_collective);
        assert!(!regions[2].eager_only);
        assert!(!regions[3].collective);
    }
}
