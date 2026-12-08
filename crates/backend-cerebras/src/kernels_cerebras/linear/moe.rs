//! Routed experts in the unit regime (`stream::moe`): the gated sum of every expert, lowered into
//! steps every unit already runs (the router a printed region, the gate spread over each
//! expert's columns by a constant matvec, the banks' gate, up and down one matvec each as a
//! weight view lays them, the gated activation a region). No CSL of its own.

use std::collections::BTreeMap;

use poem_ir::{Dtype, Linear, Operation, ValueId};

use crate::kernels_cerebras::compile::stream::unit::{Cols, Lowering, Side, Step, View, side_of};
use crate::kernels_cerebras::kernel::{Kernel, R, Source, UnitKernel};

/// Routed experts.
pub struct Moe;

/// The registry's routed experts.
pub static MOE: Moe = Moe;

impl Kernel for Moe {
    fn name(&self) -> &'static str {
        "linear.moe"
    }

    fn ops(&self) -> &'static [&'static str] {
        &["linear.moe_route", "linear.indexed_matmul"]
    }

    fn sources(&self) -> &'static [Source] {
        &[]
    }

    fn unit(&self) -> Option<&dyn UnitKernel> {
        Some(self)
    }
}

impl UnitKernel for Moe {
    /// Routed experts: their gated sum over every expert, as matvecs and regions.
    fn lower(&self, cx: &mut Lowering, at: u32) -> R<bool> {
        let name = cx.name;
        let refuse = |at: u32, what: String| format!("{name}: node {at}: {what}");
        let Lowering {
            r,
            nodes,
            steps,
            sides,
            skip,
            routed,
            ..
        } = cx;
        let r = *r;
        let nodes: &[u32] = nodes;
        let trace = r.trace;
        match &trace.nodes[at as usize].op {
            // routed experts: their gated sum over every expert ([`crate::kernels_cerebras::compile::stream::moe`])
            // (lowered where its first select comes: its input made by then)
            Operation::Linear(Linear::MoeRoute { .. }) => {
                let g = crate::kernels_cerebras::compile::stream::moe::group(trace, at, nodes)
                    .map_err(|e| refuse(at, e))?;
                skip.extend(g.nodes[2..].iter().copied());
                routed.insert(g.nodes[1], g);
            }
            Operation::Linear(Linear::IndexedMatmul { routes, .. })
                if routed.contains_key(&at)
                    || orphan(trace, nodes, *routes).is_some() =>
            {
                use crate::kernels_cerebras::compile::stream::moe::{Kind, synth};
                use crate::kernels_cerebras::compile::stream::moe::Act;
                let g = match routed.remove(&at) {
                    Some(g) => g,
                    // (a route another unit holds, its logits this one's: its group read here)
                    None => {
                        let p = orphan(trace, nodes, *routes).unwrap_or_else(|| unreachable!());
                        let mut with: Vec<u32> = vec![p];
                        with.extend(nodes.iter().copied());
                        let g = crate::kernels_cerebras::compile::stream::moe::group(trace, p, &with)
                            .map_err(|e| refuse(at, e))?;
                        if g.nodes[1] != at {
                            return Err(refuse(at, "a select before its route's first".into()));
                        }
                        skip.extend(g.nodes[2..].iter().copied());
                        g
                    }
                };
                let at = g.route;
                let l = r.cols(g.logits);
                let gs = side_of(sides, l).ok_or_else(|| {
                    refuse(at, "linear.moe_route reads logits no root has".into())
                })?;
                let (e, ei, h) = (g.experts, g.experts * g.inter, g.hidden);
                let gate = synth(at, Kind::Gate);
                steps.push(Step::Region {
                    side: gs,
                    chain: crate::kernels_cerebras::compile::stream::moe::router(trace, &g)
                        .map_err(|e| refuse(at, e))?,
                });
                sides.insert(gate, gs);
                // the experts' columns over the column roots (the most PEs), from the rows: the
                // gate and the layer's input on the rows, moved there where they are not
                let (rows, o) = (Side::Row, Side::Col);
                let to_rows = |steps: &mut Vec<Step>,
                               sides: &mut BTreeMap<ValueId, Side>,
                               c: Cols,
                               from: Side,
                               kind: Kind,
                               x32: bool,
                               round: bool| {
                    if from == rows {
                        return c;
                    }
                    let moved = synth(at, kind);
                    steps.push(Step::Matvec {
                        node: at,
                        from,
                        input: c,
                        weight: ValueId(crate::kernels_cerebras::compile::stream::host::UNIT),
                        view: View::Plain,
                        output: moved,
                        k: c.width,
                        n: c.width,
                        x32,
                        round,
                    });
                    sides.insert(moved, rows);
                    Cols {
                        base: moved,
                        from: 0,
                        width: c.width,
                    }
                };
                let gin = to_rows(
                    steps,
                    sides,
                    Cols {
                        base: gate,
                        from: 0,
                        width: e,
                    },
                    gs,
                    Kind::GateRows,
                    true,
                    false,
                );
                let spread = synth(at, Kind::Spread);
                steps.push(Step::Matvec {
                    node: at,
                    from: rows,
                    input: gin,
                    weight: ValueId(crate::kernels_cerebras::compile::stream::host::UNIT),
                    view: View::Spread { rep: g.inter },
                    output: spread,
                    k: e,
                    n: ei,
                    x32: true,
                    round: false,
                });
                sides.insert(spread, o);
                let xc = r.cols(g.x);
                let xs = side_of(sides, xc).ok_or_else(|| {
                    refuse(at, "linear.moe_select reads a value no root has".into())
                })?;
                let xin = to_rows(
                    steps,
                    sides,
                    xc,
                    xs,
                    Kind::Input,
                    r.dtype(g.x) == Some(Dtype::F32),
                    r.round(g.x),
                );
                let narrow = r.dtype(synth(at, Kind::Gates)).unwrap_or(Dtype::Bf16);
                // (a non-gated activation's experts: their ups alone; a lone head's: none, its
                // input tiled over the experts in their place, a matvec of constant ones)
                let banks: Vec<(Kind, (ValueId, u32, u32))> = if g.act == Act::Head {
                    steps.push(Step::Matvec {
                        node: at,
                        from: rows,
                        input: xin,
                        weight: ValueId(crate::kernels_cerebras::compile::stream::host::UNIT),
                        view: View::Regroup {
                            ostride: h,
                            istride: 0,
                            len: h,
                        },
                        output: synth(at, Kind::Ups),
                        k: h,
                        n: ei,
                        x32: r.dtype(g.x) == Some(Dtype::F32),
                        round: true,
                    });
                    sides.insert(synth(at, Kind::Ups), o);
                    Vec::new()
                } else {
                    g.gate
                        .map(|gt| (Kind::Gates, gt))
                        .into_iter()
                        .chain([(Kind::Ups, g.up)])
                        .collect()
                };
                for (kind, (bank, stride, off)) in banks {
                    steps.push(Step::Matvec {
                        node: at,
                        from: rows,
                        input: xin,
                        weight: bank,
                        view: View::Rows {
                            block: g.inter,
                            stride,
                            off,
                        },
                        output: synth(at, kind),
                        k: h,
                        n: ei,
                        x32: r.dtype(g.x) == Some(Dtype::F32),
                        round: true,
                    });
                    sides.insert(synth(at, kind), o);
                }
                steps.push(Step::Region {
                    side: o,
                    chain: crate::kernels_cerebras::compile::stream::moe::activation(&g, narrow)
                        .map_err(|e| refuse(at, e))?,
                });
                let acts = synth(at, Kind::Acts);
                sides.insert(acts, o);
                steps.push(Step::Matvec {
                    node: at,
                    from: o,
                    input: Cols {
                        base: acts,
                        from: 0,
                        width: ei,
                    },
                    weight: g.down,
                    view: View::Blocks { block: g.inter },
                    output: g.y,
                    k: ei,
                    n: if g.act == Act::Head {
                        r.width(g.y)
                    } else {
                        h
                    },
                    x32: false,
                    round: r.round(g.y),
                });
                sides.insert(g.y, rows);
            }
            _ => return Ok(false),
        }
        Ok(true)
    }
}

/// The route of `routes` where no node of `nodes` makes it (a route the partition left in
/// another unit, or in none).
fn orphan(trace: &poem_ir::Trace, nodes: &[u32], routes: ValueId) -> Option<u32> {
    let p = trace.nodes.iter().position(|n| {
        matches!(&n.op, Operation::Linear(Linear::MoeRoute { routes: r, .. }) if *r == routes)
    })? as u32;
    (!nodes.contains(&p)).then_some(p)
}
