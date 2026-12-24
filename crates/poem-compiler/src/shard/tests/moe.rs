//! A routed MoE built by hand, qwen3-moe-like with a shared expert: a
//! router, gate and up selects over one route, a clamped SwiGLU (casts to
//! f32, `min` and `max` against filled bounds, silu, the product) weighed
//! by the route weights and cast back, the down select, and a combine with
//! a shared SwiGLU expert.

use poem_ir::{
    BinaryOp, Def, Dim, Dtype, Elemwise, Guard, Linear, Node, Operation, Param, RouteScore, Split,
    Trace, Ty, UnaryOp, ValueId,
};

use crate::fixture::Build;
use crate::shard::infer::{Experts, Policy};

pub(super) const HIDDEN: u64 = 64;
pub(super) const INNER: u64 = 64;
pub(super) const EXPERTS: u64 = 8;
pub(super) const TOP_K: u32 = 2;

/// What stands between the weighed unit and the down select.
#[derive(Clone, Copy, PartialEq)]
pub(super) enum Between {
    Nothing,
    /// A sigmoid, which maps zero to a half.
    Sigmoid,
    /// A sum with a value every rank holds whole.
    AddWhole,
}

/// The toy: `between` stands between the unit and the down select, and
/// `other_route` routes the up select by a second router of its own.
pub(super) fn toy(between: Between, other_route: bool) -> Trace {
    let mut t = Toy { b: Build::new() };
    let x = t.b.input(HIDDEN);
    let (routes, weights) = t.route(x, "router");
    let up_routes = if other_route {
        t.route(x, "router_up").0
    } else {
        routes
    };
    let gate = t.weight("experts.gate", &[EXPERTS, INNER, HIDDEN]);
    let up = t.weight("experts.up", &[EXPERTS, INNER, HIDDEN]);
    let down = t.weight("experts.down", &[EXPERTS, HIDDEN, INNER]);
    let g = t.select(x, gate, routes, INNER);
    let u = t.select(x, up, up_routes, INNER);
    let unit = t.glu(g, u, 7.0);
    let mut act = t.binary(unit, weights, BinaryOp::Mul);
    match between {
        Between::Nothing => {}
        Between::Sigmoid => act = t.unary(act, UnaryOp::Sigmoid),
        Between::AddWhole => {
            let one = t.fill(act, 1.0);
            act = t.binary(act, one, BinaryOp::Add);
        }
    }
    let act = t.cast(act, Dtype::Bf16);
    let routed = t.select(act, down, routes, HIDDEN);

    let s_gate = t.weight("shared.gate", &[INNER, HIDDEN]);
    let s_up = t.weight("shared.up", &[INNER, HIDDEN]);
    let s_down = t.weight("shared.down", &[HIDDEN, INNER]);
    let sg = t.matmul(x, s_gate, INNER);
    let su = t.matmul(x, s_up, INNER);
    let sa = t.glu(sg, su, 7.0);
    let sa = t.cast(sa, Dtype::Bf16);
    let shared = t.matmul(sa, s_down, HIDDEN);
    let y = t.node(Dim::Tokens, HIDDEN, Dtype::Bf16, |y| {
        Linear::WeightedSum {
            routed,
            weights: None,
            shared: Some(shared),
            y,
        }
        .into()
    });
    t.b.out(y);
    t.b.trace
}

/// `trace` split `world` ways, its routed experts cut as `experts`.
pub(super) fn split(mut trace: Trace, world: u32, experts: Experts) -> Trace {
    crate::shard::infer::resolve_with(&mut trace, world, Policy { experts });
    crate::shard::shard(trace, world).expect("the toy shards")
}

struct Toy {
    b: Build,
}

impl Toy {
    fn weight(&mut self, name: &str, shape: &[u64]) -> ValueId {
        let p = self.b.trace.params.len();
        self.b.trace.params.push(Param {
            name: name.to_string(),
            shape: shape.to_vec(),
            shard: Split::Inferred,
            dtype: Dtype::Bf16,
            layout: Default::default(),
            placement: Default::default(),
            experts: None,
            format: None,
        });
        let ty = Ty::Tensor {
            shape: shape.iter().map(|n| Dim::Const(*n)).collect(),
            dtype: Dtype::Bf16,
        };
        self.b.value(Def::Weight(p as u32), ty)
    }

    fn node(
        &mut self,
        rows: Dim,
        width: u64,
        dtype: Dtype,
        op: impl FnOnce(ValueId) -> Operation,
    ) -> ValueId {
        let at = self.b.trace.nodes.len() as u32;
        let y = self.b.value(
            Def::Op(at),
            Ty::Tensor {
                shape: vec![rows, Dim::Const(width)],
                dtype,
            },
        );
        self.b.trace.nodes.push(Node {
            op: op(y),
            guard: Guard::Always,
        });
        y
    }

    fn matmul(&mut self, act: ValueId, w: ValueId, width: u64) -> ValueId {
        self.node(Dim::Tokens, width, Dtype::Bf16, |y| {
            Linear::Matmul {
                act,
                w,
                input_scales: None,
                scales: None,
                quant: None,
                logits: false,
                y,
            }
            .into()
        })
    }

    /// A router's routes and weights over `x`.
    fn route(&mut self, x: ValueId, name: &str) -> (ValueId, ValueId) {
        let router = self.weight(name, &[EXPERTS, HIDDEN]);
        let logits = self.matmul(x, router, EXPERTS);
        let at = self.b.trace.nodes.len() as u32;
        let ty = |dtype| Ty::Tensor {
            shape: vec![Dim::Tokens, Dim::Const(u64::from(TOP_K))],
            dtype,
        };
        let routes = self.b.value(Def::Op(at), ty(Dtype::I32));
        let weights = self.b.value(Def::Op(at), ty(Dtype::F32));
        self.b.trace.nodes.push(Node {
            op: Linear::MoeRoute {
                ids: None,
                table: None,
                logits,
                bias: None,
                scale: None,
                hint: None,
                experts: EXPERTS as u32,
                top_k: TOP_K,
                score: RouteScore::Softmax,
                groups: None,
                routes,
                weights,
            }
            .into(),
            guard: Guard::Always,
        });
        (routes, weights)
    }

    fn select(&mut self, x: ValueId, bank: ValueId, routes: ValueId, width: u64) -> ValueId {
        self.node(Dim::TokensTimes(TOP_K), width, Dtype::Bf16, |y| {
            Linear::IndexedMatmul {
                x,
                bank,
                bias: None,
                routes,
                input_scales: None,
                quantized: false,
                quant: None,
                y,
            }
            .into()
        })
    }

    fn shape(&self, v: ValueId) -> (Dim, u64) {
        match &self.b.trace.values[v.0 as usize].ty {
            Ty::Tensor { shape, .. } => match shape[..] {
                [rows, Dim::Const(width)] => (rows, width),
                _ => unreachable!("rows of a fixed width"),
            },
            Ty::Struct(_) => unreachable!("a tensor"),
        }
    }

    fn unary(&mut self, x: ValueId, op: UnaryOp) -> ValueId {
        let (rows, width) = self.shape(x);
        self.node(rows, width, Dtype::F32, |y| {
            Elemwise::Unary { x, op, y }.into()
        })
    }

    fn binary(&mut self, x: ValueId, y: ValueId, op: BinaryOp) -> ValueId {
        let (rows, width) = self.shape(x);
        self.node(rows, width, Dtype::F32, |z| {
            Elemwise::Binary { x, y, op, z }.into()
        })
    }

    fn cast(&mut self, x: ValueId, dtype: Dtype) -> ValueId {
        let (rows, width) = self.shape(x);
        self.node(rows, width, dtype, |y| Elemwise::Cast { x, y }.into())
    }

    fn fill(&mut self, like: ValueId, value: f32) -> ValueId {
        let (rows, _) = self.shape(like);
        self.node(rows, 1, Dtype::F32, |y| {
            Elemwise::Fill {
                like,
                width: 1,
                value,
                y,
            }
            .into()
        })
    }

    /// `silu(min(gate, limit)) · min(max(up, -limit), limit)`, in f32.
    fn glu(&mut self, gate: ValueId, up: ValueId, limit: f32) -> ValueId {
        let gf = self.cast(gate, Dtype::F32);
        let uf = self.cast(up, Dtype::F32);
        let hi = self.fill(gf, limit);
        let gf = self.binary(gf, hi, BinaryOp::Min);
        let lo = self.fill(uf, -limit);
        let uf = self.binary(uf, lo, BinaryOp::Max);
        let uf = self.binary(uf, hi, BinaryOp::Min);
        let gated = self.unary(gf, UnaryOp::Silu);
        self.binary(gated, uf, BinaryOp::Mul)
    }
}
