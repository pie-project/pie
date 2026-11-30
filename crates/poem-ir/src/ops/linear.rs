use serde::{Deserialize, Serialize};

use crate::Op;
use crate::value::ValueId;

/// The precision a product quantizes its bf16 activations to before reading
/// a weight's codes: a property of the weight's deployment (`nvfp4a4`,
/// `mxfp4a8`); activations stay bf16 between products.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ActQuant {
    /// NVFP4: e2m1 under an e4m3 scale a 16, the scales under the static
    /// global `1 / input_scale` the weight's `.input_scales` plane holds (one
    /// an expert, or one for a projection).
    Nvfp4,
    /// e4m3 under a scale a `gran` (1x128 blocks, or 32). The engine picks
    /// the scale's form: ue8m0 (`2^ceil(log2(amax / 448))`, DeepSeek's) or
    /// f32 (`amax / 448`, transformers' and vLLM's against f32 weight
    /// factors), whichever its matrix cores take.
    E4m3 { gran: u32 },
}

impl ActQuant {
    /// The K one scale covers.
    #[must_use]
    pub const fn gran(self) -> u32 {
        match self {
            Self::Nvfp4 => 16,
            Self::E4m3 { gran } => gran,
        }
    }

    /// Whether the scales sit under a static global the weight states.
    #[must_use]
    pub const fn global(self) -> bool {
        matches!(self, Self::Nvfp4)
    }
}

/// How a [`Linear::MoeRoute`] scores and weighs its experts.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum RouteScore {
    /// Softmax over the experts (times `scale`, a per-expert gain, where given).
    Softmax,
    /// Sigmoid scores, the top-k's weights renormalized where stated, then
    /// times `scaling`.
    Sigmoid { renormalize: bool, scaling: f32 },
    /// Sigmoid scores, with `sink` slots past the `top_k` routed ones (its
    /// routes and weights are `top_k + sink` wide).
    SigmoidSink { sink: u32, scaling: f32 },
    /// `sqrt(softplus(x))` scores (DeepSeek-V4).
    SqrtSoftplus { renormalize: bool, scaling: f32 },
    /// The routes a biased pick predicts; its weights are not read.
    Predict,
    /// Experts looked up by token id in `table` (`vocab` rows), weighted by
    /// their scores of `logits`.
    Hash {
        vocab: u32,
        renormalize: bool,
        scaling: f32,
    },
}

/// The gate's activation a [`Linear::Glu`] applies.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum GluAct {
    /// `silu(gate) · up`.
    Swiglu,
    /// GPT-OSS's: `gate · sigmoid(alpha · gate) · (up + 1)`.
    SwigluAlpha { alpha: f32 },
    /// `gelu_tanh(gate) · up`.
    GegluTanh,
    /// `situ_beta(gate) · up`, `up` capped at `up_cap` where stated.
    Situ { beta: f32, up_cap: Option<f32> },
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Op)]
#[op(group = "linear")]
pub enum Linear {
    /// `act · wᵀ`. `quant` states the precision `act` is quantized to
    /// before it meets `w`'s codes (under `input_scales`, the weight's static
    /// global, when the format has one; `scales` the weight's block scales
    /// when they are a plane of their own beside raw codes, `fp8b128`), else
    /// the product runs at the activations' own precision. `logits` marks the
    /// vocabulary's head, which backends tile and gather as its own product.
    Matmul {
        #[input]
        act: ValueId,
        #[input]
        w: ValueId,
        #[input(F32)]
        input_scales: Option<ValueId>,
        #[input]
        scales: Option<ValueId>,
        quant: Option<ActQuant>,
        logits: bool,
        #[output]
        y: ValueId,
    },
    RelBias {
        #[input]
        x: ValueId,
        #[input]
        w: ValueId,
        heads: u32,
        d_rel: u32,
        extent: u32,
        #[output(F32)]
        y: ValueId,
    },
    /// Multi-slot indexed projection over a [`crate::Def::Bank`] (`act`, `bank`,
    /// `slot_ids: [rows, top_k]` with optional per-slot `weights`). Unifies
    /// streamed Tier-2 MoE experts and dynamic Multi-LoRA/DoRA/Steering bundles
    /// (zero kernel launches when all `slot_ids < 0`).
    MatmulIndexed {
        #[input]
        act: ValueId,
        #[input]
        bank: ValueId,
        #[input(I32)]
        slot_ids: ValueId,
        #[input(F32)]
        weights: Option<ValueId>,
        top_k: u32,
        #[output]
        y: ValueId,
    },
    /// A token's `top_k` of `experts`: each expert's score of `logits`
    /// (`bias` added before the pick where given, `scale` the per-expert gain
    /// or post-scale, `hint` an earlier pick to keep), the picked experts in
    /// `routes` and their weights; a hashed route reads its experts from
    /// `table` at the token's id instead.
    MoeRoute {
        #[input(I32)]
        ids: Option<ValueId>,
        #[input]
        table: Option<ValueId>,
        #[input]
        logits: ValueId,
        #[input]
        bias: Option<ValueId>,
        #[input]
        scale: Option<ValueId>,
        #[input]
        hint: Option<ValueId>,
        experts: u32,
        top_k: u32,
        score: RouteScore,
        #[output(I32)]
        routes: ValueId,
        #[output(F32)]
        weights: ValueId,
    },
    GroupRoutes {
        groups: u32,
        #[output(I32)]
        routes: ValueId,
    },
    MatmulGrouped {
        #[input]
        x: ValueId,
        #[input]
        w: ValueId,
        #[input(I32)]
        routes: ValueId,
        groups: u32,
        #[output]
        y: ValueId,
    },
    /// Each routed row of `x` times its expert's plane of `bank` (`bias`
    /// added where given): a plain bank, or a `quantized` one (codes and
    /// their planes), whose routes are quantized as `quant` states first
    /// where it does, each under its expert's `input_scales` when the format
    /// has a static global.
    MoeSelect {
        #[input]
        x: ValueId,
        #[input]
        bank: ValueId,
        #[input]
        bias: Option<ValueId>,
        #[input(I32)]
        routes: ValueId,
        #[input(F32)]
        input_scales: Option<ValueId>,
        quantized: bool,
        quant: Option<ActQuant>,
        #[output]
        y: ValueId,
    },
    /// Each token's routed rows summed in f32, each times its f32 `weights`
    /// where given (else already weighted), plus its `shared` row where
    /// given, rounded once.
    MoeCombine {
        #[input]
        routed: ValueId,
        #[input(F32)]
        weights: Option<ValueId>,
        #[input]
        shared: Option<ValueId>,
        #[output]
        y: ValueId,
    },
    LoraCorrect {
        #[input]
        x: ValueId,
        #[input]
        bank_a: ValueId,
        #[input]
        bank_b: ValueId,
        #[input(I32)]
        routes: ValueId,
        #[input]
        y: ValueId,
        #[output(alias = y)]
        y_out: ValueId,
    },
    /// Batched head-wise contraction (`ops.einsum` with non-empty batch axis `B`):
    /// `y[t, h, n] = sum_k act[t, h, k] * w[h, n, k]` (`w_transposed = true`) or
    /// `sum_k act[t, h, k] * w[h, k, n]` (`w_transposed = false`). Shards via `Rule::Heads`.
    BatchedMatmul {
        #[input]
        act: ValueId,
        #[input]
        w: ValueId,
        heads: u32,
        k: u32,
        n: u32,
        w_transposed: bool,
        #[output]
        y: ValueId,
    },
}

/// Decoded operands of the pure-math `glu` expansion (packed via
/// `Gather::SplitRows` or separate `(gate, up)` planes, optional `limit` clamp,
/// any [`GluAct`], optional per-row f32 `weights`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GluMatch {
    pub packed: Option<ValueId>,
    pub gate: Option<ValueId>,
    pub up: Option<ValueId>,
    pub weights: Option<ValueId>,
    pub intermediate: u32,
    pub act: GluAct,
    pub limit: Option<f32>,
    pub y: ValueId,
}

fn decode_glu_act(
    nodes: &[crate::Node],
    gf: ValueId,
) -> Option<(usize, GluAct, ValueId)> {
    use crate::{BinaryOp, Elemwise, Operation, UnaryOp};
    match &nodes.first()?.op {
        Operation::Elemwise(Elemwise::Unary {
            x,
            op: UnaryOp::Silu,
            y,
        }) if *x == gf => Some((1, GluAct::Swiglu, *y)),
        Operation::Elemwise(Elemwise::Unary {
            x,
            op: UnaryOp::Gelu { tanh: true },
            y,
        }) if *x == gf => Some((1, GluAct::GegluTanh, *y)),
        Operation::Elemwise(Elemwise::Fill {
            like,
            width: 1,
            value: p0,
            y: f0,
        }) if *like == gf => {
            // Distinguish `SwigluAlpha` (4 nodes) vs `Situ` (7 nodes).
            if let Some(
                [
                    crate::Node {
                        op:
                            Operation::Elemwise(Elemwise::Binary {
                                x: m0,
                                y: m1,
                                op: BinaryOp::Mul,
                                z: ga,
                            }),
                        ..
                    },
                    crate::Node {
                        op:
                            Operation::Elemwise(Elemwise::Unary {
                                x: s_in,
                                op: UnaryOp::Sigmoid,
                                y: s,
                            }),
                        ..
                    },
                    crate::Node {
                        op:
                            Operation::Elemwise(Elemwise::Binary {
                                x: g0,
                                y: g1,
                                op: BinaryOp::Mul,
                                z: gated,
                            }),
                        ..
                    },
                ],
            ) = nodes.get(1..4)
                && *m0 == gf
                && *m1 == *f0
                && *s_in == *ga
                && *g0 == gf
                && *g1 == *s
            {
                Some((4, GluAct::SwigluAlpha { alpha: *p0 }, *gated))
            } else if let Some(
                [
                    crate::Node {
                        op:
                            Operation::Elemwise(Elemwise::Fill {
                                like: l1,
                                width: 1,
                                value: _,
                                y: ib,
                            }),
                        ..
                    },
                    crate::Node {
                        op:
                            Operation::Elemwise(Elemwise::Binary {
                                x: m0,
                                y: m1,
                                op: BinaryOp::Mul,
                                z: gb,
                            }),
                        ..
                    },
                    crate::Node {
                        op:
                            Operation::Elemwise(Elemwise::Act {
                                s: None,
                                x: t_in,
                                act: crate::ActFn::Tanh,
                                scale: None,
                                x_out: t,
                            }),
                        ..
                    },
                    crate::Node {
                        op:
                            Operation::Elemwise(Elemwise::Binary {
                                x: b0,
                                y: b1,
                                op: BinaryOp::Mul,
                                z: bt,
                            }),
                        ..
                    },
                    crate::Node {
                        op:
                            Operation::Elemwise(Elemwise::Unary {
                                x: s_in,
                                op: UnaryOp::Sigmoid,
                                y: s,
                            }),
                        ..
                    },
                    crate::Node {
                        op:
                            Operation::Elemwise(Elemwise::Binary {
                                x: gs0,
                                y: gs1,
                                op: BinaryOp::Mul,
                                z: gated,
                            }),
                        ..
                    },
                ],
            ) = nodes.get(1..7)
                && *l1 == gf
                && *m0 == gf
                && *m1 == *ib
                && *t_in == *gb
                && *b0 == *f0
                && *b1 == *t
                && *s_in == gf
                && *gs0 == *bt
                && *gs1 == *s
            {
                Some((
                    7,
                    GluAct::Situ {
                        beta: *p0,
                        up_cap: None,
                    },
                    *gated,
                ))
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Decodes a pure-math `glu` expansion starting at `nodes[0]`, returning
/// `(consumed_nodes, GluMatch)`.
///
/// Accepts both adjacent casts (`[Cast(gate), Cast(up), Act(gf), ...]`) and
/// interleaved casts (`[Cast(gate), Act(gf), Cast(up), ...]`, which arise when
/// a DAG pattern match orders the `up` cast after the gate activation).
#[must_use]
pub fn decode_glu_prefix(
    nodes: &[crate::Node],
    values: &[crate::ValueDecl],
) -> Option<(usize, GluMatch)> {
    use crate::{BinaryOp, Dim, Elemwise, Gather, Operation, Ty};
    let mut i = 0usize;
    let (packed, known_gate, known_up, known_w) = match &nodes.get(i)?.op {
        Operation::Gather(Gather::SplitRows {
            x,
            width,
            left,
            right,
        }) => {
            i += 1;
            (Some(*x), Some(*left), Some(*right), Some(*width))
        }
        _ => (None, None, None, None),
    };

    let Operation::Elemwise(Elemwise::Cast { x: c0_in, y: c0_out }) = nodes.get(i)?.op else {
        return None;
    };

    let (gate, up, uf, mut act, gated, limit) =
        if let Some(crate::Node {
            op: Operation::Elemwise(Elemwise::Cast { x: c1_in, y: c1_out }),
            ..
        }) = nodes.get(i + 1)
        {
            // Adjacent casts: `[Cast(gate), Cast(up), (opt limit), Act(gf), ...]`.
            let (gate, mut gf, up, mut uf) = if let (Some(g), Some(u)) = (known_gate, known_up) {
                if c0_in == g && *c1_in == u {
                    (g, c0_out, u, *c1_out)
                } else if c0_in == u && *c1_in == g {
                    (g, *c1_out, u, c0_out)
                } else {
                    return None;
                }
            } else {
                let next_uses_c1 = match nodes.get(i + 2).map(|n| &n.op) {
                    Some(Operation::Elemwise(Elemwise::Unary { x, .. })) => *x == *c1_out,
                    Some(Operation::Elemwise(Elemwise::Fill { like, .. })) => *like == *c1_out,
                    _ => false,
                };
                if next_uses_c1 {
                    (*c1_in, *c1_out, c0_in, c0_out)
                } else {
                    (c0_in, c0_out, *c1_in, *c1_out)
                }
            };
            i += 2;

            // Optional `limit` clamp: `min(gf, lim)` and `clamp(uf, -lim, lim)`.
            let mut limit = None;
            if let Some(
                [
                    crate::Node {
                        op:
                            Operation::Elemwise(Elemwise::Fill {
                                like: fl0,
                                width: 1,
                                value: lim,
                                y: hi,
                            }),
                        ..
                    },
                    crate::Node {
                        op:
                            Operation::Elemwise(Elemwise::Binary {
                                x: mn0,
                                y: mn1,
                                op: BinaryOp::Min,
                                z: gf1,
                            }),
                        ..
                    },
                    crate::Node {
                        op:
                            Operation::Elemwise(Elemwise::Fill {
                                like: fl1,
                                width: 1,
                                value: neg_lim,
                                y: lo,
                            }),
                        ..
                    },
                    crate::Node {
                        op:
                            Operation::Elemwise(Elemwise::Binary {
                                x: mx0,
                                y: mx1,
                                op: BinaryOp::Max,
                                z: uf1,
                            }),
                        ..
                    },
                    crate::Node {
                        op:
                            Operation::Elemwise(Elemwise::Binary {
                                x: umn0,
                                y: umn1,
                                op: BinaryOp::Min,
                                z: uf2,
                            }),
                        ..
                    },
                ],
            ) = nodes.get(i..i + 5)
                && *fl0 == gf
                && *mn0 == gf
                && *mn1 == *hi
                && *fl1 == uf
                && (*neg_lim + *lim).abs() <= 1e-6 * lim.abs().max(1.0)
                && *mx0 == uf
                && *mx1 == *lo
                && *umn0 == *uf1
                && *umn1 == *hi
            {
                gf = *gf1;
                uf = *uf2;
                limit = Some(*lim);
                i += 5;
            }

            let (act_len, act, gated) = decode_glu_act(&nodes[i..], gf)?;
            i += act_len;
            (gate, up, uf, act, gated, limit)
        } else {
            // Interleaved cast: `[Cast(gate), (opt gate_clamp), Act(gf), Cast(up), (opt up_clamp), ...]`.
            if known_gate.is_some_and(|g| g != c0_in) {
                return None;
            }
            let gate = c0_in;
            let mut gf = c0_out;
            i += 1;

            let mut gate_lim = None;
            if let Some(
                [
                    crate::Node {
                        op:
                            Operation::Elemwise(Elemwise::Fill {
                                like: fl0,
                                width: 1,
                                value: lim,
                                y: hi,
                            }),
                        ..
                    },
                    crate::Node {
                        op:
                            Operation::Elemwise(Elemwise::Binary {
                                x: mn0,
                                y: mn1,
                                op: BinaryOp::Min,
                                z: gf1,
                            }),
                        ..
                    },
                ],
            ) = nodes.get(i..i + 2)
                && *fl0 == gf
                && *mn0 == gf
                && *mn1 == *hi
            {
                gf = *gf1;
                gate_lim = Some((*lim, *hi));
                i += 2;
            }

            let (act_len, act, gated) = decode_glu_act(&nodes[i..], gf)?;
            i += act_len;

            let Operation::Elemwise(Elemwise::Cast { x: u_in, y: mut uf }) = nodes.get(i)?.op
            else {
                return None;
            };
            if known_up.is_some_and(|u| u != u_in) {
                return None;
            }
            i += 1;

            let mut limit = None;
            if let Some((lim, hi)) = gate_lim {
                let Some(
                    [
                        crate::Node {
                            op:
                                Operation::Elemwise(Elemwise::Fill {
                                    like: fl1,
                                    width: 1,
                                    value: neg_lim,
                                    y: lo,
                                }),
                            ..
                        },
                        crate::Node {
                            op:
                                Operation::Elemwise(Elemwise::Binary {
                                    x: mx0,
                                    y: mx1,
                                    op: BinaryOp::Max,
                                    z: uf1,
                                }),
                            ..
                        },
                        crate::Node {
                            op:
                                Operation::Elemwise(Elemwise::Binary {
                                    x: umn0,
                                    y: umn1,
                                    op: BinaryOp::Min,
                                    z: uf2,
                                }),
                            ..
                        },
                    ],
                ) = nodes.get(i..i + 3)
                else {
                    return None;
                };
                if *fl1 != uf
                    || (*neg_lim + lim).abs() > 1e-6 * lim.abs().max(1.0)
                    || *mx0 != uf
                    || *mx1 != *lo
                    || *umn0 != *uf1
                    || *umn1 != hi
                {
                    return None;
                }
                uf = *uf2;
                limit = Some(lim);
                i += 3;
            }
            (gate, u_in, uf, act, gated, limit)
        };

    let intermediate = match known_w {
        Some(w) => w,
        None => match &values.get(gate.0 as usize)?.ty {
            Ty::Tensor { shape, .. } => match shape.last()? {
                Dim::Const(w) => u32::try_from(*w).ok()?,
                _ => return None,
            },
            Ty::Struct(_) => return None,
        },
    };

    // Transform on `uf`.
    let up_eff = match &mut act {
        GluAct::SwigluAlpha { .. } => {
            let [
                crate::Node {
                    op:
                        Operation::Elemwise(Elemwise::Fill {
                            like: l1,
                            width: 1,
                            value: one_val,
                            y: one,
                        }),
                    ..
                },
                crate::Node {
                    op:
                        Operation::Elemwise(Elemwise::Binary {
                            x: a0,
                            y: a1,
                            op: BinaryOp::Add,
                            z: up1,
                        }),
                    ..
                },
            ] = nodes.get(i..i + 2)?
            else {
                return None;
            };
            if *l1 != uf || *one_val != 1.0 || *a0 != uf || *a1 != *one {
                return None;
            }
            i += 2;
            *up1
        }
        GluAct::Situ { up_cap, .. } => {
            if let Some(
                [
                    crate::Node {
                        op:
                            Operation::Elemwise(Elemwise::Fill {
                                like: l0,
                                width: 1,
                                value: cap,
                                y: c,
                            }),
                        ..
                    },
                    crate::Node {
                        op:
                            Operation::Elemwise(Elemwise::Fill {
                                like: l1,
                                width: 1,
                                value: _,
                                y: ic,
                            }),
                        ..
                    },
                    crate::Node {
                        op:
                            Operation::Elemwise(Elemwise::Binary {
                                x: m0,
                                y: m1,
                                op: BinaryOp::Mul,
                                z: uc,
                            }),
                        ..
                    },
                    crate::Node {
                        op:
                            Operation::Elemwise(Elemwise::Act {
                                s: None,
                                x: t_in,
                                act: crate::ActFn::Tanh,
                                scale: None,
                                x_out: ut,
                            }),
                        ..
                    },
                    crate::Node {
                        op:
                            Operation::Elemwise(Elemwise::Binary {
                                x: c0,
                                y: c1,
                                op: BinaryOp::Mul,
                                z: capped,
                            }),
                        ..
                    },
                ],
            ) = nodes.get(i..i + 5)
                && *l0 == uf
                && *l1 == uf
                && *m0 == uf
                && *m1 == *ic
                && *t_in == *uc
                && *c0 == *c
                && *c1 == *ut
            {
                *up_cap = Some(*cap);
                i += 5;
                *capped
            } else {
                uf
            }
        }
        _ => uf,
    };

    // `prod = gated * up_eff` (accept either operand order)
    let Operation::Elemwise(Elemwise::Binary {
        x: p0,
        y: p1,
        op: BinaryOp::Mul,
        z: mut prod,
    }) = nodes.get(i)?.op
    else {
        return None;
    };
    if !((p0 == gated && p1 == up_eff) || (p0 == up_eff && p1 == gated)) {
        return None;
    }
    i += 1;

    // Optional per-row route weight scaling `prod = prod * weights`.
    let mut weights = None;
    if let Some(crate::Node {
        op:
            Operation::Elemwise(Elemwise::Binary {
                x: w0,
                y: w1,
                op: BinaryOp::Mul,
                z: prod2,
            }),
        ..
    }) = nodes.get(i)
    {
        if *w0 == prod {
            weights = Some(*w1);
            prod = *prod2;
            i += 1;
        } else if *w1 == prod {
            weights = Some(*w0);
            prod = *prod2;
            i += 1;
        }
    }

    // Final cast back to output dtype.
    let Operation::Elemwise(Elemwise::Cast { x: c_in, y }) = nodes.get(i)?.op else {
        return None;
    };
    if c_in != prod {
        return None;
    }
    i += 1;

    let (gate_out, up_out) = if packed.is_some() {
        (None, None)
    } else {
        (Some(gate), Some(up))
    };
    Some((
        i,
        GluMatch {
            packed,
            gate: gate_out,
            up: up_out,
            weights,
            intermediate,
            act,
            limit,
            y,
        },
    ))
}

/// Decodes a pure-math `glu` expansion spanning the entire `nodes` slice.
#[must_use]
pub fn decode_glu(nodes: &[crate::Node], values: &[crate::ValueDecl]) -> Option<GluMatch> {
    let (len, m) = decode_glu_prefix(nodes, values)?;
    (len == nodes.len()).then_some(m)
}
