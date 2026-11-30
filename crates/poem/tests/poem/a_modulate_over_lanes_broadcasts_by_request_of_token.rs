use poem::{
    Dtype, ForwardHybrid, Input, ModulateForm, Platform, StateRows, Weight, ops, trace_hybrid,
};
use poem_ir::{Def, Dim, Elemwise, GeomKind, Operation, RuntimeInput, Ty};

const WIDTH: u32 = 64;
const FREQ: u32 = 32;

#[derive(Clone, Copy)]
enum By {
    Lane,
    Token,
}

struct AdaLn(By);

impl ForwardHybrid for AdaLn {
    fn states(&self) -> StateRows {
        StateRows::new()
    }
    fn forward(&self, inputs: Input) {
        let x = inputs.input("latents", Dtype::Bf16, poem_ir::InputAxis::Row, WIDTH, None);
        let ada = Weight::sym("ada", [2 * u64::from(WIDTH), u64::from(FREQ)], Dtype::Bf16);
        let gate = Weight::sym("gate", [u64::from(WIDTH), u64::from(FREQ)], Dtype::Bf16);
        let normed = ops::elemwise::layernorm_no_scale(&x, 1e-6);
        let (m, g, lanes) = match self.0 {
            By::Lane => {
                let t = inputs.input("lane", Dtype::F32, poem_ir::InputAxis::Lane, 1, None);
                let emb = ops::elemwise::sinusoid(&t, FREQ, 10_000.0, true, 1.0);
                let emb = ops::elemwise::silu(&emb);
                (
                    ops::linear::matmul(&emb, &ada),
                    ops::linear::matmul(&emb, &gate),
                    Some(inputs.request_of_token()),
                )
            }
            By::Token => {
                let t = inputs.input("latents1", Dtype::F32, poem_ir::InputAxis::Row, 1, None);
                let emb = ops::elemwise::sinusoid(&t, FREQ, 10_000.0, false, 1000.0);
                (
                    ops::linear::matmul(&emb, &ada),
                    ops::linear::matmul(&emb, &gate),
                    None,
                )
            }
        };
        let y = ops::elemwise::modulate(&normed, &m, lanes.as_ref(), ModulateForm::ScaleShift);
        let r = ops::elemwise::gated_residual_add(&x, &g, &y, lanes.as_ref());
        poem::output("velocity", &r, None);
    }
}

fn ty(trace: &poem_ir::Trace, id: poem_ir::ValueId) -> Ty {
    trace.values[id.0 as usize].ty.clone()
}

fn tensor(rows: Dim, width: u64, dtype: Dtype) -> Ty {
    Ty::Tensor {
        shape: vec![rows, Dim::Const(width)],
        dtype,
    }
}

#[test]
fn a_modulate_over_lanes_broadcasts_by_request_of_token_every_case() {
    a_lane_vector_is_embedded_per_lane_and_broadcast_per_row();
    a_per_token_vector_names_no_lane_map();
    a_vector_of_the_wrong_width_is_refused_by_width();
}

fn a_lane_vector_is_embedded_per_lane_and_broadcast_per_row() {
    let trace = trace_hybrid("adaln", &AdaLn(By::Lane), Platform::Cuda);
    assert!(
        trace.caches.is_empty(),
        "no kv row, and the lane map was still readable"
    );

    let sinusoid = trace
        .nodes
        .iter()
        .find_map(|node| match &node.op {
            Operation::Elemwise(Elemwise::Sinusoid { t, y, dim, .. }) => Some((*t, *y, *dim)),
            _ => None,
        })
        .expect("the timestep is embedded");
    assert_eq!(ty(&trace, sinusoid.0), tensor(Dim::Lanes, 1, Dtype::F32));
    assert_eq!(
        ty(&trace, sinusoid.1),
        tensor(Dim::Lanes, u64::from(FREQ), Dtype::F32)
    );
    assert_eq!(sinusoid.2, FREQ);

    let modulate = trace
        .nodes
        .windows(10)
        .find_map(|w| match w {
            [
                poem_ir::Node {
                    op:
                        Operation::Gather(poem_ir::Gather::Rows {
                            x: m,
                            rows: lanes,
                            y: mr,
                        }),
                    ..
                },
                poem_ir::Node {
                    op: Operation::Elemwise(Elemwise::Cast { x, y: xf }),
                    ..
                },
                poem_ir::Node {
                    op: Operation::Gather(poem_ir::Gather::SplitRows { x: sp, .. }),
                    ..
                },
                _,
                _,
                poem_ir::Node {
                    op:
                        Operation::Elemwise(Elemwise::Fill {
                            like,
                            value,
                            width: 1,
                            ..
                        }),
                    ..
                },
                _,
                _,
                _,
                poem_ir::Node {
                    op: Operation::Elemwise(Elemwise::Cast { y, .. }),
                    ..
                },
            ] if sp == mr && like == xf && *value == 1.0 => {
                Some((*x, *m, Some(*lanes), ModulateForm::ScaleShift, *y))
            }
            _ => None,
        })
        .expect("the modulation is lowered to pure math");
    assert_eq!(modulate.3, ModulateForm::ScaleShift);
    assert_eq!(
        ty(&trace, modulate.1),
        tensor(Dim::Lanes, 2 * u64::from(WIDTH), Dtype::F32)
    );
    assert_eq!(
        ty(&trace, modulate.4),
        ty(&trace, modulate.0),
        "y is x's type"
    );
    let lanes = modulate.2.expect("a per-lane vector names its lane map");
    assert_eq!(
        trace.values[lanes.0 as usize].def,
        Def::Input(RuntimeInput::Geometry {
            kind: GeomKind::RequestOfToken
        }),
        "the broadcast is the fire's token→lane table on the All axis"
    );
    assert_eq!(
        ty(&trace, lanes),
        Ty::Tensor {
            shape: vec![Dim::Tokens],
            dtype: Dtype::I32
        }
    );

    let fold = trace
        .nodes
        .windows(7)
        .find_map(poem_ir::decode_gated_residual_add)
        .expect("the gated fold is 7 nodes");
    assert_eq!(
        fold.lane_of_row,
        Some(lanes),
        "the gate broadcasts by the same map"
    );
    assert_eq!(
        ty(&trace, fold.g),
        tensor(Dim::Lanes, u64::from(WIDTH), Dtype::F32)
    );
    assert_eq!(ty(&trace, fold.y_out), ty(&trace, fold.y));
}

fn a_per_token_vector_names_no_lane_map() {
    let trace = trace_hybrid("adaln", &AdaLn(By::Token), Platform::Cuda);
    let (x, m, lanes) = trace
        .nodes
        .windows(9)
        .find_map(|w| match w {
            [
                poem_ir::Node {
                    op: Operation::Elemwise(Elemwise::Cast { x, y: xf }),
                    ..
                },
                poem_ir::Node {
                    op: Operation::Gather(poem_ir::Gather::SplitRows { x: m, .. }),
                    ..
                },
                _,
                _,
                poem_ir::Node {
                    op:
                        Operation::Elemwise(Elemwise::Fill {
                            like,
                            value,
                            width: 1,
                            ..
                        }),
                    ..
                },
                _,
                _,
                _,
                poem_ir::Node {
                    op: Operation::Elemwise(Elemwise::Cast { .. }),
                    ..
                },
            ] if like == xf && *value == 1.0 => Some((*x, *m, None::<poem_ir::ValueId>)),
            _ => None,
        })
        .expect("the modulation is lowered to pure math");
    assert_eq!(lanes, None);
    assert_eq!(
        ty(&trace, m),
        tensor(Dim::Tokens, 2 * u64::from(WIDTH), Dtype::F32)
    );
    assert_eq!(
        ty(&trace, x),
        tensor(Dim::Tokens, u64::from(WIDTH), Dtype::Bf16)
    );
    assert!(
        !trace.values.iter().any(|decl| matches!(
            decl.def,
            Def::Input(RuntimeInput::Geometry {
                kind: GeomKind::RequestOfToken,
                ..
            })
        )),
        "no lane map was read"
    );
}

struct WrongWidth;

impl ForwardHybrid for WrongWidth {
    fn states(&self) -> StateRows {
        StateRows::new()
    }
    fn forward(&self, inputs: Input) {
        let x = inputs.input("latents", Dtype::Bf16, poem_ir::InputAxis::Row, WIDTH, None);
        let m = inputs.input("lane", Dtype::F32, poem_ir::InputAxis::Lane, WIDTH, None);
        let logits = ops::elemwise::modulate(
            &x,
            &m,
            Some(&inputs.request_of_token()),
            ModulateForm::ScaleShift,
        );
        poem::output("logits", &logits, None);
    }
}

fn a_vector_of_the_wrong_width_is_refused_by_width() {
    let refused = std::panic::catch_unwind(|| trace_hybrid("wrong", &WrongWidth, Platform::Cuda));
    let message = match refused {
        Ok(_) => panic!("a one-slice vector modulated a two-slice form"),
        Err(payload) => payload
            .downcast_ref::<String>()
            .cloned()
            .unwrap_or_default(),
    };
    assert!(message.contains("128-wide vector"), "{message}");
}
