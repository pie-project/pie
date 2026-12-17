//! `ops.linear.einsum`'s head mixes (`mhd,nh->mnd`, and `mhd,hn->mnd` over
//! the weight laid the other way) answer what numpy's `einsum` answers, the
//! expected rows its output (small integers, exact at bf16).

use backend_cpu::Forward;
use backend_cpu::forward::{StreamLane, StreamStep, Values};
use poem::star::{Knobs, Program, Source};
use poem_ir::{Linear, Operation, Platform, Request};

const ENTRY: &str = r#"
def forward(s, inputs):
    x = ops.gather.reshape(inputs.input("x", dtype.bf16, "row", 6), [3, 2])
    output("nh", ops.gather.reshape(ops.linear.einsum("mhd,nh->mnd", x, s.nh), [8]))
    output("hn", ops.gather.reshape(ops.linear.einsum("mhd,hn->mnd", x, s.hn), [8]))

def model():
    return program(struct(nh = weight([4, 3]), hn = weight([3, 4])), forward)
"#;

/// Two rows of three heads, two wide.
const X: [f32; 12] = [-4., -1., 2., 5., -3., 0., 3., 6., -2., 1., 4., -4.];
const NH: [f32; 12] = [1., -2., 3., 4., 0., -1., 2., 5., -3., 0., 1., -2.];
/// `NH` transposed.
const HN: [f32; 12] = [1., 4., 2., 0., -2., 0., 5., 1., 3., -1., -3., -2.];
/// `numpy.einsum("mhd,nh->mnd", X, NH)`.
const WANT: [f32; 16] = [
    -17., -11., -13., -4., 11., 23., 8., 5., 19., -8., 8., 28., -16., 29., -10., 9.,
];

#[test]
fn both_layouts_of_a_head_mix_answer_numpy() {
    let program = Program::open(&Source::files([("t.poem", ENTRY)]).unwrap(), "t.poem")
        .unwrap_or_else(|e| panic!("{e:#}"));
    let trace = program
        .trace("t", Platform::Metal, &Knobs::default())
        .unwrap_or_else(|e| panic!("{e:#}"));
    let mixes = |t: bool| {
        (trace.nodes.iter())
            .filter(|n| {
                matches!(
                    n.op,
                    Operation::Linear(Linear::MixHeads { heads: 3, n: 4, d: 2, w_transposed, .. })
                        if w_transposed == t
                )
            })
            .count()
    };
    assert_eq!((mixes(true), mixes(false)), (1, 1));
    let plane = |name: &str, _: usize| match name {
        "nh" => NH.to_vec(),
        "hn" => HN.to_vec(),
        _ => panic!("no plane `{name}`"),
    };
    let mut fwd = Forward::new(trace.clone(), None, &plane).expect("the forward builds");
    let outs = fwd
        .stream(&StreamStep {
            lanes: vec![StreamLane {
                word: trace.facts.word(&Request::new(2, false)),
                rows: 2,
                clip: None,
            }],
            inputs: vec![("x", X.to_vec())],
            tokens: vec![],
        })
        .expect("the step runs");
    assert_eq!(outs.len(), 2);
    for out in &outs {
        assert_eq!(out.values, Values::F32(WANT.to_vec()), "{}", out.name);
    }
}

#[test]
fn a_mix_of_other_axes_is_refused_by_its_spec() {
    for (spec, weight, why) in [
        ("mhd,nh->mdn", "nh", "must match"),
        ("mhd,dn->mnd", "nh", "must match"),
        ("mhd,hn->mnd", "nh", "head axis `h` mismatch"),
    ] {
        let entry = ENTRY.replace(
            r#"ops.linear.einsum("mhd,nh->mnd", x, s.nh)"#,
            &format!(r#"ops.linear.einsum("{spec}", x, s.{weight})"#),
        );
        let program =
            Program::open(&Source::files([("t.poem", entry)]).unwrap(), "t.poem").unwrap();
        let refused = program
            .trace("t", Platform::Metal, &Knobs::default())
            .expect_err(spec);
        assert!(format!("{refused:#}").contains(why), "{spec}: {refused:#}");
    }
}
