//! An import to a target lays the products a program repeats there, a drafter's
//! among them, and a routed expert's weight; a table, a head, a router, what
//! stands once and an optional part stay at the compute dtype.

use poem::star::{Knobs, Program, Source};
use poem::{Dtype, Precision};

const ENTRY: &str = r#"
def layer():
    s = struct(
        up = linear(64, 64),
        router = linear(64, 2),
        bank = expert_bank(2, 64, 64),
    )

    def forward(s, x):
        routes, weights = ops.linear.moe_route(s.router(x), 2, 1, routing.softmax())
        y = ops.linear.weighted_sum(ops.linear.indexed_matmul(x, s.bank, routes, 1), weights)
        return s.up(y)

    return module(s, forward)

def forward(s, inputs):
    x = s.inner(s.embed(inputs.tokens()))
    for l in s.layers + s.tower:
        x = l(x)
    output("logits", ops.linear.lm_head(s.draft(x), s.head))

def model():
    return program(
        struct(
            embed = embed(64, 64),
            inner = linear(64, 64),
            layers = [layer(), layer()],
            tower = [linear(64, 64)],
            draft = linear(64, 64),
            head = linear(64, 64),
        ),
        forward,
        parts = {"vision": "tower", "mtp": "draft"},
        exclusive = [["mtp"]],
    )
"#;

#[test]
fn an_import_lays_a_repeated_product_at_its_target() {
    let source = Source::files([("m.poem", ENTRY)]).unwrap();
    let program = Program::open(&source, "m.poem").unwrap_or_else(|e| panic!("{e:#}"));
    let laid = program.laid(Dtype::U4g64, &Knobs::default()).unwrap();
    let named: Vec<&str> = laid.keys().map(String::as_str).collect();
    assert_eq!(
        named,
        [
            "draft",
            "layers.0.bank",
            "layers.0.up",
            "layers.1.bank",
            "layers.1.up"
        ]
    );
    // What is stored already stays as it is.
    let mut knobs = Knobs::default();
    let kept = Precision::of(Dtype::U8g64);
    knobs.precisions.insert("layers.0.up".to_string(), kept);
    let laid = program.laid(Dtype::U4g64, &knobs).unwrap();
    assert_eq!(laid["layers.0.up"], kept);
}
