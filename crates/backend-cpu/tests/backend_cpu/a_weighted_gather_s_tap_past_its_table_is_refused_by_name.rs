//! A weighted gather's tap past its table is refused by its id and its row,
//! before a row is read from past the table.

use backend_cpu::Forward;
use poem::star::{Knobs, Program, Source};
use poem_ir::{Platform, Request};

const PROGRAM: &str = r#"
def forward(s, inputs):
    ids = inputs.tokens()
    weights = ops.elemwise.scale(0.01, ids.cast(dtype.f32))
    y = ops.gather.embed_weighted(ids, weights, s.table, 64)
    output("logits", y.read().cast(dtype.f32))

def model():
    return program(struct(table = weight([64, 8])), forward)
"#;

#[test]
fn a_weighted_gather_s_tap_past_its_table_is_refused_by_name() {
    let source = Source::files([("weighted.poem", PROGRAM)]).unwrap();
    let trace = Program::open(&source, "weighted.poem")
        .and_then(|p| p.trace("weighted", Platform::Cuda, &Knobs::default()))
        .unwrap_or_else(|e| panic!("{e:#}"));
    let word = trace.facts.word(&Request::new(2, false));
    let mut forward =
        Forward::new(trace, None, &|_, count| vec![0.5; count]).expect("the table loads");
    forward
        .step(&[3, 63], 0, word)
        .expect("the last row is read");
    let Err(why) = forward.step(&[3, 70], 0, word) else {
        panic!("a tap past the table steps")
    };
    assert!(
        why.contains("id 70 at row 1, past the table's 64 rows"),
        "{why}"
    );
}
