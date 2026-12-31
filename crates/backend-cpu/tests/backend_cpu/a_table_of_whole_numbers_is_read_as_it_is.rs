//! A weight declared a whole number is read as it is on the host: a hashed
//! route takes the experts its table names, past the 256 bf16 counts singly.

use backend_cpu::Forward;
use backend_cpu::forward::{StreamLane, StreamStep, Values};
use poem::star::{Knobs, Program, Source};
use poem_ir::Platform;

const EXPERTS: usize = 300;

const PROGRAM: &str = r#"
def forward(s, inputs):
    x = inputs.input("x", "row", 300, dtype.f32)
    ids = inputs.input("ids", "row", 1, dtype.i32)
    routes, _ = ops.linear.moe_route(x, 300, 1, routing.hash(2), ids = ids, table = s.table)
    output("routes", routes)

def model():
    return program(struct(table = weight([2, 1], dtype.i64)), forward)
"#;

#[test]
fn a_table_of_whole_numbers_is_read_as_it_is() {
    let source = Source::files([("hashed.poem", PROGRAM)]).unwrap();
    let trace = Program::open(&source, "hashed.poem")
        .and_then(|p| p.trace("hashed", Platform::Cuda, &Knobs::default()))
        .unwrap_or_else(|e| panic!("{e:#}"));
    let table = |_: &str, _: usize| vec![257.0, 299.0];
    let mut forward = Forward::new(trace.clone(), None, &table).expect("the table loads");
    let rows = 2;
    let outs = forward
        .stream(&StreamStep {
            lanes: vec![StreamLane {
                word: trace.facts.word(&poem_ir::Request::new(rows as u32, false)),
                rows,
                clip: None,
            }],
            inputs: vec![("x", vec![0.0; rows * EXPERTS]), ("ids", vec![1.0, 0.0])],
            tokens: vec![],
        })
        .expect("the step runs");
    let Values::I32(got) = &outs[0].values else {
        panic!("routes, not {:?}", outs[0].values)
    };
    assert_eq!(got, &[299, 257]);
}
