//! `gather.transpose` on the host, against each order written out: what every
//! other backend's kernel is held to, at the same shapes, f32 and bf16.

use backend_cpu::Forward;
use backend_cpu::forward::{StreamLane, StreamStep, Values};
use poem::star::{Knobs, Program, Source};
use poem_ir::Platform;

/// The column of a row read as `dims` that column `i` of the result holds.
type From = fn(usize) -> usize;

const CASES: [(&str, &str, usize, From); 7] = [
    ("[64, 10]", "[1, 0]", 640, |i| (i % 64) * 10 + i / 64),
    ("[64, 49]", "[1, 0]", 3136, |i| (i % 64) * 49 + i / 64),
    ("[59, 64]", "[1, 0]", 3776, |i| (i % 59) * 64 + i / 59),
    ("[2, 768]", "[1, 0]", 1536, |i| (i % 2) * 768 + i / 2),
    ("[3, 5]", "[1, 0]", 15, |i| (i % 3) * 5 + i / 3),
    ("[15, 3, 64]", "[1, 0, 2]", 2880, |i| {
        let (b, a, c) = (i / 960, i / 64 % 15, i % 64);
        (a * 3 + b) * 64 + c
    }),
    ("[2, 3, 4, 5]", "[3, 1, 0, 2]", 120, |i| {
        let (d, b, a, c) = (i / 24, i / 8 % 3, i / 4 % 2, i % 4);
        ((a * 3 + b) * 4 + c) * 5 + d
    }),
];

fn program(dt: &str, dims: &str, perm: &str, width: usize) -> String {
    format!(
        r#"def forward(s, inputs):
    x = inputs.input("x", dtype.{dt}, "row", {width})
    t = ops.gather.transpose(ops.gather.reshape(x, {dims}), {perm})
    output("y", ops.gather.reshape(t, [{width}]))

def model():
    return program(struct(), forward)
"#
    )
}

#[test]
fn a_row_s_axes_land_in_the_order_stated() {
    for (dims, perm, width, from) in CASES {
        // No two values of a row alike, each exact in bf16.
        let value = |i: usize| f32::from_bits(((0x0080 + i % width + i / width) as u32) << 16);
        for dt in ["f32", "bf16"] {
            let text = program(dt, dims, perm, width);
            let source = Source::files(vec![("t.poem".to_string(), text)]).expect("the file");
            let trace = Program::open(&source, "t.poem")
                .and_then(|p| p.trace("transpose", Platform::Cuda, &Knobs::default()))
                .unwrap_or_else(|e| panic!("{e:#}"));
            let mut forward = Forward::new(trace.clone(), None, &|_: &str, _: usize| Vec::new())
                .expect("the host forward builds");
            for rows in [1usize, 3, 33] {
                let x: Vec<f32> = (0..rows * width).map(value).collect();
                let outs = forward
                    .stream(&StreamStep {
                        lanes: vec![StreamLane {
                            word: trace.facts.word(&poem_ir::Request::new(rows as u32, false)),
                            rows,
                            clip: None,
                        }],
                        inputs: vec![("x", x.clone())],
                        tokens: vec![],
                    })
                    .expect("the fire runs");
                let Values::F32(got) = &outs[0].values else {
                    panic!("a float output");
                };
                let got: Vec<u32> = got.iter().map(|v| v.to_bits()).collect();
                let want: Vec<u32> = (0..rows * width)
                    .map(|i| x[i / width * width + from(i % width)].to_bits())
                    .collect();
                assert_eq!(got, want, "{dims} by {perm} at {dt}, {rows} rows");
            }
        }
    }
}
