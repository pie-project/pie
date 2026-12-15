//! What ERNIE 5.5 reads that the older package dropped, run on the host
//! from `models/lib/ernie5.poem` and set against its reference's formula
//! (baidu/vLLM-ERNIE, `models/ernie5_5/nvidia`), computed here in the
//! reference's order.

use std::collections::BTreeMap;

use backend_cpu::Forward;
use backend_cpu::forward::{StreamLane, StreamStep, Values};
use poem::star::{Knobs, Program, Source};
use poem_ir::{Platform, Request};

/// A program of `entry` (its forward reading `x`, `width` wide, and
/// writing `y`) beside every file of `models/lib`, traced and run on `rows`
/// rows of `x`, its weights `planes` by name.
fn run(
    entry: &str,
    width: usize,
    x: &[f32],
    planes: &BTreeMap<&str, Vec<f32>>,
) -> Vec<f32> {
    let lib = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/lib");
    let mut files = vec![("t.poem".to_string(), entry.to_string())];
    for file in std::fs::read_dir(&lib).expect("models/lib is read") {
        let path = file.expect("a lib file").path();
        let name = path.file_name().unwrap().to_string_lossy().to_string();
        files.push((format!("lib/{name}"), std::fs::read_to_string(&path).unwrap()));
    }
    let program = Program::open(&Source::files(files).unwrap(), "t.poem")
        .unwrap_or_else(|e| panic!("{e:#}"));
    let trace = program
        .trace("t", Platform::Metal, &Knobs::default())
        .unwrap_or_else(|e| panic!("{e:#}"));
    let plane = |name: &str, len: usize| -> Vec<f32> {
        let v = planes.get(name).unwrap_or_else(|| panic!("no plane `{name}`"));
        assert_eq!(v.len(), len, "`{name}`");
        v.clone()
    };
    let mut fwd = Forward::new(trace.clone(), None, &plane).expect("the forward builds");
    let rows = x.len() / width;
    let outs = fwd
        .stream(&StreamStep {
            lanes: vec![StreamLane {
                word: trace.facts.word(&Request::new(rows as u32, false)),
                rows,
                clip: None,
            }],
            inputs: vec![("x", x.to_vec())],
            tokens: vec![],
        })
        .expect("the step runs");
    let Values::F32(y) = &outs[0].values else {
        panic!("a float output")
    };
    y.clone()
}

/// `model.lm_head.multimax_ranges` and `multimax_ts` as
/// baidu/ERNIE-5.5-Flash-Preview releases them (bf16).
const RANGES: [f32; 4] = [15.625, 15.9375, 8.75, 0.367_187_5];
const TS: [f32; 4] = [-0.133_789_06, 0.279_296_88, -0.097_656_25, -0.030_151_367];

/// `Ernie5_5ParallelLMHead.multimax`'s torch expression.
fn multimax(x: f32, r: [f32; 4], t: [f32; 4]) -> f32 {
    let relu = |v: f32| if v <= 0.0 { 0.0 } else { v };
    let (a, b, c, d) = (relu(r[0] - x), relu(x - r[1]), relu(r[2] - x), relu(x - r[3]));
    x + t[0] * a + t[1] * b + t[2] * (c * c) + t[3] * (d * d)
}

#[test]
fn the_multimax_over_the_logits_is_the_reference_s() {
    const WIDTH: usize = 96;
    let entry = r#"
load("./lib/ernie5.poem", "multimax")

def forward(s, inputs):
    x = inputs.input("x", dtype.f32, "row", 96)
    output("y", multimax(x, s.ranges, s.ts))

MODEL = model(struct(ranges = weight([4], dtype.f32), ts = weight([4], dtype.f32)), forward)
"#;
    // Logits across every knee: below, between and past the four ranges.
    let x: Vec<f32> = (0..3 * WIDTH).map(|i| -12.0 + i as f32 * 0.137).collect();
    let planes = BTreeMap::from([("ranges", RANGES.to_vec()), ("ts", TS.to_vec())]);
    let y = run(entry, WIDTH, &x, &planes);
    assert_eq!(y.len(), x.len());
    for (i, (&xi, &yi)) in x.iter().zip(&y).enumerate() {
        let want = multimax(xi, RANGES, TS);
        assert!(
            (yi - want).abs() <= 1e-6 * want.abs().max(1.0),
            "logit {i} ({xi}): {yi} vs the reference's {want}"
        );
    }
}
