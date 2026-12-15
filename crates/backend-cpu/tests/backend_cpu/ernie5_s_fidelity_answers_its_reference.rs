//! What ERNIE 5.5 reads that the older package dropped, run on the host
//! from `models/lib/ernie5.poem` and set against its reference's formula
//! (baidu/vLLM-ERNIE, `models/ernie5_5/nvidia`), computed here in the
//! reference's order. Where a piece reads a layer's weights, the same check
//! runs over the release's own (ignored in the suite; each tensor of one
//! layer written as `<leaf>.f32`, its bf16 or f32 values widened):
//!
//! ```text
//! PIE_ERNIE5_LAYER=<dir> cargo test -p backend-cpu --test backend_cpu \
//!     ernie5 -- --ignored
//! ```

use std::collections::BTreeMap;

use backend_cpu::Forward;
use backend_cpu::forward::{Output, StreamLane, StreamStep, Values};
use poem::star::{Knobs, Program, Source};
use poem_ir::{Platform, Request};

/// What a program of `entry` (its forward reading `x`, `width` wide) beside
/// every file of `models/lib` writes over the rows of `x`, its weights
/// `planes` by name.
fn run(entry: &str, width: usize, x: &[f32], planes: &BTreeMap<&str, Vec<f32>>) -> Vec<Output> {
    let lib = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/lib");
    let mut files = vec![("t.poem".to_string(), entry.to_string())];
    for file in std::fs::read_dir(&lib).expect("models/lib is read") {
        let path = file.expect("a lib file").path();
        let name = path.file_name().unwrap().to_string_lossy().to_string();
        files.push((
            format!("lib/{name}"),
            std::fs::read_to_string(&path).unwrap(),
        ));
    }
    let program =
        Program::open(&Source::files(files).unwrap(), "t.poem").unwrap_or_else(|e| panic!("{e:#}"));
    let trace = program
        .trace("t", Platform::Metal, &Knobs::default())
        .unwrap_or_else(|e| panic!("{e:#}"));
    let plane = |name: &str, len: usize| -> Vec<f32> {
        let v = planes
            .get(name)
            .unwrap_or_else(|| panic!("no plane `{name}`"));
        assert_eq!(v.len(), len, "`{name}`");
        v.clone()
    };
    let mut fwd = Forward::new(trace.clone(), None, &plane).expect("the forward builds");
    let rows = x.len() / width;
    fwd.stream(&StreamStep {
        lanes: vec![StreamLane {
            word: trace.facts.word(&Request::new(rows as u32, false)),
            rows,
            clip: None,
        }],
        inputs: vec![("x", x.to_vec())],
        tokens: vec![],
    })
    .expect("the step runs")
}

/// The float output `name` of `outs`.
fn floats(outs: &[Output], name: &str) -> Vec<f32> {
    match &outs.iter().find(|o| o.name == name).expect(name).values {
        Values::F32(v) => v.clone(),
        _ => panic!("`{name}` is no float output"),
    }
}

/// `n` values of a fixed stream, about unit normal, held as bf16.
fn noise(seed: u64, n: usize) -> Vec<f32> {
    let mut s = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) | 1;
    let mut unit = move || {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        (s >> 40) as f32 / (1u64 << 24) as f32
    };
    (0..n)
        .map(|_| {
            let v = (0..12).map(|_| unit()).sum::<f32>() - 6.0;
            f32::from_bits(v.to_bits() & 0xffff_0000)
        })
        .collect()
}

/// The release's layer tensor `leaf`, off `PIE_ERNIE5_LAYER`.
fn released(leaf: &str) -> Vec<f32> {
    let dir = std::env::var("PIE_ERNIE5_LAYER").expect("PIE_ERNIE5_LAYER");
    std::fs::read(std::path::Path::new(&dir).join(format!("{leaf}.f32")))
        .expect(leaf)
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect()
}

/// `model.lm_head.multimax_ranges` and `multimax_ts` as
/// baidu/ERNIE-5.5-Flash-Preview releases them (bf16).
const RANGES: [f32; 4] = [15.625, 15.9375, 8.75, 0.367_187_5];
const TS: [f32; 4] = [-0.133_789_06, 0.279_296_88, -0.097_656_25, -0.030_151_367];

/// `Ernie5_5ParallelLMHead.multimax`'s torch expression.
fn multimax(x: f32, r: [f32; 4], t: [f32; 4]) -> f32 {
    let relu = |v: f32| if v <= 0.0 { 0.0 } else { v };
    let (a, b, c, d) = (
        relu(r[0] - x),
        relu(x - r[1]),
        relu(r[2] - x),
        relu(x - r[3]),
    );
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
    let y = floats(&run(entry, WIDTH, &x, &planes), "y");
    assert_eq!(y.len(), x.len());
    for (i, (&xi, &yi)) in x.iter().zip(&y).enumerate() {
        let want = multimax(xi, RANGES, TS);
        assert!(
            (yi - want).abs() <= 1e-6 * want.abs().max(1.0),
            "logit {i} ({xi}): {yi} vs the reference's {want}"
        );
    }
}

/// `split_sigmoid_sum` then `_ernie5_5_routing_torch`: a row's picks and
/// their weights, by expert.
fn split_routing(
    x: &[f32],
    routers: [&[f32]; 2],
    bias: &[f32],
    scale: &[f32],
    top_k: usize,
) -> BTreeMap<usize, f32> {
    let sigmoid = |v: f32| 1.0 / (1.0 + (-v).exp());
    let logit = |w: &[f32], e: usize| -> f32 {
        let row = &w[e * x.len()..(e + 1) * x.len()];
        row.iter().zip(x).map(|(a, b)| a * b).sum()
    };
    let score: Vec<f32> = (0..bias.len())
        .map(|e| sigmoid(logit(routers[0], e)) + sigmoid(logit(routers[1], e)))
        .collect();
    let mut order: Vec<usize> = (0..bias.len()).collect();
    order.sort_by(|&a, &b| (score[b] + bias[b]).total_cmp(&(score[a] + bias[a])));
    let picks = &order[..top_k];
    let sum: f32 = picks.iter().map(|&e| score[e]).sum();
    picks
        .iter()
        .map(|&e| (e, score[e] / sum.max(1e-20) * scale[e]))
        .collect()
}

fn routes_as_the_reference(hidden: usize, top_k: usize, planes: &BTreeMap<&str, Vec<f32>>) {
    const ROWS: usize = 16;
    let experts = planes["bias"].len();
    let entry = format!(
        r#"
load("./lib/ernie5.poem", "split_route")

def forward(s, inputs):
    x = inputs.input("x", dtype.bf16, "row", {hidden})
    routes, weights = split_route(x, [s.router, s.router_1], s.bias, s.gain, {experts}, {top_k}, 3.0)
    output("routes", routes.cast(dtype.f32))
    output("weights", weights)

MODEL = model(struct(
    router = linear({hidden}, {experts}),
    router_1 = linear({hidden}, {experts}),
    bias = weight([{experts}], dtype.f32),
    gain = weight([{experts}], dtype.f32),
), forward)
"#
    );
    let x = noise(7, ROWS * hidden);
    let outs = run(&entry, hidden, &x, planes);
    let (routes, weights) = (floats(&outs, "routes"), floats(&outs, "weights"));
    assert_eq!((routes.len(), weights.len()), (ROWS * top_k, ROWS * top_k));
    for t in 0..ROWS {
        let want = split_routing(
            &x[t * hidden..(t + 1) * hidden],
            [&planes["router"], &planes["router_1"]],
            &planes["bias"],
            &planes["gain"],
            top_k,
        );
        let got: BTreeMap<usize, f32> = (t * top_k..(t + 1) * top_k)
            .map(|i| (routes[i] as usize, weights[i]))
            .collect();
        assert!(got.keys().eq(want.keys()), "row {t}: {got:?} vs {want:?}");
        for (e, w) in &want {
            assert!(
                (got[e] - w).abs() <= 1e-4 * w.abs(),
                "row {t}, expert {e}: {} vs {w}",
                got[e]
            );
        }
    }
}

#[test]
fn the_split_routing_is_the_reference_s() {
    let (hidden, experts) = (64, 32);
    let small = |seed, n, by: f32| noise(seed, n).iter().map(|v| v * by).collect::<Vec<_>>();
    let planes = BTreeMap::from([
        ("router", small(1, hidden * experts, 0.125)),
        ("router_1", small(2, hidden * experts, 0.125)),
        ("bias", small(3, experts, 0.25)),
        (
            "gain",
            noise(4, experts).iter().map(|v| 3.0 + v * 0.5).collect(),
        ),
    ]);
    routes_as_the_reference(hidden, 6, &planes);
}

#[test]
#[ignore = "needs a layer of the release"]
fn the_split_routing_is_the_reference_s_over_the_release() {
    let planes = BTreeMap::from([
        ("router", released("gate.weight")),
        ("router_1", released("gate.weight_1")),
        ("bias", released("e_score_correction_bias")),
        ("gain", released("gate.routed_scaling_factor_param")),
    ]);
    routes_as_the_reference(4096, 10, &planes);
}

/// `VHAPostMix`'s: the heads of a row through `m = I + V U^T`, in f32.
fn post_mixed(x: &[f32], u: &[f32], v: &[f32], heads: usize, rank: usize) -> Vec<f32> {
    let dim = x.len() / heads;
    let mut y = vec![0.0f32; x.len()];
    for h in 0..heads {
        for g in 0..heads {
            let low: f32 = (0..rank)
                .map(|r| v[h * rank + r] * u[g * rank + r])
                .sum::<f32>();
            let m = low + if h == g { 1.0 } else { 0.0 };
            for d in 0..dim {
                y[h * dim + d] += m * x[g * dim + d];
            }
        }
    }
    y
}

fn mixes_heads_as_the_reference(heads: usize, dim: usize, planes: &BTreeMap<&str, Vec<f32>>) {
    const ROWS: usize = 8;
    const RANK: usize = 16;
    let width = heads * dim;
    let entry = format!(
        r#"
load("./lib/ernie5.poem", "vha_mix")

def forward(s, inputs):
    x = inputs.input("x", dtype.bf16, "row", {width})
    output("y", vha_mix(x, s.u, s.v, {heads}, {dim}).cast(dtype.f32))

MODEL = model(struct(u = weight([{heads}, {RANK}]), v = weight([{heads}, {RANK}])), forward)
"#
    );
    let x = noise(11, ROWS * width);
    let y = floats(&run(&entry, width, &x, planes), "y");
    assert_eq!(y.len(), x.len());
    let mut moved = 0.0f32;
    for (t, (got, x)) in y.chunks(width).zip(x.chunks(width)).enumerate() {
        let want = post_mixed(x, &planes["u"], &planes["v"], heads, RANK);
        let top = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            // Three bf16 roundings, each within 2^-8 of a value of the row.
            assert!((g - w).abs() <= 0.012 * top, "row {t}, {i}: {g} vs {w}");
            moved = moved.max((w - x[i]).abs() / top);
        }
    }
    assert!(
        moved > 0.05,
        "the mix moves nothing the bound would see: {moved}"
    );
}

#[test]
fn the_heads_post_mix_is_the_reference_s() {
    let small = |seed, n| noise(seed, n).iter().map(|v| v * 0.125).collect::<Vec<_>>();
    let planes = BTreeMap::from([("u", small(5, 8 * 16)), ("v", small(6, 8 * 16))]);
    mixes_heads_as_the_reference(8, 32, &planes);
}

#[test]
#[ignore = "needs a layer of the release"]
fn the_heads_post_mix_is_the_reference_s_over_the_release() {
    let planes = BTreeMap::from([
        ("u", released("vha_postmix_U")),
        ("v", released("vha_postmix_V")),
    ]);
    mixes_heads_as_the_reference(64, 512, &planes);
}
