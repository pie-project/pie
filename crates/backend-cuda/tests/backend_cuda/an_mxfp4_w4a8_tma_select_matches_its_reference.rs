#![cfg(all(feature = "device", feature = "cuda"))]

//! Numerical verification of the `sm_120` MXFP4 W4A8 2-TMA MoE select paths
//! (`moe_select_mxfp4_w4a8_tma` and warp-specialized `moe_select_mxfp4_w4a8_ws`)
//! for both `ActQuant::E4m3 { gran: 32 }` (DeepSeek-V4 style) and
//! `ActQuant::E4m3 { gran: 128 }` (MiMo-V2.6 style), covering both `by_token`
//! (up projection) and routed-input (down projection) selects with
//! `routes >= 256` and a non-128-multiple route tail (`80 * 4 = 320` routes).

use std::collections::BTreeSet;
use std::path::Path;

use crate::common::fnv;
use backend_cuda::{Boot, Graphs, Knobs, Lane, Shell};
use checkpoint::contract::ModelContract;
use engine::live::Tally;
use poem::{Dtype, ForwardHybrid, Input, Platform, Request, StateRows, Weight, ops, trace_hybrid};
use poem_compiler::Budget;
use poem_ir::{ActQuant, ParamSource, RouteScore, Trace};

const VOCAB: u32 = 64;
const HIDDEN: u64 = 256;
const INTER: u64 = 256;
const HEAD_DIM: u32 = 64;
const Q_HEADS: u32 = 4;
const KV_HEADS: u32 = 1;
const KV_ROW: &str = "kv";
const EXPERTS: u32 = 8;
const TOP_K: u32 = 4;
const CEILING: u32 = 128;
/// 80 tokens * 4 experts = 320 routes >= 256 (`mxfp4_w4a8_from`) with a
/// non-128-multiple tail (`320 = 2 * 128 + 64`).
const PROMPT_LEN: u32 = 80;

struct MoeW4a8 {
    embed: Weight,
    q: Weight,
    k: Weight,
    v: Weight,
    o: Weight,
    router: Weight,
    up: Weight,
    down: Weight,
    head: Weight,
}

impl MoeW4a8 {
    fn new(gran: u32) -> Self {
        let q_plane = u64::from(Q_HEADS) * u64::from(HEAD_DIM);
        let kv_plane = u64::from(KV_HEADS) * u64::from(HEAD_DIM);
        let mut up = Weight::sym("moe.up", [u64::from(EXPERTS), INTER, HIDDEN], Dtype::Mxfp4);
        up.act = Some(ActQuant::E4m3 { gran });
        let mut down = Weight::sym(
            "moe.down",
            [u64::from(EXPERTS), HIDDEN, INTER],
            Dtype::Mxfp4,
        );
        down.act = Some(ActQuant::E4m3 { gran });
        Self {
            embed: Weight::sym("embed", [u64::from(VOCAB), HIDDEN], Dtype::Bf16),
            q: Weight::sym("attn.q", [q_plane, HIDDEN], Dtype::Bf16),
            k: Weight::sym("attn.k", [kv_plane, HIDDEN], Dtype::Bf16),
            v: Weight::sym("attn.v", [kv_plane, HIDDEN], Dtype::Bf16),
            o: Weight::sym("attn.o", [HIDDEN, q_plane], Dtype::Bf16),
            router: Weight::sym("moe.router", [u64::from(EXPERTS), HIDDEN], Dtype::Bf16),
            up,
            down,
            head: Weight::sym("lm_head", [u64::from(VOCAB), HIDDEN], Dtype::Bf16),
        }
    }
}

impl ForwardHybrid for MoeW4a8 {
    fn states(&self) -> StateRows {
        let mut spec = StateRows::new();
        let kv_plane = u64::from(KV_HEADS) * u64::from(HEAD_DIM);
        spec.kv(KV_ROW, Dtype::Bf16, [kv_plane, kv_plane], HEAD_DIM);
        spec
    }

    fn forward(&self, inputs: Input) {
        let x = ops::gather::embed(&inputs.tokens(), &self.embed, VOCAB);
        let q = ops::linear::matmul(&x, &self.q);
        let k = ops::linear::matmul(&x, &self.k);
        let v = ops::linear::matmul(&x, &self.v);
        ops::attn::kv_append(
            &k,
            Some(&v),
            inputs.kv(KV_ROW),
            &inputs.write_page(KV_ROW),
            &inputs.write_offset(KV_ROW),
        );
        let a = ops::attn::attend(
            &q, &inputs, KV_ROW, Q_HEADS, KV_HEADS, HEAD_DIM, 0.125, None, None, None, false, None,
            None, false, false,
        );
        let h = ops::elemwise::residual_add(&ops::linear::matmul(&a, &self.o), &x);
        let r_logits = ops::linear::matmul(&h, &self.router);
        let (routes, weights) = ops::linear::moe_route(
            &r_logits,
            EXPERTS,
            TOP_K,
            RouteScore::Softmax,
            None,
            None,
            None,
            None,
            None,
        );
        // `by_token = true`: [T, HIDDEN] -> [T * TOP_K, INTER]
        let up = ops::linear::moe_matmul_select(&h, &self.up, &routes, TOP_K, None);
        let act = ops::elemwise::gelu(&up, true);
        // `by_token = false`: [T * TOP_K, INTER] -> [T * TOP_K, HIDDEN]
        let down = ops::linear::moe_matmul_select(&act, &self.down, &routes, TOP_K, None);
        let combined = ops::linear::moe_weighted_sum(&down, &weights);
        let logits = ops::linear::lm_head(&combined, &self.head);
        poem::output("logits", &logits, None);
    }
}

fn write_serving_artifact(path: &Path, trace: &Trace, model_name: &str) {
    let floats = path.with_extension("floats.zt");
    let mut writer = ztensor::Writer::create(&floats).expect("floats checkpoint opens");
    let mut planes: Vec<_> = trace
        .params
        .iter()
        .filter(|p| p.source == ParamSource::Checkpoint)
        .collect();
    let made: BTreeSet<String> = planes
        .iter()
        .filter(|p| matches!(p.dtype, Dtype::Mxfp4))
        .flat_map(|p| {
            [
                poem::scales_name(&p.name),
                poem::biases_name(&p.name),
                poem::global_scales_name(&p.name),
            ]
        })
        .collect();
    planes.retain(|p| !made.contains(&p.name));
    planes.sort_by(|a, b| a.name.cmp(&b.name));
    for param in planes {
        let shape = poem::Weight::of_plane(param).shape;
        let cols = shape.last().copied().unwrap_or(1) as usize;
        let count: usize = shape.iter().product::<u64>() as usize;
        let mut seed = fnv(&param.name);
        let bytes: Vec<u8> = (0..count)
            .flat_map(|idx| {
                seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                let unit = ((seed >> 33) as f32 / (1u64 << 31) as f32) - 0.5;
                // Introduce strong 32-element vs 128-element dynamic-range
                // contrast on `embed` so `gran=32` and `gran=128` quantize
                // genuinely differently.
                let scale = if param.name == "embed" {
                    match (idx % cols) % 128 {
                        0..32 => 64.0,
                        _ => 0.01,
                    }
                } else if param.name == "moe.up" {
                    match (idx % cols) % 128 {
                        0..32 => 0.002,
                        _ => 4.0,
                    }
                } else if param.name == "attn.o" {
                    0.001
                } else {
                    0.25
                };
                let value = scale * unit;
                ((value.to_bits() >> 16) as u16).to_le_bytes()
            })
            .collect();
        writer
            .add(param.name.as_str(), shape, ztensor::Leaf::BF16, &bytes)
            .unwrap_or_else(|why| panic!("`{}`: {why}", param.name));
    }
    writer.finish().expect("floats checkpoint closes");

    let source = ztensor::Source::open(&floats).expect("floats opens");
    let contract: ModelContract =
        poem::import::own_contract(&source, &trace.params, 1, Platform::Cuda)
            .expect("floats own_contract succeeds");
    drop(source);
    checkpoint::testkit::artifact::import(
        &floats,
        &contract,
        &checkpoint::serving::Stamp::of("cuda", model_name),
        &[],
        path,
    )
    .expect("mxfp4 serving artifact imports");
    let _ = std::fs::remove_file(&floats);
}

fn run_mode(
    trace: &Trace,
    container: &Path,
    profile_toml: Option<&str>,
    graphs: Graphs,
    prompt: &[u32],
) -> Vec<f32> {
    let source = ztensor::Source::open(container).expect("fixture opens");
    let contract: ModelContract =
        poem::import::own_contract(&source, &trace.params, 1, Platform::Cuda)
            .expect("own_contract succeeds");
    drop(source);

    let chip = profile_toml.map(backend_cuda::chip::profile);
    let mut budget = Budget::new(1, CEILING);
    budget.buckets = vec![1, 16, 64, CEILING];
    let staged = Shell::stage(Boot {
        knobs: Knobs {
            chip,
            pin: Some((graphs, None)),
            weights: backend_cuda::WeightPin::Dense,
            ..Knobs::default()
        },
        kv_budget: Some(backend_cuda::store::KvSize::Tokens(u64::from(CEILING))),
        ..crate::common::boot(trace.clone(), &contract, container, budget, CEILING, 1)
    })
    .expect("model stages");
    let mut shell = staged.finish().expect("model arms");
    shell.open(0).expect("slot opens");
    let word = trace.facts.word(&Request::new(prompt.len() as u32, false));
    let mut out = shell
        .fire(&[Lane {
            slot: 0,
            word,
            tokens: prompt,
        }])
        .expect("fire succeeds");
    assert_eq!(
        shell.tallied(Tally::Compiled),
        0,
        "serving fire must compile 0 kernels/bodies"
    );
    assert_eq!(
        shell.tallied(Tally::BuiltInFire),
        0,
        "serving fire must build 0 unresolved instantiations"
    );
    assert_eq!(
        shell.tallied(Tally::Unrecorded),
        0,
        "serving fire must walk 0 unrecorded fires"
    );
    out.remove(0)
}

fn cosine(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let (mut dot, mut na, mut nb) = (0.0f64, 0.0f64, 0.0f64);
    for (&x, &y) in a.iter().zip(b) {
        let (x, y) = (f64::from(x), f64::from(y));
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    dot / (na.sqrt() * nb.sqrt()).max(1e-30)
}

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

fn spread(a: &[f32]) -> f32 {
    a.iter().copied().fold(f32::NEG_INFINITY, f32::max)
        - a.iter().copied().fold(f32::INFINITY, f32::min)
}

fn argmax(a: &[f32]) -> usize {
    a.iter()
        .enumerate()
        .max_by(|(_, x), (_, y)| x.total_cmp(y))
        .map(|(i, _)| i)
        .unwrap()
}

fn verify_gran(gran: u32) -> Vec<f32> {
    let model = MoeW4a8::new(gran);
    let name = format!("moe-w4a8-g{gran}");
    let trace = trace_hybrid(&name, &model, Platform::Cuda);
    let dir = tempfile::tempdir().expect("scratch dir");
    let container = dir.path().join("model.zt");
    write_serving_artifact(&container, &trace, &name);

    let prompt: Vec<u32> = (0..PROMPT_LEN).map(|t| (t * 7 + 3) % VOCAB).collect();

    let bf16_ref = run_mode(
        &trace,
        &container,
        Some(
            "[kernel]\nmoe.mxfp4_w4a8_from = 0\nmoe.mxfp4_w4a8_tma = false\nmoe.mxfp4_w4a8_ws = false\n",
        ),
        Graphs::Off,
        &prompt,
    );
    let non_tma = run_mode(
        &trace,
        &container,
        Some(
            "[kernel]\nmoe.mxfp4_w4a8_from = 256\nmoe.mxfp4_w4a8_tma = false\nmoe.mxfp4_w4a8_ws = false\n",
        ),
        Graphs::Off,
        &prompt,
    );
    let tma = run_mode(
        &trace,
        &container,
        Some(
            "[kernel]\nmoe.mxfp4_w4a8_from = 256\nmoe.mxfp4_w4a8_tma = true\nmoe.mxfp4_w4a8_ws = false\n",
        ),
        Graphs::Off,
        &prompt,
    );
    let ws = run_mode(
        &trace,
        &container,
        Some(
            "[kernel]\nmoe.mxfp4_w4a8_from = 256\nmoe.mxfp4_w4a8_tma = true\nmoe.mxfp4_w4a8_ws = true\n",
        ),
        Graphs::Off,
        &prompt,
    );
    let default_graphs = run_mode(&trace, &container, None, Graphs::On, &prompt);

    for (label, vals) in [
        ("bf16_ref", &bf16_ref),
        ("w4a8_non_tma", &non_tma),
        ("w4a8_tma", &tma),
        ("w4a8_ws", &ws),
        ("default_graphs", &default_graphs),
    ] {
        assert!(
            vals.iter().all(|v| v.is_finite()),
            "gran={gran} {label}: non-finite logits"
        );
    }

    let ref_spread = spread(&bf16_ref);
    assert!(
        ref_spread > 1e-2,
        "gran={gran}: degenerate reference logits spread={ref_spread}"
    );
    let cos_tma_nontma = cosine(&tma, &non_tma);
    let diff_tma_nontma = max_abs_diff(&tma, &non_tma);
    let cos_ws_tma = cosine(&ws, &tma);
    let diff_ws_tma = max_abs_diff(&ws, &tma);
    let cos_tma_ref = cosine(&tma, &bf16_ref);
    let diff_tma_ref = max_abs_diff(&tma, &bf16_ref);
    let cos_ws_ref = cosine(&ws, &bf16_ref);
    let diff_ws_ref = max_abs_diff(&ws, &bf16_ref);
    let cos_def_ws = cosine(&default_graphs, &ws);
    let diff_def_ws = max_abs_diff(&default_graphs, &ws);

    eprintln!(
        "gran={gran}: spread={ref_spread:.4} | \
         tma vs non_tma: cos={cos_tma_nontma:.6} max_diff={diff_tma_nontma:.6} | \
         ws vs tma: cos={cos_ws_tma:.6} max_diff={diff_ws_tma:.6} | \
         tma vs ref: cos={cos_tma_ref:.6} max_diff={diff_tma_ref:.6} | \
         ws vs ref: cos={cos_ws_ref:.6} max_diff={diff_ws_ref:.6} | \
         default_graphs vs ws: cos={cos_def_ws:.6} max_diff={diff_def_ws:.6} | \
         argmax ref={} non_tma={} tma={} ws={} default_graphs={}",
        argmax(&bf16_ref),
        argmax(&non_tma),
        argmax(&tma),
        argmax(&ws),
        argmax(&default_graphs),
    );

    assert!(
        diff_tma_ref > 0.0,
        "gran={gran}: w4a8 TMA path must actually execute distinct E4M3 quantization vs bf16 ref"
    );
    assert!(
        cos_tma_nontma >= 0.9999 && diff_tma_nontma <= 0.01 * ref_spread,
        "gran={gran}: tma diverged from non_tma (cos={cos_tma_nontma}, diff={diff_tma_nontma}, spread={ref_spread})"
    );
    assert!(
        cos_ws_tma >= 0.9999 && diff_ws_tma <= 0.01 * ref_spread,
        "gran={gran}: ws diverged from tma (cos={cos_ws_tma}, diff={diff_ws_tma}, spread={ref_spread})"
    );
    assert!(
        cos_tma_ref >= 0.99 && diff_tma_ref <= 0.15 * ref_spread,
        "gran={gran}: tma diverged from bf16 ref (cos={cos_tma_ref}, diff={diff_tma_ref}, spread={ref_spread})"
    );
    assert!(
        cos_ws_ref >= 0.99 && diff_ws_ref <= 0.15 * ref_spread,
        "gran={gran}: ws diverged from bf16 ref (cos={cos_ws_ref}, diff={diff_ws_ref}, spread={ref_spread})"
    );
    assert_eq!(
        argmax(&tma),
        argmax(&bf16_ref),
        "gran={gran}: tma argmax disagrees with bf16 ref"
    );
    assert_eq!(
        argmax(&ws),
        argmax(&bf16_ref),
        "gran={gran}: ws argmax disagrees with bf16 ref"
    );
    assert!(
        cos_def_ws >= 0.9999 && diff_def_ws <= 0.01 * ref_spread,
        "gran={gran}: sm_120 default profile (Graphs::On) diverged from explicit ws/tma (cos={cos_def_ws}, diff={diff_def_ws})"
    );
    tma
}

#[test]
fn an_mxfp4_w4a8_tma_select_matches_its_reference() {
    if !backend_cuda::device::present() {
        eprintln!("skipping: no CUDA device");
        return;
    }
    let ctx = backend_cuda::device::Context::bind(0, None).expect("CUDA context opens");
    let (cc_major, _cc_minor) = ctx.capability();
    if cc_major != 12 {
        eprintln!("skipping: sm_{cc_major}x does not run sm_120 MXFP4 W4A8 TMA kernels");
        return;
    }
    drop(ctx);
    let g32 = verify_gran(32);
    let g128 = verify_gran(128);
    let gran_gap = max_abs_diff(&g32, &g128);
    eprintln!("gran=32 vs gran=128 max_diff={gran_gap:.6}");
    assert!(
        gran_gap > 0.0,
        "gran=32 and gran=128 must produce distinct E4M3 block-quantized outputs under 32-vs-128 amplitude contrast"
    );
}
