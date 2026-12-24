//! An embedding model's graph pools each lane's rows itself (`models/lib/pool.poem`): one
//! L2-normalized row a lane, its first (`cls`), its last (`last`) or the mean of them all
//! (`mean`, normalized after the averaging as sentence-transformers does), whatever rows its
//! neighbours in the fire hold.

use backend_cpu::Forward;
use backend_cpu::forward::{StreamLane, StreamStep, Values};
use poem::star::{Knobs, Program, Source};
use poem_ir::{Def, Dim, Dtype, Gather, Operation, Platform, Pooling, RuntimeInput, Ty};

const WIDTH: usize = 4;

const PROGRAM: &str = r#"
load("./lib/pool.poem", "pooled_embedding")

def model(pooling = "cls"):
    def forward(s, inputs):
        y = inputs.input("x", dtype.f32, "row", 4)
        output("embeddings", pooled_embedding(y, inputs, pooling))

    return program(struct(), forward)
"#;

/// The pooling program, pooling as `pooling` says, traced.
fn traced(pooling: &str, name: &str) -> poem_ir::Trace {
    let source = Source::files([
        ("pool.poem", PROGRAM),
        (
            "lib/pool.poem",
            include_str!("../../../../models/lib/pool.poem"),
        ),
        (
            "lib/norm.poem",
            include_str!("../../../../models/lib/norm.poem"),
        ),
    ])
    .unwrap();
    let args = poem::Args::parse([format!("pooling={pooling}").as_str()])
        .unwrap_or_else(|e| panic!("{e:#}"));
    Program::open_with_args(&source, "pool.poem", &args)
        .and_then(|p| p.trace(name, Platform::Cuda, &Knobs::default()))
        .unwrap_or_else(|e| panic!("{e:#}"))
}

/// Row `r` of the fire: distinct, signed values, so a wrong row or a wrong order shows.
fn row(r: usize) -> [f32; WIDTH] {
    let r = r as f32;
    [r + 1.0, -2.0 * r + 0.5, 0.25 * r * r - 1.0, 3.0 - r]
}

fn normalized(v: [f32; WIDTH]) -> [f32; WIDTH] {
    let inv = 1.0 / (v.iter().map(|x| x * x).sum::<f32>() + 1e-12).sqrt();
    v.map(|x| x * inv)
}

/// The hand reference: each lane's rows `lo..hi` of the fire pooled, then normalized.
fn reference(pooling: &str, lanes: &[usize]) -> Vec<f32> {
    let mut out = Vec::new();
    let mut lo = 0;
    for &n in lanes {
        let hi = lo + n;
        let pooled = match pooling {
            "cls" => row(lo),
            "last" => row(hi - 1),
            "mean" => {
                let mut acc = [0f32; WIDTH];
                for r in lo..hi {
                    for (a, v) in acc.iter_mut().zip(row(r)) {
                        *a += v;
                    }
                }
                acc.map(|a| a / n as f32)
            }
            other => panic!("no pooling {other}"),
        };
        out.extend(normalized(pooled));
        lo = hi;
    }
    out
}

#[test]
fn an_embedding_pools_each_lane_as_its_spec_says() {
    let lanes = [3usize, 1, 5];
    let fire: Vec<f32> = (0..lanes.iter().sum()).flat_map(row).collect();
    for (pooling, name) in [
        ("cls", "pool-cls"),
        ("last", "pool-last"),
        ("mean", "pool-mean"),
    ] {
        let trace = traced(pooling, name);
        let mut fwd = Forward::new(trace.clone(), None, &|_: &str, _: usize| Vec::new())
            .expect("the host forward builds");
        let outs = fwd
            .stream(&StreamStep {
                lanes: lanes
                    .iter()
                    .map(|&rows| StreamLane {
                        word: trace.facts.word(&poem_ir::Request::new(rows as u32, false)),
                        rows,
                        clip: None,
                    })
                    .collect(),
                inputs: vec![("x", fire.clone())],
                tokens: vec![],
            })
            .expect("the fire runs");
        let out = outs
            .iter()
            .find(|o| o.name == "embeddings")
            .expect("an embeddings output");
        assert_eq!(
            (out.rows, out.width),
            (lanes.len(), WIDTH),
            "{pooling}: one row a lane"
        );
        let Values::F32(got) = &out.values else {
            panic!("{pooling}: float embeddings");
        };
        let want = reference(pooling, &lanes);
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            assert!(
                (g - w).abs() <= 1e-6,
                "{pooling}: lane {} column {}: {g} against {w}",
                i / WIDTH,
                i % WIDTH
            );
        }
    }
}

/// Each shipped embedding model (and sequence-scoring reranker), as its release's
/// sentence-transformers pooling (or its scoring head) reads it.
const SHIPPED: &[(&str, &str, Pooling)] = &[
    ("bert(size=bge_small_en_v1p5)", "embeddings", Pooling::First),
    (
        "qwen3_embed(size=embedding_0p6b)",
        "embeddings",
        Pooling::Last,
    ),
    ("nomic_embed(size=text_v1p5)", "embeddings", Pooling::Mean),
    ("xlm_roberta(size=bge_m3)", "embeddings", Pooling::First),
    ("modernbert(size=base)", "embeddings", Pooling::Mean),
    (
        "xlm_roberta(size=bge_reranker_v2_m3)",
        "scores",
        Pooling::First,
    ),
    ("qwen3_embed(size=reranker_0p6b)", "logits", Pooling::Last),
];

#[test]
fn the_shipped_embedding_models_pool_in_the_graph() {
    for &(id, name, pooling) in SHIPPED {
        let trace = poem_compiler::catalog::trace_of(id, Dtype::Bf16, Dtype::Bf16, Platform::Cuda);
        let output = trace
            .outputs
            .iter()
            .find(|o| o.name == name)
            .unwrap_or_else(|| panic!("`{id}` emits {name}"));
        let Ty::Tensor { shape, .. } = &trace.values[output.value.0 as usize].ty else {
            panic!("`{id}`'s {name} are a tensor");
        };
        assert_eq!(
            shape[0],
            Dim::Lanes,
            "`{id}` emits one row of {name} a lane"
        );
        let pooled: Vec<Pooling> = trace
            .nodes
            .iter()
            .filter_map(|n| match n.op {
                Operation::Gather(Gather::SegmentPool { pooling, .. }) => Some(pooling),
                _ => None,
            })
            .collect();
        assert_eq!(pooled, [pooling], "`{id}` pools as its spec states");
        assert!(
            !trace
                .values
                .iter()
                .any(|v| matches!(v.def, Def::Input(RuntimeInput::ReadoutRows))),
            "`{id}` reads no readout rows: the guest picks no row"
        );
    }
}
