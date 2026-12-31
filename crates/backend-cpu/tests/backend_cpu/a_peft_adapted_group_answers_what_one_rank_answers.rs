//! Adapters at both column-parallel (`q`, `up`) and row-parallel (`o`, `down`)
//! projections: one rank and two answer the same in f32, a plain lane answers
//! bit for bit what the model without them does, and they add no `AllReduce`.

use std::collections::BTreeMap;
use std::sync::Arc;

use backend_cpu::forward::{Output, Values};
use backend_cpu::{Exchange, Forward, Group};
use poem::star::{Deploy, Knobs, Program, Source};
use poem_compiler::testing;
use poem_ir::{Collective, Dtype, Operation, Platform, Request, Trace};

const MODEL: &str = "peft-tp-micro";
const HIDDEN: usize = 32;
const INTER: usize = 64;
const RANK: usize = 4;

fn package() -> Program {
    let src = format!(
        r#"
def make_layer(hidden, inter):
    return struct(
        q = linear(hidden, hidden, dtype.bf16),
        o = linear(hidden, hidden, dtype.bf16),
        up = linear(hidden, inter, dtype.bf16),
        down = linear(inter, hidden, dtype.bf16),
    )

s = struct(
    embed = embed(64, {HIDDEN}, dtype.bf16),
    layers = [make_layer({HIDDEN}, {INTER})],
    head = linear({HIDDEN}, 64, dtype.bf16),
)

def forward(s, inputs):
    x = s.embed(inputs.tokens())
    for l in s.layers:
        # Column-parallel q -> elementwise silu -> Row-parallel o -> residual
        h = ops.elemwise.silu(l.q(x))
        x = ops.elemwise.add(x, l.o(h))
        # Column-parallel up -> elementwise silu -> Row-parallel down -> residual
        m = ops.elemwise.silu(l.up(x))
        x = ops.elemwise.add(x, l.down(m))
    output("logits", s.head(x))

def model():
    return program(s, forward)
"#
    );
    let source = Source::files([("peft_tp.poem", src.as_str())]).unwrap();
    Program::open(&source, "peft_tp.poem").unwrap_or_else(|e| panic!("{e:#}"))
}

/// The projections an adapter corrects.
const SITES: [&str; 4] = ["layers.0.q", "layers.0.o", "layers.0.up", "layers.0.down"];

fn lowered(sites: &[&str], tp: u32) -> Trace {
    let deploy = Deploy {
        tp,
        ..poem_compiler::catalog::one_rank(Dtype::Bf16, Dtype::Bf16)
    };
    let knobs = Knobs {
        adapters: (sites.iter())
            .map(|path| ((*path).to_string(), RANK as u32))
            .collect(),
        ..Knobs::default()
    };
    let trace = package()
        .trace(MODEL, Platform::Cuda, &knobs)
        .unwrap_or_else(|e| panic!("{e:#}"));
    let mut trace = poem_compiler::catalog::lowered(trace, &deploy).expect("peft micro lowers");
    for decl in &mut trace.values {
        if let poem_ir::Ty::Tensor { dtype, .. } = &mut decl.ty
            && *dtype == Dtype::Bf16
        {
            *dtype = Dtype::F32;
        }
    }
    trace
}

fn fnv(name: &str) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for byte in name.as_bytes() {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

fn plane(name: &str, count: usize) -> Vec<f32> {
    let mut seed = fnv(name);
    (0..count)
        .map(|_| {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            (((seed >> 33) as f32 / (1u64 << 31) as f32) - 0.5) * 0.25
        })
        .collect()
}

fn adapter_planes(tag: &str) -> BTreeMap<String, Vec<f32>> {
    let specs = [
        ("layers.0.q", HIDDEN, HIDDEN),
        ("layers.0.o", HIDDEN, HIDDEN),
        ("layers.0.up", HIDDEN, INTER),
        ("layers.0.down", INTER, HIDDEN),
    ];
    let seeded = |name: String, count| {
        let values = plane(&format!("{tag}:{name}"), count);
        (name, values)
    };
    (specs.into_iter())
        .flat_map(|(path, width, out)| {
            [
                seeded(format!("{path}.lora_a"), RANK * width),
                seeded(format!("{path}.lora_b"), out * RANK),
            ]
        })
        .collect()
}

fn logits(outs: Vec<Output>) -> Vec<f32> {
    match outs.into_iter().find(|o| o.name == "logits") {
        Some(Output {
            values: Values::F32(v),
            ..
        }) => v,
        _ => panic!("missing f32 logits output"),
    }
}

fn run_one(
    trace: &Trace,
    group: Option<Group>,
    tokens: &[u32],
    adapter: Option<usize>,
    adapters: &[BTreeMap<String, Vec<f32>>],
) -> Vec<f32> {
    let mut fwd = Forward::new(trace.clone(), group, &plane).expect("forward loads");
    for (slot, map) in adapters.iter().enumerate() {
        fwd.bind_adapter(slot, map).expect("bind adapter");
    }
    let word = trace
        .facts
        .word(&Request::new(tokens.len() as u32, false).adapted(adapter.is_some()));
    let route = adapter.map_or(-1i32, |s| s as i32);
    let routes = vec![route; tokens.len()];
    logits(
        fwd.step_adapted(tokens, 0, word, &routes)
            .expect("step_adapted runs"),
    )
}

fn run_tp(
    trace: &Trace,
    ranks: usize,
    tokens: &[u32],
    adapter: Option<usize>,
    adapters: &[BTreeMap<String, Vec<f32>>],
) -> Vec<Vec<f32>> {
    let exchange = Exchange::new(ranks);
    std::thread::scope(|scope| {
        let handles: Vec<_> = (0..ranks)
            .map(|rank| {
                let exchange = Arc::clone(&exchange);
                scope.spawn(move || {
                    run_one(
                        trace,
                        Some(Group { rank, exchange }),
                        tokens,
                        adapter,
                        adapters,
                    )
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    })
}

#[test]
fn adapters_at_four_projections_match_across_tp_with_no_extra_allreduce() {
    let plain_tp2 = lowered(&[], 2);
    let peft_tp1 = lowered(&SITES, 1);
    let peft_tp2 = lowered(&SITES, 2);

    // Zero extra AllReduce collectives compared to the unadapted model.
    let count_allreduce = |t: &Trace| {
        t.nodes
            .iter()
            .filter(|n| matches!(n.op, Operation::Collective(Collective::AllReduce { .. })))
            .count()
    };
    assert_eq!(
        count_allreduce(&peft_tp2),
        count_allreduce(&plain_tp2),
        "adapters over col/row-parallel projections add no AllReduce collectives"
    );

    let adapters = [adapter_planes("adp0"), adapter_planes("adp1")];
    let tokens = [3u32, 17, 42, 9];

    // Plain lane matches unadapted model bit-for-bit and TP=1 == TP=2 within FP32 rounding.
    let plain_ref = run_one(&lowered(&[], 1), None, &tokens, None, &[]);
    let peft_plain_tp1 = run_one(&peft_tp1, None, &tokens, None, &adapters);
    assert_eq!(
        plain_ref, peft_plain_tp1,
        "unadapted lane must be bit-exact with base model"
    );
    let peft_plain_tp2 = run_tp(&peft_tp2, 2, &tokens, None, &adapters);
    for (rank, out) in peft_plain_tp2.iter().enumerate() {
        let diff = testing::worst(&peft_plain_tp1, out);
        assert!(diff < 1e-5, "plain rank {rank} diff {diff}");
    }

    // Adapted lanes (adapter 0 and adapter 1): TP=1 vs TP=2 parity across all 4 PEFT sites.
    let adp0_tp1 = run_one(&peft_tp1, None, &tokens, Some(0), &adapters);
    let adp1_tp1 = run_one(&peft_tp1, None, &tokens, Some(1), &adapters);
    assert!(
        testing::worst(&peft_plain_tp1, &adp0_tp1) > 1e-3,
        "adapter 0 must visibly perturb logits"
    );
    assert!(
        testing::worst(&adp0_tp1, &adp1_tp1) > 1e-3,
        "adapter 0 and adapter 1 must produce distinct logits"
    );

    for (slot, ref_out) in [(0usize, &adp0_tp1), (1usize, &adp1_tp1)] {
        let ranks = run_tp(&peft_tp2, 2, &tokens, Some(slot), &adapters);
        for (rank, out) in ranks.iter().enumerate() {
            let diff = testing::worst(ref_out, out);
            assert!(
                diff < 1e-5,
                "adapter {slot} TP=2 rank {rank} diverges from TP=1 by {diff}"
            );
        }
    }
}
