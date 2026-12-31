#![cfg(feature = "cuda")]
//! Each op over token rows, in a program of its own fired on the card,
//! answers what the host forward answers of the same rows, whatever a lane of
//! another side holds ahead of it.

use crate::common::{stored, written};
use backend_cuda::{Boot, EveryRung, Knobs, Lane, Shell};
use poem::{Dtype, Request};
use poem_compiler::Budget;
use poem_ir::{Param, Trace};

/// A program, the sides its lanes take, and how far a logit may stand from
/// the host's, of the row's largest.
struct Case {
    name: &'static str,
    weights: &'static str,
    forward: &'static str,
    sides: &'static [&'static str],
    bar: f32,
}

/// Routed experts at `route`'s picks.
macro_rules! routed {
    ($route:literal) => {
        concat!(
            "x = s.embed(inputs.tokens())\n    ",
            $route,
            "\n    x = ops.linear.weighted_sum(",
            "ops.linear.indexed_matmul(x, s.bank, routes, k), weights).read()\n    ",
            "output('logits', ops.linear.lm_head(x, s.head))",
        )
    };
}

const GROUPED: Case = Case {
    name: "a sigmoid route limited to its best groups",
    weights: "embed = embed(64, 64), router = linear(64, 16), bank = weight([16, 64, 64]), \
              head = linear(64, 64)",
    forward: routed!(
        "k = 4; rule = routing.sigmoid(renormalize = True, scaling = 2.5); \
         routes, weights = ops.linear.moe_route(s.router(x), 16, 4, rule, groups = (8, 2))"
    ),
    sides: &[],
    bar: 0.016,
};

const CASES: &[Case] = &[
    GROUPED,
    Case {
        name: "a softmax route over f32 scores",
        weights: "embed = embed(64, 64), router = linear(64, 8), bank = weight([8, 64, 64]), \
                  head = linear(64, 64)",
        forward: routed!(
            "k = 2; scores = ops.linear.matmul_f32(x, s.router); \
             routes, weights = ops.linear.moe_route(scores, 8, 2, routing.softmax())"
        ),
        ..GROUPED
    },
    // (the sum keeps the weight's `[C]` shape: read as a column, it ran past it)
    Case {
        name: "a number beside a channel weight",
        weights: "embed = embed(64, 64), alpha = weight([64], dtype.f32)",
        forward: "x = s.embed(inputs.tokens()).read().cast(dtype.f32)
    output('logits', x / (s.alpha + 1e-9))",
        bar: 1e-5,
        ..GROUPED
    },
    Case {
        name: "a gather by weighted taps",
        weights: "table = weight([64, 64])",
        forward: "ids = inputs.tokens()
    w = ops.elemwise.scale(0.01, ids.cast(dtype.f32))
    y = ops.gather.embed_weighted(ids, w, s.table, 64)
    output('logits', y.read().cast(dtype.f32))",
        bar: 0.0,
        ..GROUPED
    },
    Case {
        name: "a cut leaving an empty half",
        weights: "embed = embed(64, 64), head = linear(64, 64)",
        forward: "x, _ = ops.gather.split_cols(s.embed(inputs.tokens()), 64)
    output('logits', ops.linear.lm_head(x.read(), s.head))",
        ..GROUPED
    },
    Case {
        name: "attention heads mixed both ways and multiplied",
        weights: "embed = embed(64, 128), kv = state([tokens, 2, 8, 16]), \
                  down = weight([5, 8]), up = weight([5, 8]), by_head = weight([8, 16, 16]), \
                  head = linear(128, 64)",
        forward: "x = s.embed(inputs.tokens())
    k, v = s.kv.append(x, x)
    x = ops.gather.reshape(ops.attention(x, k, v, 16, 0.25), [8, 16])
    x = ops.linear.einsum('mhd,nh->mnd', x, s.down)
    x = ops.linear.einsum('mhd,hn->mnd', x, s.up)
    x = ops.linear.einsum('mbk,bnk->mbn', x, s.by_head)
    output('logits', ops.linear.lm_head(ops.gather.reshape(x, [128]).read(), s.head))",
        ..GROUPED
    },
    Case {
        name: "each side's own head products",
        weights: "embed = embed(64, 128), mix = weight([8, 8]), near = weight([8, 16, 16]), \
                  far = weight([8, 16, 16]), head = linear(128, 64)",
        forward: "switch('side', ['near', 'far'])
    near = fact.switch('side', 'near')
    x = ops.gather.reshape(s.embed(inputs.tokens()), [8, 16])
    mixed = lambda x: ops.linear.einsum('mhd,nh->mnd', x, s.mix)
    by = lambda x, w: ops.linear.einsum('mbk,bnk->mbn', mixed(x), w)
    x = merge([by(x.on(near), s.near), by(x.on(~near), s.far)])
    output('logits', ops.linear.lm_head(ops.gather.reshape(x, [128]).read(), s.head))",
        sides: &["near", "far"],
        ..GROUPED
    },
    // (each arm made over every row of the fire, and kept to its own as it joins)
    Case {
        name: "a merge of arms made over every row",
        weights: "embed = embed(64, 128), head = linear(128, 64)",
        forward: "switch('side', ['kept', 'zeroed'])
    kept = fact.switch('side', 'kept')
    doubled = ops.elemwise.scale(2.0, s.embed(inputs.tokens()))
    x = merge([doubled.on(kept), ops.elemwise.scale(0.0, doubled).on(~kept)])
    output('logits', ops.linear.lm_head(x.read(), s.head))",
        sides: &["kept", "zeroed"],
        ..GROUPED
    },
    // (heads, rank and both widths unlike, so no stride stands for another)
    Case {
        name: "a latent query absorbed",
        weights: "embed = embed(64, 60), head = linear(45, 64), kv_b = linear(9, 160)",
        forward: "x = ops.attn.mla_absorb_q(s.embed(inputs.tokens()), s.kv_b, 5, 9, 12, 20)
    output('logits', ops.linear.lm_head(x.read(), s.head))",
        bar: 0.01,
        ..GROUPED
    },
    Case {
        name: "a latent output absorbed",
        weights: "embed = embed(64, 45), head = linear(100, 64), kv_b = linear(9, 160)",
        forward: "x = ops.attn.mla_absorb_out(s.embed(inputs.tokens()), s.kv_b, 5, 9, 12, 20)
    output('logits', ops.linear.lm_head(x.read(), s.head))",
        bar: 0.01,
        ..GROUPED
    },
];

const PROMPT: [u32; 7] = [3, 41, 9, 27, 60, 14, 33];

impl Case {
    fn trace(&self) -> Trace {
        let entry = format!(
            "def forward(s, inputs):\n    {}\n\ndef model():\n    \
             return program(struct({}), forward)\n",
            self.forward, self.weights
        );
        written(self.name, &entry)
    }
}

/// `n` values in `[-0.5, 0.5)`, the walk a plane's name seeds.
fn units(name: &str, n: usize) -> Vec<f32> {
    let mut seed = crate::common::fnv(name);
    (0..n)
        .map(|_| {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            ((seed >> 33) as f32 / (1u64 << 31) as f32) - 0.5
        })
        .collect()
}

/// `value` cut to a bf16, toward zero.
fn cut(value: f32) -> f32 {
    f32::from_bits(value.to_bits() & 0xffff_0000)
}

/// A plane by its name, bf16; an f32 one kept off zero, as a divisor is.
fn plane(param: &Param) -> Vec<f32> {
    let n = param.shape.iter().product::<u64>() as usize;
    let drawn = units(&param.name, n).into_iter();
    match param.dtype {
        Dtype::F32 => drawn.map(|v| v + 0.75).collect(),
        _ => drawn.map(cut).collect(),
    }
}

/// The host's logits over `tokens`.
fn host(trace: &Trace, tokens: &[u32], word: u64) -> Vec<f32> {
    let named = |name: &str, _: usize| {
        let param = trace.params.iter().find(|param| param.name == name);
        plane(param.expect("a plane of the trace"))
    };
    let mut host = backend_cpu::Forward::new(trace.clone(), None, &named)
        .expect("the host loads")
        .at_context(128, 16);
    let outs = host.step(tokens, 0, word).expect("the host steps");
    let logits = outs.into_iter().find(|out| out.name == "logits");
    let backend_cpu::forward::Values::F32(rows) = logits.expect("logits").values else {
        panic!("float logits")
    };
    rows
}

#[test]
fn every_row_op_answers_the_host() {
    if !crate::common::require_device() {
        return;
    }
    let mut wrong = Vec::new();
    for case in CASES {
        let trace = case.trace();
        let (dir, path, contract) = stored(&trace, &plane);
        let slots = case.sides.len().max(1) as u32;
        let mut shell = Shell::load(Boot {
            knobs: Knobs {
                profiles: Some(dir.path().to_path_buf()),
                every_rung: Some(EveryRung::To(128)),
                ..Knobs::default()
            },
            ..crate::common::boot(
                trace.clone(),
                &contract,
                &path,
                Budget::new(slots, 256),
                128,
                slots,
            )
        })
        .unwrap_or_else(|why| panic!("{}: it loads: {why}", case.name));
        for rows in 1..=PROMPT.len() {
            // Each lane's own tokens: a row of another's is told apart.
            let lanes: Vec<(u64, Vec<u32>)> = (0..slots as usize)
                .map(|at| {
                    let mut request = Request::new(rows as u32, false);
                    if let Some(side) = case.sides.get(at) {
                        request = request.switched("side", side);
                    }
                    let mut tokens = PROMPT.to_vec();
                    tokens.rotate_left(3 * at);
                    (trace.facts.word(&request), tokens[..rows].to_vec())
                })
                .collect();
            let fired: Vec<Lane<'_>> = (lanes.iter().enumerate())
                .map(|(slot, (word, tokens))| Lane {
                    slot: slot as u32,
                    word: *word,
                    tokens,
                })
                .collect();
            for slot in 0..slots {
                shell.open(slot).expect("a slot opens");
            }
            let got = shell.fire(&fired).expect("the lanes fire");
            for (at, ((word, tokens), got)) in lanes.iter().zip(&got).enumerate() {
                // The host may read out every row, the card its last.
                let want = host(&trace, tokens, *word);
                let want = want[want.len().saturating_sub(got.len())..].to_vec();
                let most = want.iter().fold(1e-3f32, |most, v| most.max(v.abs()));
                let off = (got.iter().zip(&want))
                    .any(|(g, w)| (g - w).abs() > case.bar * most || g.is_nan());
                if off || got.len() != want.len() {
                    let name = case.name;
                    wrong.push(format!(
                        "{name}, {rows} rows, lane {at}: {got:?}, the host {want:?}"
                    ));
                }
            }
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));

    // The groups' limit changes the pick, so a route blind to it is seen.
    let everywhere = Case {
        forward: routed!(
            "k = 4; rule = routing.sigmoid(renormalize = True, scaling = 2.5); \
             routes, weights = ops.linear.moe_route(s.router(x), 16, 4, rule)"
        ),
        ..GROUPED
    };
    let [limited, free] = [GROUPED, everywhere].map(|case| {
        let trace = case.trace();
        let word = trace.facts.word(&Request::new(7, false));
        host(&trace, &PROMPT, word)
    });
    let apart = poem_compiler::testing::worst(&limited, &free);
    let most = limited.iter().fold(0.0f32, |most, v| most.max(v.abs()));
    assert!(apart > 0.1 * most, "{apart} of {most}");
}
