//! The sampler's rows, by the host interpreter: a token is picked from an f32
//! row whatever changes it, and logprobs are scored over one, against f64.

use eta_compiler::eval::interp::{Instance, NoKernels, PassInputs, Value};

use eta_dsl::Channel;
use eta_dsl::builder::Builder;
use eta_dsl::prelude::*;
use eta_dsl::sampler::{Knobs, LogprobsMode, sample};

fn leak<T>(v: T) -> &'static T {
    Box::leak(Box::new(v))
}

const TOP: u32 = 10;
const INVERSE: f32 = 1.25;
const TOP_K: u32 = 12;
const FREQUENCY: f32 = 0.3;

/// What a step is asked beside its logits; by default, the plain greedy one.
#[derive(Clone, Copy, Default)]
struct Asked {
    /// Penalized by one count of token 3.
    penalized: bool,
    /// Under a grammar's packed mask that bars token 0 alone.
    masked: bool,
    /// Drawn at a temperature under this seed.
    drawn: Option<u32>,
    /// Cut to [`TOP_K`], where drawn.
    cut: bool,
    scored: Option<LogprobsMode>,
}

/// The token picked of `logits`, and, `scored`, its logprob and the [`TOP`]
/// likeliest.
fn step(logits: &[f32], asked: Asked) -> (i32, Vec<f32>) {
    let scored = asked.scored;
    let vocab = logits.len() as u32;
    let tok: &'static Channel = leak(Channel::new([1], dtype::i32));
    tok.put([1i32]);
    let indptr: &'static Channel = leak(Channel::from([0u32, 1]));
    let rng = vec![asked.drawn.unwrap_or(0), 1];
    let words: Vec<u32> = (0..vocab.div_ceil(32))
        .map(|w| !u32::from(w == 0))
        .collect();
    let (state, bits) = (rng.clone(), words.clone());
    let rng: &'static Channel = leak(Channel::from(rng));
    let words: &'static Channel = leak(Channel::from(words));
    let token: &'static Channel = leak(Channel::new([1], dtype::i32));
    let values: &'static Channel = leak(Channel::new([1 + TOP], dtype::f32));
    let mut b = Builder::new(vocab, 4);
    b.outputs(crate::outputs::logits(vocab));
    b.bind_port(Port::EmbedTokens, tok);
    b.bind_port(Port::EmbedIndptr, indptr);
    b.stage(Stage::Epilogue, move || {
        let knobs = Knobs {
            temperature: asked.drawn.map(|_| Tensor::constant(INVERSE)),
            top_p: None,
            top_k: asked.cut.then(|| Tensor::constant(TOP_K)),
            min_p: None,
            repetition: None,
            frequency: asked.penalized.then(|| Tensor::constant(FREQUENCY)),
            presence: None,
            logprobs: scored.map(|_| TOP),
        };
        let counts = cast(eq(iota(vocab), broadcast(3u32, [vocab])), dtype::f32);
        let histogram = asked.penalized.then_some((&counts, &counts));
        let mask = asked.masked.then(|| words.read());
        let r = rng.read();
        let mode = scored.unwrap_or_default();
        let (said, _, landed) = sample(vocab, &knobs, mode, &r, histogram, mask.as_ref());
        tok.put(reshape(&said, [1]));
        token.put(reshape(&said, [1]));
        if let Some(landed) = landed {
            values.put(&landed.logprobs);
        }
    });
    token.note_host_take();
    if scored.is_some() {
        values.note_host_take();
    }
    let traced = b.build().expect("the sampler traces");
    let bound = eta_ir::validate::bind(
        traced.container().clone(),
        crate::outputs::logits(vocab),
        eta_ir::registry::EngineCaps::default(),
    )
    .expect("the sampler binds");
    let at = |ch: &Channel| {
        let order = traced.channel_order();
        order
            .iter()
            .position(|&gid| gid == ch.gid())
            .map(|i| i as u32)
    };
    // (a channel the step does not read is none of its)
    let seeds: Vec<(u32, Value)> = [
        (at(tok), Value::I32(vec![1])),
        (at(indptr), Value::U32(vec![0, 1])),
        (at(rng), Value::U32(state)),
        (at(words), Value::U32(bits)),
    ]
    .into_iter()
    .filter_map(|(at, value)| Some((at?, value)))
    .collect();
    let mut inst = Instance::new(&bound, &seeds).unwrap();
    let inputs = PassInputs {
        outputs: vec![("logits".into(), 0, Value::F32(logits.to_vec()))],
    };
    let report = inst.step(&bound, &inputs, &mut NoKernels).unwrap();
    assert!(report.committed, "{:?}", report.missed);
    let Value::I32(said) = inst.host_take(&bound, at(token).unwrap()).unwrap() else {
        panic!("a token is an i32");
    };
    let landed = scored.map_or(Vec::new(), |_| {
        match inst.host_take(&bound, at(values).unwrap()).unwrap() {
            Value::F32(x) => x,
            other => panic!("not f32: {other:?}"),
        }
    });
    (said[0], landed)
}

/// Ten values from 20 down to 4.5 under it, between which bf16 keeps no more
/// than a 32nd, over a tail; the largest not the first.
fn row() -> Vec<f32> {
    let mut row: Vec<f32> = (0..4099u32)
        .map(|i| (i * 7919 % 20_000) as f32 / 1000.0 - 10.0)
        .collect();
    for i in 0..10u16 {
        row[usize::from(i) * 311 + 3] = 20.0 - 0.5 * f32::from(9 - i);
    }
    row
}

/// The log-softmax of `row` at `token`, then its [`TOP`] largest.
fn reference(row: &[f64], token: i32) -> Vec<f64> {
    let largest = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mass: f64 = row.iter().map(|x| (x - largest).exp()).sum();
    let mut all: Vec<f64> = row.iter().map(|x| x - largest - mass.ln()).collect();
    let chosen = all[token as usize];
    all.sort_by(|a, b| b.total_cmp(a));
    [&[chosen], &all[..TOP as usize]].concat()
}

fn close(got: &[f32], want: &[f64]) {
    assert_eq!(got.len(), want.len());
    for (got, want) in got.iter().zip(want) {
        let off = (f64::from(*got) - want).abs();
        assert!(off < 1e-5, "{got} for {want}");
    }
}

#[test]
fn a_logprob_is_scored_in_f32_and_changes_no_draw() {
    let logits = row();
    let raw = Asked {
        scored: Some(LogprobsMode::RawLogprobs),
        ..Asked::default()
    };
    let (token, landed) = step(&logits, raw);
    let wide: Vec<f64> = logits.iter().map(|&x| f64::from(x)).collect();
    let want = reference(&wide, token);
    assert!((want[1] - want[10] - 4.5).abs() < 1e-9);
    close(&landed, &want);
    assert_eq!(step(&logits, Asked::default()).0, token);

    // The row a draw was made from: penalized, scaled, all but its largest cut.
    let plain = Asked {
        penalized: true,
        drawn: Some(7),
        cut: true,
        ..Asked::default()
    };
    let processed = Asked {
        scored: Some(LogprobsMode::ProcessedLogprobs),
        ..plain
    };
    let (token, landed) = step(&logits, processed);
    let mut drawn = wide;
    drawn[3] -= f64::from(FREQUENCY);
    let mut order: Vec<usize> = (0..drawn.len()).collect();
    order.sort_by(|&a, &b| drawn[b].total_cmp(&drawn[a]));
    for &cut in &order[TOP_K as usize..] {
        drawn[cut] = f64::NEG_INFINITY;
    }
    drawn.iter_mut().for_each(|x| *x *= f64::from(INVERSE));
    close(&landed, &reference(&drawn, token));
    assert_eq!(step(&logits, plain).0, token);
}

/// The two best, 9 over 7 by three thousandths, are one bf16 number.
#[test]
fn a_mask_or_a_penalty_makes_no_tie_of_two_tokens() {
    let mut logits = row();
    (logits[7], logits[9]) = (30.485, 30.488);
    let bits = eta_ir::types::bf16_bits;
    assert_eq!(bits(logits[7]), bits(logits[9]));
    let greedy = |penalized, masked| {
        let asked = Asked {
            penalized,
            masked,
            ..Asked::default()
        };
        step(&logits, asked).0
    };
    assert_eq!(greedy(false, false), 9);
    assert_eq!(greedy(false, true), 9, "under a mask");
    assert_eq!(greedy(true, false), 9, "under a penalty");
    assert_eq!(greedy(true, true), 9, "under both");

    // A draw under a mask that bars nothing it would say is the draw without.
    let near: Vec<f32> = (0..4099u32)
        .map(|i| 20.0 + (i % 61) as f32 / 1000.0)
        .collect();
    for seed in 0..24 {
        let drawn = |masked| {
            let asked = Asked {
                masked,
                drawn: Some(seed),
                ..Asked::default()
            };
            step(&near, asked).0
        };
        assert_ne!(drawn(false), 0, "the token the mask bars");
        assert_eq!(drawn(true), drawn(false), "seed {seed}");
    }
}
