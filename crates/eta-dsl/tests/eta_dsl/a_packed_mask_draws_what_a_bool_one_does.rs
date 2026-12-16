//! A step's grammar mask is packed words or a bool a token: the standard
//! sampler draws the same tokens, and lands the same logprobs, under either.

use eta_compiler::eval::interp::{Instance, NoKernels, PassInputs, Value};
use eta_dsl::Channel;
use eta_dsl::builder::Builder;
use eta_dsl::prelude::*;
use eta_dsl::sampler::{self, Knobs, LogprobsMode, Shape, Slots};
use eta_ir::registry::EngineCaps;

/// Not a whole number of words.
const VOCAB: u32 = 1003;
const STEPS: usize = 6;

fn leak<T>(v: T) -> &'static T {
    Box::leak(Box::new(v))
}

/// The next of a fixed sequence of numbers.
fn next(state: &mut u64) -> u64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    *state
}

/// What `shape` draws over the steps' logits and masks: each step's token
/// and logprobs.
fn drawn(
    shape: Shape,
    mode: LogprobsMode,
    steps: &[(Vec<f32>, Vec<bool>)],
    packed: bool,
) -> Vec<Vec<Value>> {
    let vocab = VOCAB as usize;
    let tok_in = leak(Channel::from([0i32]));
    let indptr = leak(Channel::from([0u32, 1]));
    let mask = leak(if packed {
        Channel::new([VOCAB.div_ceil(32)], dtype::u32)
    } else {
        Channel::new([VOCAB], dtype::bool)
    });
    mask.note_host_put();
    let out = leak(Channel::new([1], dtype::i32));
    out.note_host_take();
    let rng = Channel::from([17u32, 1]);
    let penalized = shape.repetition || shape.frequency || shape.presence;
    let hist = penalized.then(|| {
        (
            Channel::from(vec![0.0f32; vocab]),
            Channel::from(vec![0.0f32; vocab]),
        )
    });
    let logprobs = shape.logprobs.map(|top| {
        let values = Channel::new([1 + top], dtype::f32);
        values.note_host_take();
        let ids = (top > 0).then(|| {
            let ids = Channel::new([top], dtype::i32);
            ids.note_host_take();
            ids
        });
        (values, ids)
    });
    let slots = leak(Slots {
        rng,
        hist,
        mask: Some(mask.clone()),
        logprobs,
    });

    let mut b = Builder::new(VOCAB, 4);
    b.outputs(crate::outputs::logits(VOCAB));
    b.bind_port(Port::EmbedTokens, tok_in);
    b.bind_port(Port::EmbedIndptr, indptr);
    b.stage(Stage::Epilogue, move || {
        let f = |on: bool, v: f32| on.then(|| Tensor::constant(v));
        let knobs = Knobs {
            temperature: f(shape.temperature, sampler::inverse_temperature(0.8)),
            top_p: f(shape.top_p, 0.9),
            top_k: shape.top_k.then(|| Tensor::constant(20u32)),
            min_p: f(shape.min_p, 0.02),
            repetition: f(shape.repetition, 1.3),
            frequency: f(shape.frequency, 0.4),
            presence: f(shape.presence, 0.6),
            logprobs: shape.logprobs,
        };
        sampler::decode_with(VOCAB, &knobs, mode, slots, tok_in, out);
    });
    let traced = b.build().expect("the step traces");
    let caps = EngineCaps::default();
    let bound = eta_ir::validate::bind(
        traced.container().clone(),
        crate::outputs::logits(VOCAB),
        caps,
    )
    .expect("the step binds");
    let at = |ch: &Channel| {
        let place = traced
            .channel_order()
            .iter()
            .position(|&gid| gid == ch.gid());
        place.expect("the channel is the trace's") as u32
    };

    let mut seeds = vec![
        (at(tok_in), Value::I32(vec![0])),
        (at(indptr), Value::U32(vec![0, 1])),
        (at(&slots.rng), Value::U32(vec![17, 1])),
    ];
    if let Some((counts, present)) = &slots.hist {
        for channel in [counts, present] {
            seeds.push((at(channel), Value::F32(vec![0.0; vocab])));
        }
    }
    let mut instance = Instance::new(&bound, &seeds).unwrap();
    let mut landed = Vec::new();
    for (logits, allowed) in steps {
        let words = allowed
            .chunks(32)
            .map(|bits| (0..bits.len()).fold(0, |word, i| word | u32::from(bits[i]) << i));
        let value = if packed {
            Value::U32(words.collect())
        } else {
            Value::Bool(allowed.clone())
        };
        instance.host_put(&bound, at(mask), value).unwrap();
        let inputs = PassInputs {
            outputs: vec![("logits".into(), 0, Value::F32(logits.clone()))],
        };
        let fired = instance.step(&bound, &inputs, &mut NoKernels).unwrap();
        assert!(fired.committed, "{:?}", fired.missed);
        let mut read = vec![instance.host_take(&bound, at(out)).unwrap()];
        if let Some((values, ids)) = &slots.logprobs {
            for channel in std::iter::once(values).chain(ids) {
                read.push(instance.host_take(&bound, at(channel)).unwrap());
            }
        }
        landed.push(read);
    }
    landed
}

#[test]
fn a_packed_mask_draws_what_a_bool_one_does() {
    let mut state = 0x9e37_79b9_7f4a_7c15;
    let steps: Vec<(Vec<f32>, Vec<bool>)> = (0..STEPS)
        .map(|step| {
            let logits = (0..VOCAB).map(|_| (next(&mut state) % 2000) as f32 / 100.0 - 10.0);
            let logits = logits.collect();
            // From most tokens allowed to a few, the last one always.
            let rare = [2, 3, 10, 50, 200, 1000][step];
            let mut allowed: Vec<bool> = (0..VOCAB)
                .map(|_| next(&mut state).is_multiple_of(rare))
                .collect();
            *allowed.last_mut().unwrap() = true;
            (logits, allowed)
        })
        .collect();

    let every = Shape {
        temperature: true,
        top_p: true,
        top_k: true,
        min_p: true,
        repetition: true,
        frequency: true,
        presence: true,
        logprobs: Some(5),
    };
    let mut shapes = sampler::standard();
    shapes.push(("every knob".into(), every));
    for (name, shape) in shapes {
        for mode in [LogprobsMode::RawLogprobs, LogprobsMode::ProcessedLogprobs] {
            let bools = drawn(shape, mode, &steps, false);
            assert_eq!(drawn(shape, mode, &steps, true), bools, "{name}");
            for (step, read) in bools.iter().enumerate() {
                let Value::I32(token) = &read[0] else {
                    panic!("{name}: a token is an i32")
                };
                assert!(steps[step].1[token[0] as usize], "{name}: step {step}");
            }
        }
    }
}
