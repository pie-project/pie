//! The SDK's standard sampler programs as launch packages: what the VM lowers.

use eta_compiler::codegen::launch::LaunchPackage;
use eta_dsl::Builder;
use eta_dsl::channel::Channel;
use eta_dsl::dtype;
use eta_dsl::sampler::{self, Knobs, Shape, Slots};
use eta_ir::registry::Stage;
use eta_ir::registry::{Axis, OutputDecl};

fn logits_decl(vocab: u32) -> OutputDecl {
    OutputDecl {
        name: "logits".into(),
        axis: Axis::Row,
        width: vocab,
        dtype: eta_ir::Dtype::F32,
        layers: 0,
        readout: true,
    }
}

fn leak<T>(t: T) -> &'static T {
    Box::leak(Box::new(t))
}

/// `shape`'s decode fire over `vocab` as a launch package.
pub(crate) fn package(vocab: u32, shape: &Shape) -> LaunchPackage {
    fire(vocab, shape, false)
}

/// `shape`'s decode fire over `vocab`, or (`prefill`) its prompt's last fire, the next fire's
/// token and histogram carried on.
pub(crate) fn fire(vocab: u32, shape: &Shape, prefill: bool) -> LaunchPackage {
    let knob = |on: bool, value: Channel| on.then(|| leak(value));
    let inverse = knob(
        shape.temperature,
        Channel::from(vec![sampler::inverse_temperature(0.7)]),
    );
    let top_p = knob(shape.top_p, Channel::from(vec![0.9f32]));
    let top_k = knob(shape.top_k, Channel::from(vec![40u32]));
    let min_p = knob(shape.min_p, Channel::from(vec![0.05f32]));
    let repetition = knob(shape.repetition, Channel::from(vec![1.3f32]));
    let frequency = knob(shape.frequency, Channel::from(vec![0.4f32]));
    let presence = knob(shape.presence, Channel::from(vec![0.6f32]));
    let penalized = shape.repetition || shape.frequency || shape.presence;
    let hist = penalized.then(|| {
        (
            Channel::from(vec![0.0f32; vocab as usize]),
            Channel::from(vec![0.0f32; vocab as usize]),
        )
    });
    let logprobs = shape.logprobs.map(|top| {
        let values = Channel::new([1 + top], dtype::f32).capacity(4);
        let ids = (top > 0).then(|| Channel::new([top], dtype::i32).capacity(4));
        (values, ids)
    });
    let slots: &'static Slots = leak(Slots {
        rng: Channel::from([0x9e37u32, 1]),
        hist,
        mask: None,
        logprobs,
    });
    let tok_in = leak(Channel::new([1], dtype::i32).capacity(4));
    let out = leak(Channel::new([1], dtype::i32).capacity(4));
    let indptr = leak(Channel::from(vec![0u32, 1]));
    let logprob_top = shape.logprobs;
    let mut b = Builder::new(vocab, 16);
    b.outputs(vec![vec![logits_decl(vocab)]]);
    b.bind_port(eta_ir::registry::Port::EmbedIndptr, indptr);
    b.stage(Stage::Epilogue, move || {
        let t = |c: Option<&'static Channel>| c.map(|c| eta_dsl::value::reshape(c.read(), []));
        let knobs = Knobs {
            temperature: t(inverse),
            top_p: t(top_p),
            top_k: t(top_k),
            min_p: t(min_p),
            repetition: t(repetition),
            frequency: t(frequency),
            presence: t(presence),
            logprobs: logprob_top,
        };
        if prefill {
            let hist = slots.hist.as_ref().map(|_| {
                (
                    Channel::from(vec![0.0f32; vocab as usize]),
                    Channel::from(vec![0.0f32; vocab as usize]),
                )
            });
            let carried = (Channel::new([1], dtype::i32), hist);
            let mode = eta_dsl::sampler::LogprobsMode::RawLogprobs;
            sampler::prefill_with(vocab, &knobs, mode, slots, out, Some(&carried));
        } else {
            sampler::decode(vocab, &knobs, slots, tok_in, out);
        }
    });
    let traced = b.build().expect("the standard sampler traces");
    let bound = eta_ir::validate::bind(
        traced.container().clone(),
        vec![vec![logits_decl(vocab)]],
        eta_ir::registry::EngineCaps::default(),
    )
    .expect("the sampler binds");
    let stages = eta_compiler::plan::compile_bound(&bound);
    eta_compiler::codegen::launch::build(&bound, &stages)
}
