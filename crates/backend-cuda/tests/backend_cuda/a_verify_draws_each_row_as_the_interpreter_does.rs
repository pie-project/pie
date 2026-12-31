//! A sampling verify's epilogue (`sampler::says`, as the drafted rounds trace
//! it): a draw a row, each from its row cut by top-k and top-p. The device
//! draws the tokens the host interpreter draws, over a vocabulary a trained
//! model's rows span.

use backend_cuda::device::Context;
use backend_cuda::program::session::Fired;
use engine::{ChannelId, ProgramRegistration};
use eta_compiler::codegen::program::{Backend, emit_program};
use eta_compiler::eval::interp::{Instance, NoKernels, PassInputs, Value};
use eta_compiler::plan::compile_bound;
use eta_dsl::prelude::*;
use eta_dsl::{Traced, sampler};
use eta_exec::Extents;
use eta_ir::registry::{EngineCaps, GeometryClass};
use eta_ir::validate::bind;

const ROWS: u32 = 5;
const VOCAB: u32 = 151_936;
const TEMPERATURE: f32 = 0.8;

fn leak(channel: Channel) -> &'static Channel {
    Box::leak(Box::new(channel))
}

/// The trace, and its logits, noise and draws channels.
fn traced(logits: Vec<f32>) -> (Traced, [u64; 3]) {
    let logits = leak(Channel::from_shaped([ROWS, VOCAB], logits));
    let noise = leak(Channel::from([0u32, 0]));
    let draws = leak(Channel::new([ROWS], dtype::i32));
    let mut b = Builder::new(VOCAB, 16);
    b.stage(Stage::Epilogue, move || {
        let knobs = sampler::Knobs {
            temperature: Some(Tensor::constant(sampler::inverse_temperature(TEMPERATURE))),
            top_p: Some(Tensor::constant(0.95f32)),
            top_k: Some(Tensor::constant(20u32)),
            min_p: None,
            repetition: None,
            frequency: None,
            presence: None,
            logprobs: None,
        };
        let r = noise.read();
        draws.put(sampler::says(&logits.read(), ROWS, VOCAB, &knobs, Some(&r)));
    });
    draws.note_host_take();
    let gids = [logits, noise, draws].map(Channel::gid);
    (b.build().expect("the verify epilogue traces"), gids)
}

struct Noise(u64);

impl Noise {
    fn unit(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 11) as f64 / (1u64 << 53) as f64) as f32
    }
    fn gaussian(&mut self) -> f32 {
        let (u, v) = (self.unit().max(1e-12), self.unit());
        (-2.0 * u.ln()).sqrt() * (core::f32::consts::TAU * v).cos()
    }
}

#[test]
fn a_verify_draws_each_row_as_the_interpreter_does() {
    if !crate::common::require_device() {
        return;
    }
    let mut noise = Noise(0x0bad_cafe_1234_5678);
    let mut logits: Vec<f32> = (0..ROWS * VOCAB).map(|_| noise.gaussian() * 3.5).collect();
    // Each row likes a few tokens well, as a trained model's do.
    for r in 0..ROWS as usize {
        for (n, x) in [1_000, 7_919, 20_011].into_iter().enumerate() {
            logits[r * VOCAB as usize + x + r] = 15.0 - n as f32 * 0.7;
        }
    }
    let (traced, gids) = traced(logits.clone());
    let at = |name: &str| {
        let gid = gids[["logits", "noise", "draws"]
            .iter()
            .position(|n| *n == name)
            .unwrap()];
        traced
            .channel_order()
            .iter()
            .position(|&g| g == gid)
            .unwrap() as u32
    };
    let bound = bind(
        traced.container().clone(),
        vec![vec![crate::bound::logits_decl(VOCAB)]],
        EngineCaps::default(),
    )
    .expect("the epilogue binds");
    let stages = compile_bound(&bound);
    let context = Context::bind(0, None).expect("a device context");
    let backend = Backend::parse(backend_cuda::api::CODEGEN).expect("the engine's codegen backend");
    let registration = ProgramRegistration {
        program_hash: bound.hash,
        emitted_kernels: emit_program(backend, &stages, &bound),
        emitter_version: backend.emitter_version(),
        region_analysis: eta_compiler::codegen::cuda::region_analysis::analyze_program(&stages),
        launch: eta_compiler::codegen::launch::build(&bound, &stages),
        ..Default::default()
    };
    let mut plane = crate::guest::alone_plane();
    let program = plane
        .register(&context, &registration)
        .expect("the epilogue compiles");
    let count = bound.container.channels.len();
    let ids: Vec<ChannelId> = (1..=count as u64).map(ChannelId).collect();
    let (mut agree, mut total) = (0, 0);
    for draw in 0..8u32 {
        let seeds = vec![
            (at("logits"), Value::F32(logits.clone())),
            (at("noise"), Value::U32(vec![17 + draw, 3 * draw])),
        ];
        let mut reference = Instance::new(&bound, &seeds).expect("the interpreter instantiates");
        let stepped = reference
            .step(&bound, &PassInputs::default(), &mut NoKernels)
            .expect("the interpreter steps");
        assert!(stepped.committed, "the reference did not commit");
        let Value::I32(want_draws) = reference.host_take(&bound, at("draws")).unwrap() else {
            panic!("draws are i32");
        };
        let wire: Vec<(u32, Vec<u8>)> = seeds.iter().map(|(c, v)| (*c, v.to_le_bytes())).collect();
        let instance = plane
            .bind(
                program,
                &wire,
                Extents {
                    row_count: ROWS,
                    sampled_rows: ROWS,
                    query_len: ROWS,
                    ..Extents::default()
                },
                GeometryClass::Host,
                eta_ir::registry::PortMask::NONE,
                false,
                &vec![None; count],
                &ids,
                crate::guest::alone_slots(&plane, program),
                &crate::guest::alone_span,
                context.stream(),
            )
            .expect("the epilogue binds an instance");
        let fired = plane.fire(&context, instance).expect("the fire runs");
        assert!(matches!(fired, Fired::Committed), "{fired:?}");
        let session = plane.instance_mut(instance).expect("the instance");
        let draws: Vec<i32> = session
            .take(at("draws"))
            .expect("the draws read")
            .expect("draws")
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| i32::from_le_bytes(*c))
            .collect();
        total += draws.len();
        agree += draws
            .iter()
            .zip(&want_draws)
            .filter(|(a, b)| a == b)
            .count();
        if draws != want_draws {
            eprintln!("draw {draw}: the device drew {draws:?}, the interpreter {want_draws:?}");
        }
    }
    assert_eq!(
        agree, total,
        "the verify drew other tokens than the interpreter"
    );
}
