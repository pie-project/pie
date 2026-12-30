#![cfg(feature = "device")]
//! An adapter landed in the pool goes with its planes when their chunk moves.

use crate::common::{Weights, contract_for};
use std::path::Path;

use backend_cuda::adapter::{planes_of, sink_of};
use backend_cuda::{Boot, Graphs, Lane, Seated, Shell};
use engine::fire::Readout;
use eta_compiler::plan::compile_bound;
use eta_ir::container::{ChanDType, ChannelDecl, HostRole, StageProgram, TraceContainer};
use eta_ir::op::Op;
use eta_ir::registry::Stage;
use eta_ir::types::Shape;
use poem::{
    Dtype, ForwardHybrid, Input, Platform, Request, StateRows, Weight, fact, ops, trace_hybrid,
};
use poem_compiler::Budget;
use poem_compiler::testing;
use poem_ir::Builtin;

const VOCAB: u32 = 64;
const WIDTH: u64 = 128;
const HEAD_DIM: u32 = 64;
const HEADS: u32 = 2;
const SM_SCALE: f32 = 0.125;
const KV_ROW: &str = "kv";
const PAGE: u32 = 16;
const PROMPT: u32 = 24;
const RANK: u64 = 16;
const BANK_A: &str = "layer.0.lora_a";
const BANK_B: &str = "layer.0.lora_b";

/// One attention layer whose output an adapted row corrects.
struct Micro;

impl ForwardHybrid for Micro {
    fn states(&self) -> StateRows {
        let mut spec = StateRows::new();
        let plane = u64::from(HEADS) * u64::from(HEAD_DIM);
        spec.kv(KV_ROW, Dtype::Bf16, [plane, plane], HEAD_DIM);
        spec
    }

    fn forward(&self, inputs: Input) {
        let w = |name: &str, out: u64, inner: u64| Weight::sym(name, [out, inner], Dtype::Bf16);
        let plane = u64::from(HEADS) * u64::from(HEAD_DIM);
        let table = w("embed", u64::from(VOCAB), WIDTH);
        let x = ops::gather::embed(&inputs.tokens(), &table, VOCAB);
        let q = ops::linear::matmul(&x, &w("q", plane, WIDTH));
        let k = ops::linear::matmul(&x, &w("k", plane, WIDTH));
        let v = ops::linear::matmul(&x, &w("v", plane, WIDTH));
        ops::attn::kv_append(
            &k,
            Some(&v),
            inputs.kv(KV_ROW),
            &inputs.write_page(KV_ROW),
            &inputs.write_offset(KV_ROW),
        );
        let a = ops::attn::attend(
            &q, &inputs, KV_ROW, HEADS, HEADS, HEAD_DIM, SM_SCALE, None, None, None, false, None,
            None, false, false,
        );
        let o = ops::linear::matmul(&a, &w("o", WIDTH, plane));
        let bank_a = poem::AdapterWeight::sym(BANK_A, [RANK, WIDTH], Dtype::Bf16);
        let bank_b = poem::AdapterWeight::sym(BANK_B, [WIDTH, RANK], Dtype::Bf16);
        let adapted = fact::has(Builtin::Adapted);
        let h_adp = ops::linear::adapter_matmul(&x.on(adapted.clone()), &bank_a);
        let delta = ops::linear::adapter_matmul(&h_adp, &bank_b);
        let o_adp = ops::elemwise::residual_add(&delta, &o.on(adapted.clone()));
        let o = poem::Value::merge(vec![o_adp, o.on(!adapted)]);
        let h = ops::elemwise::residual_add(&o, &x);
        let logits = ops::linear::lm_head(&h, &table);
        poem::output("logits", &logits, None);
    }
}

fn shell(trace: poem::Trace, path: &Path, lanes: u32) -> Shell {
    let contract = contract_for(&trace, path).expect("the random planes fit the trace");
    Shell::load(Boot {
        knobs: backend_cuda::Knobs {
            pin: Some((Graphs::On, None)),
            ..backend_cuda::Knobs::default()
        },
        ..crate::common::boot(trace, &contract, path, Budget::new(lanes, 64), 256, 8)
    })
    .expect("the shell loads")
}

/// The adapter a program's `lora` sink binds: its planes seeded into the
/// channels the sink reads, a bank's each.
fn planes_of_a_sink(shell: &Shell) -> Vec<(String, Vec<u8>)> {
    let chan = |shape| ChannelDecl {
        shape,
        dtype: ChanDType::Concrete(eta_ir::types::Dtype::F32),
        capacity: 1,
        host_role: HostRole::None,
        seeded: true,
    };
    let (rank, width) = (RANK as u32, WIDTH as u32);
    let container = TraceContainer {
        names: vec!["lora".to_string()],
        channels: vec![
            chan(Shape::new(&[1, rank, width]).expect("A is [layers, rank, hidden]")),
            chan(Shape::new(&[1, width, rank]).expect("B is [layers, hidden, rank]")),
            chan(Shape::vector(1)),
        ],
        ports: vec![],
        stages: vec![StageProgram {
            stage: Stage::Prologue,
            ops: vec![
                Op::ChanRead(0),
                Op::ChanRead(1),
                Op::ChanRead(2),
                Op::SinkCall {
                    name: 0,
                    args: vec![0, 1, 2],
                },
            ],
        }],
        externs: Vec::new(),
        inputs: Vec::new(),
    };
    let bound = crate::bound::logits(container, VOCAB).expect("the lora prologue binds");
    let package = eta_compiler::codegen::launch::build(&bound, &compile_bound(&bound));
    let sink = sink_of(&package)
        .expect("the sink reads")
        .expect("the program has a sink");
    let seeds = [plane(RANK * WIDTH, 7, 0.5), plane(WIDTH * RANK, 13, 0.5)];
    let seats = shell.bank_seats();
    let site = sink.site().expect("the sink names one site or none");
    sink.planes
        .iter()
        .flat_map(|(role, channel)| {
            planes_of(*role, sink.rank, site, &seeds[*channel as usize], &seats)
                .expect("a plane fits")
        })
        .collect()
}

/// An f32 plane of `count` values from a seeded ramp, `scale` wide.
fn plane(count: u64, seed: u32, scale: f32) -> Vec<u8> {
    (0..count as u32)
        .flat_map(|at| {
            let unit = ((at.wrapping_mul(2_654_435_761).wrapping_add(seed)) >> 8) as f32
                / (1u32 << 24) as f32;
            ((unit * 2.0 - 1.0) * scale).to_le_bytes()
        })
        .collect()
}

fn worst(a: &[f32], b: &[f32]) -> (f32, f32) {
    let worst = testing::worst(a, b);
    let span =
        b.iter().copied().fold(f32::MIN, f32::max) - b.iter().copied().fold(f32::MAX, f32::min);
    (worst, span)
}

/// An adapter landed in the pool answers as it did after an evacuation
/// moves its planes and another owner writes over the place they left.
#[test]
fn a_landed_adapter_follows_its_planes_through_an_evacuation() {
    if !crate::common::require_device() {
        return;
    }
    let trace = trace_hybrid("adapter-moved-micro", &Micro, Platform::Cuda);
    let dir = tempfile::tempdir().expect("a scratch directory");
    let path = Weights::random(&trace, 4111).write(dir.path());
    let mut shell = shell(trace.clone(), &path, 1);
    let facts = shell.chunk_facts().expect("the chunk facts");
    let segments = facts.segments.committed.max(1);
    shell
        .commit_segments(segments)
        .expect("the first segment commits");
    // The last two chunks of state backed: the adapter's, and a free one.
    let backed = (segments * facts.segment_chunks).min(facts.state_chunks() + 1);
    let (lies, onto) = (backed - 2, backed - 1);
    let shape = facts
        .shapes
        .iter()
        .find(|shape| shape.role == engine::chunk::SlotRole::Adapter)
        .expect("the load states the adapter's shape");
    let planes = planes_of_a_sink(&shell);
    let first = lies * shape.slots_per_chunk;
    let slots: Vec<u32> = (first..first + planes.len() as u32).collect();
    let bytes = planes[0].1.len();
    let adapter = shell
        .land_adapter(engine::InstanceId(1), &slots, planes, Vec::new())
        .expect("the adapter lands");

    let prompt: Vec<u32> = (0..PROMPT).map(|t| (t * 7 + 11) % VOCAB).collect();
    let per = 256 / PAGE;
    let fire = |shell: &mut Shell, slot: u32| -> Vec<f32> {
        shell.open(slot).expect("a slot opens");
        let pages: Vec<u32> = (slot * per..(slot + 1) * per).collect();
        let seated = Seated {
            pages: &pages,
            held: Some(0),
            adapter: Some(adapter),
            ..Seated::of(Lane {
                slot,
                word: trace.facts.word(&Request::new(PROMPT, false).adapted(true)),
                tokens: &prompt,
            })
        };
        shell
            .fire_rows(&[seated], &[Readout::Last])
            .expect("the fire serves")
            .swap_remove(0)
    };
    let places = |shell: &Shell| -> Vec<u64> {
        slots
            .iter()
            .map(|slot| {
                shell
                    .guest_span(
                        engine::chunk::SlotRole::Adapter,
                        std::slice::from_ref(slot),
                        bytes as u64,
                    )
                    .expect("a plane's slot spans")
            })
            .collect()
    };

    let before = fire(&mut shell, 0);
    let left = places(&shell);
    shell
        .evacuate(&engine::chunk::Evacuation {
            moves: vec![(lies, onto)],
        })
        .expect("the adapter's chunk moves");
    assert_ne!(places(&shell), left, "the planes moved");
    // bf16 ones.
    let other = [0x80u8, 0x3f].repeat(bytes / 2);
    for at in left {
        backend_cuda::device::alloc::stage_raw(shell.stream(), at, &other)
            .expect("another owner writes the place left");
    }
    let after = fire(&mut shell, 1);
    let (worst, span) = worst(&after, &before);
    assert!(
        worst <= span * 1e-2,
        "the adapted prompt answers otherwise after the move ({worst} of {span})"
    );
}
