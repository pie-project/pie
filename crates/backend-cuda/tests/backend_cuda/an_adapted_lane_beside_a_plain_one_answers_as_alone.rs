#![cfg(feature = "device")]
//! A plain lane runs its class's plain body whether or not the load seats
//! adapters; a decode fire with an adapted lane, alone or beside a plain one,
//! replays the captured body of its class (pure-adapted classes live in the
//! plain tier since #1755), and each lane answers what it answers alone.

use std::path::Path;

use crate::common_encoder::{Weights, contract_for};
use backend_cuda::adapter::{planes_of, sink_of};
use backend_cuda::{AdapterPlane, AdapterSource, Boot, Graphs, Lane, Seated, Shell};
use engine::fire::Readout;
use engine::live::Tally;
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
const STEPS: u32 = 4;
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

/// [`planes_of_a_sink`], landed as the engine's bind lands them. The load
/// states no adapter capacity.
fn bind_through_a_sink(shell: &mut Shell) -> u32 {
    let built = planes_of_a_sink(shell);
    let planes: Vec<AdapterPlane<'_>> = built
        .iter()
        .map(|(bank, bytes)| AdapterPlane { bank, bytes })
        .collect();
    shell
        .bind_adapter(AdapterSource::Own {
            instance: engine::InstanceId(1),
            planes: &planes,
        })
        .expect("a load stating no capacity binds a sink's adapter")
        .slot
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

#[test]
fn an_adapted_lane_beside_a_plain_one_answers_as_alone() {
    if !crate::common::require_device() {
        return;
    }
    let trace = trace_hybrid("adapter-data-micro", &Micro, Platform::Cuda);
    let dir = tempfile::tempdir().expect("a scratch directory");
    let path = Weights::random(&trace, 4111).write(dir.path());
    let mut shell = shell(trace.clone(), &path, 2);
    let adapter = bind_through_a_sink(&mut shell);

    let pages: Vec<Vec<u32>> = (0..8u32)
        .map(|slot| {
            let per = 256 / PAGE;
            (slot * per..(slot + 1) * per).collect()
        })
        .collect();
    let word = |rows: u32, adapted: bool| {
        trace
            .facts
            .word(&Request::new(rows, false).adapted(adapted))
    };
    // `(slot, tokens, held, adapter)` a lane.
    type Row<'a> = (u32, &'a [u32], u32, Option<u32>);
    let fire = |shell: &mut Shell, lanes: &[Row<'_>]| -> Vec<Vec<f32>> {
        let seated: Vec<Seated<'_>> = lanes
            .iter()
            .map(|&(slot, tokens, held, adapter)| Seated {
                pages: &pages[slot as usize],
                held: Some(held),
                adapter,
                ..Seated::of(Lane {
                    slot,
                    word: word(tokens.len() as u32, adapter.is_some()),
                    tokens,
                })
            })
            .collect();
        let want: Vec<Readout> = lanes.iter().map(|_| Readout::Last).collect();
        shell.fire_rows(&seated, &want).expect("the fire serves")
    };
    let prompt = |lane: u32| -> Vec<u32> {
        (0..PROMPT)
            .map(|t| (t * 7 + 11 + lane * 13) % VOCAB)
            .collect()
    };

    // Lane 0 plain, lane 1 adapted: batched in slots 0 and 1, alone in 2
    // and 3; the adapted lane's prompt without its adapter in slot 4.
    let adapter_of = |lane: u32| (lane == 1).then_some(adapter);
    let mut tokens = [[0u32; 2]; 2];
    for lane in 0..2u32 {
        for (side, slot) in [(0usize, lane), (1, 2 + lane)] {
            shell.open(slot).expect("a slot opens");
            let rows = fire(&mut shell, &[(slot, &prompt(lane), 0, adapter_of(lane))]);
            tokens[lane as usize][side] = argmax(&rows[0]);
        }
    }
    shell.open(4).expect("a slot opens");
    let bare = fire(&mut shell, &[(4, &prompt(1), 0, None)]).swap_remove(0);

    for step in 0..STEPS {
        let held = PROMPT + step;
        let next: Vec<[u32; 1]> = (0..2).map(|lane| [tokens[lane][0]]).collect();
        let hits = shell.body_stats().tally.hits;
        let batched = fire(
            &mut shell,
            &[
                (0, &next[0][..], held, adapter_of(0)),
                (1, &next[1][..], held, adapter_of(1)),
            ],
        );
        assert!(
            shell.body_stats().tally.hits > hits,
            "step {step}: the mixed fire replays its class's body"
        );
        for lane in 0..2u32 {
            let token = [tokens[lane as usize][1]];
            let hits = shell.body_stats().tally.hits;
            let alone =
                fire(&mut shell, &[(2 + lane, &token, held, adapter_of(lane))]).swap_remove(0);
            let replayed = shell.body_stats().tally.hits > hits;
            assert!(replayed, "step {step}: lane {lane} alone replays its body");
            let (worst, span) = worst(&batched[lane as usize], &alone);
            eprintln!("step {step} lane {lane}: worst {worst} of a span {span}");
            assert!(
                worst <= span * 1e-2,
                "step {step}: lane {lane} batched answers otherwise than alone ({worst} of {span})"
            );
            tokens[lane as usize] = [argmax(&batched[lane as usize]), argmax(&alone)];
        }
    }

    // Two lanes of one prompt, both adapted, answer as one does alone.
    for slot in [5, 6, 7] {
        shell.open(slot).expect("a slot opens");
    }
    let both = fire(
        &mut shell,
        &[
            (5, &prompt(1), 0, Some(adapter)),
            (6, &prompt(1), 0, Some(adapter)),
        ],
    );
    let alone = fire(&mut shell, &[(7, &prompt(1), 0, Some(adapter))]).swap_remove(0);
    for (at, lane) in both.iter().enumerate() {
        let (worst, span) = worst(lane, &alone);
        eprintln!("all adapted, lane {at}: worst {worst} of a span {span}");
        assert!(worst <= span * 1e-2, "lane {at} ({worst} of {span})");
    }

    // The adapter is read: the adapted lane's prompt without it answers
    // otherwise than with it.
    let with = alone;
    let (moved, span) = worst(&with, &bare);
    eprintln!("the adapter moves the prompt's logits {moved} of a span {span}");
    assert!(
        moved > span * 5e-2,
        "the adapter moves the logits ({moved} of {span})"
    );

    eprintln!("census: {:?}", shell.body_stats().tally);
    assert_eq!(
        shell.tallied(Tally::Unrecorded),
        0,
        "no fire walked unstated"
    );
    assert_eq!(
        shell.tallied(Tally::Compiled),
        0,
        "no serving fire captured a body"
    );
    assert_eq!(
        shell.tallied(Tally::BuiltInFire),
        0,
        "no fire built a kernel"
    );
}

fn argmax(row: &[f32]) -> u32 {
    row.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map_or(0, |(at, _)| at as u32)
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
