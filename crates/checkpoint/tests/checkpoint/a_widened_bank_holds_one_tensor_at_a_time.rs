//! A bank of NVFP4 experts widened to bf16 on the host, as Inkling 2's 4-bit
//! release lands on Metal (`models/inkling2.poem`, `mlx_experts_widened`):
//! its u32 words read as e2m1 pairs, each times its e4m3 block scale, then
//! each expert times its gain. A landing of many such banks holds one
//! bank's widening at a time, whether the walk streams (as a load and an
//! import do) or lands into an arena: what the walk holds at once is no
//! more than what one bank's widening declares, however many banks the
//! model has, and no value of a bank is held wider than the planes the
//! plan declares for it. And what lands is each code times its scales,
//! rounded once to bf16.

#![allow(
    unsafe_code,
    reason = "a counting allocator: the system's, with a count beside it"
)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use checkpoint::codec::fp8::fp8_e4m3_to_f32;
use checkpoint::contract::{Expr, ModelContract, TensorContract, TensorType};
use checkpoint::executor::Execution;
use checkpoint::executor::sink::TensorSink;
use checkpoint::file::read::parse_metadata;
use checkpoint::plan::{LoadPlan, StorageTarget, compile, compile_streaming};
use checkpoint::types::{BackendKind, DType, Encoding, QuantScheme, QuantSpec};

/// Counts what the calling thread holds of the heap, and the most it has.
struct Counting;

thread_local! {
    static HELD: Cell<isize> = const { Cell::new(0) };
    static PEAK: Cell<isize> = const { Cell::new(0) };
}

fn count(delta: isize) {
    let _ = HELD.try_with(|held| {
        let now = held.get() + delta;
        held.set(now);
        let _ = PEAK.try_with(|peak| peak.set(peak.get().max(now)));
    });
}

// SAFETY: every call is the system allocator's, the count beside it.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        count(layout.size() as isize);
        // SAFETY: the caller's contract, passed on to the system allocator unchanged.
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        count(layout.size() as isize);
        // SAFETY: the caller's contract, passed on to the system allocator unchanged.
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        count(-(layout.size() as isize));
        // SAFETY: the caller's contract, passed on to the system allocator unchanged.
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        count(new_size as isize - layout.size() as isize);
        // SAFETY: the caller's contract, passed on to the system allocator unchanged.
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static COUNTING: Counting = Counting;

/// The most this thread holds past what it held when `run` began.
fn peak_of(run: impl FnOnce()) -> usize {
    let base = HELD.with(Cell::get);
    PEAK.with(|peak| peak.set(base));
    run();
    (PEAK.with(Cell::get) - base).max(0) as usize
}

const EXPERTS: usize = 4;
const ROWS: usize = 128;
const COLS: usize = 512;
const GROUP: usize = 16;

fn code(bank: usize, at: usize) -> u8 {
    ((at * 7 + bank * 3 + at / 13) % 16) as u8
}

fn scale_code(bank: usize, block: usize) -> u8 {
    // positive e4m3 normals and subnormals, no NaN
    ((block * 11 + bank * 5) % 0x77) as u8
}

fn gain(bank: usize, expert: usize) -> f32 {
    0.25 + (bank * EXPERTS + expert) as f32 / 8.0
}

const E2M1: [f32; 16] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
];

fn write(dir: &std::path::Path, banks: usize) {
    let mut writer = ztensor::Writer::create(dir.join("model.zt")).expect("the container opens");
    let elements = EXPERTS * ROWS * COLS;
    // the container takes its names in order
    let mut names: Vec<(String, usize)> = Vec::new();
    for bank in 0..banks {
        for part in ["gain", "scales", "weight"] {
            names.push((format!("b{bank}.{part}"), bank));
        }
    }
    names.sort();
    for (name, bank) in names {
        if name.ends_with(".weight") {
            let mut bytes = vec![0u8; elements / 2];
            for (at, byte) in bytes.iter_mut().enumerate() {
                *byte = code(bank, 2 * at) | code(bank, 2 * at + 1) << 4;
            }
            let shape = vec![EXPERTS as u64, ROWS as u64, (COLS / 8) as u64];
            writer
                .add(&name, shape, ztensor::Leaf::U32, &bytes)
                .expect("the words land");
        } else if name.ends_with(".scales") {
            let scales: Vec<u8> = (0..elements / GROUP).map(|b| scale_code(bank, b)).collect();
            let shape = vec![EXPERTS as u64, ROWS as u64, (COLS / GROUP) as u64];
            writer
                .add(&name, shape, ztensor::Leaf::U8, &scales)
                .expect("the scales land");
        } else {
            let gains: Vec<u8> = (0..EXPERTS)
                .flat_map(|e| gain(bank, e).to_le_bytes())
                .collect();
            writer
                .add(&name, vec![EXPERTS as u64], ztensor::Leaf::F32, &gains)
                .expect("the gains land");
        }
    }
    writer.finish().expect("the container closes");
}

fn raw(shape: &[usize], dtype: DType) -> TensorType {
    TensorType::raw(shape.iter().map(|&n| n as i64).collect(), dtype)
}

/// Each bank as `mlx_experts_widened` lands it: words, e4m3 scales, their
/// f32 widening, the blocked product, the gains, the bank.
fn contract(banks: usize) -> ModelContract {
    let full = [EXPERTS, ROWS, COLS];
    let held = [EXPERTS, ROWS, COLS / GROUP];
    let nvfp4 = TensorType::new(
        full.iter().map(|&n| n as i64).collect(),
        Encoding::Quant(QuantSpec {
            scheme: QuantScheme::Nvfp4E2M1E4M3,
            logical_dtype: DType::Bf16,
            bits_per_element: 4,
            group_size: GROUP as u32,
            channel_axis: None,
        }),
    );
    let f32 = Encoding::Raw(DType::F32);
    let bf16 = Encoding::Raw(DType::Bf16);
    let mut tensors = Vec::new();
    for bank in 0..banks {
        let at = |leaf: &str| format!("b{bank}.{leaf}");
        tensors.extend([
            TensorContract::inferred(
                at("words"),
                Expr::src(at("weight")),
                Encoding::Raw(DType::U32),
            )
            .internal(),
            TensorContract::inferred(
                at("e4m3"),
                Expr::src(at("scales")).transmute(raw(&held, DType::E4m3)),
                Encoding::Raw(DType::E4m3),
            )
            .internal(),
            TensorContract::inferred(
                at("f32"),
                Expr::out(at("e4m3")).cast(f32.clone()),
                f32.clone(),
            )
            .internal(),
            TensorContract::inferred(
                at("blocked"),
                Expr::out(at("words"))
                    .transmute(nvfp4.clone())
                    .scale_per_block(Expr::out(at("f32"))),
                bf16.clone(),
            )
            .internal(),
            TensorContract::new(
                at("gain"),
                Expr::src(at("gain")).transmute(raw(&[EXPERTS, 1, 1], DType::F32)),
                vec![EXPERTS as i64, 1, 1],
                f32.clone(),
            )
            .internal(),
            TensorContract::inferred(
                format!("bank{bank}"),
                Expr::out(at("blocked")).scale_per_block(Expr::out(at("gain"))),
                bf16.clone(),
            ),
        ]);
    }
    ModelContract {
        alignment: 256,
        tensors,
        groups: Vec::new(),
        factors: Default::default(),
    }
}

/// Takes each landed bank's bytes and keeps only whether they are right.
struct Checking {
    landed: usize,
}

impl TensorSink for Checking {
    fn publish(&mut self, name: &str, bytes: &[u8]) -> Result<(), checkpoint::error::Error> {
        let bank: usize = name
            .strip_prefix("bank")
            .expect("a bank")
            .parse()
            .expect("its index");
        assert_eq!(bytes.len(), EXPERTS * ROWS * COLS * 2, "{name}'s bytes");
        for (at, value) in bytes.as_chunks::<2>().0.iter().enumerate() {
            let expert = at / (ROWS * COLS);
            let blocked = half::bf16::from_f32(
                E2M1[code(bank, at) as usize] * fp8_e4m3_to_f32(scale_code(bank, at / GROUP)),
            );
            let want = half::bf16::from_f32(blocked.to_f32() * gain(bank, expert));
            assert_eq!(
                half::bf16::from_le_bytes(*value).to_bits(),
                want.to_bits(),
                "{name}[{at}]"
            );
        }
        self.landed += 1;
        Ok(())
    }
}

fn metal() -> StorageTarget {
    StorageTarget::for_backend(BackendKind::Metal, 0, 1)
}

/// Every byte the plan declares for its buffers: all of a bank's widening
/// held at once, for a plan of one bank.
fn declared(plan: &LoadPlan) -> usize {
    plan.buffers
        .iter()
        .map(|buffer| buffer.bytes as usize)
        .sum()
}

fn land(dir: &std::path::Path, plan: &LoadPlan, streaming: bool) -> (usize, usize) {
    let mut sink = Checking { landed: 0 };
    let mut scratch = vec![
        0u8;
        if streaming {
            0
        } else {
            plan.memory.arena_bytes() as usize
        }
    ];
    let mut backing: &mut [u8] = &mut scratch;
    let peak = peak_of(|| {
        let run = Execution::new(plan, dir).sink(&mut sink);
        let run = if streaming {
            run.streaming()
        } else {
            run.arena(&mut backing)
        };
        run.run().expect("the banks land on the host");
    });
    (peak, sink.landed)
}

#[test]
fn a_widened_bank_holds_one_tensor_at_a_time() {
    let one = tempfile::tempdir().expect("a scratch directory");
    write(one.path(), 1);
    let metadata = parse_metadata(one.path()).expect("the checkpoint reads");
    let bound = declared(&compile_streaming(&metadata, &contract(1), metal()).expect("one bank"));

    const BANKS: usize = 6;
    let dir = tempfile::tempdir().expect("a scratch directory");
    write(dir.path(), BANKS);
    let metadata = parse_metadata(dir.path()).expect("the checkpoint reads");
    let arena = compile(&metadata, &contract(BANKS), metal()).expect("the arena plan");
    let streamed =
        compile_streaming(&metadata, &contract(BANKS), metal()).expect("the streamed plan");
    for (what, plan, streaming) in [("an arena", &arena, false), ("a stream", &streamed, true)] {
        let (peak, landed) = land(dir.path(), plan, streaming);
        assert_eq!(landed, BANKS, "{what} lands every bank");
        assert!(
            peak <= bound,
            "landing {BANKS} banks through {what} held {peak} bytes at once; one bank's \
             whole widening declares {bound}"
        );
    }
}
