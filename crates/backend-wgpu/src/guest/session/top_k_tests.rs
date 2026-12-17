//! A guest's top-k on the device, run from its own tables and steps as a
//! bind lays them (`eta_exec::tables::stage_tables`,
//! `backend_gpu::guest::Compiled`), against a host reference that orders
//! keys as the runtime does: each row's elements by their sort key (`sort_key`:
//! the value descending, a NaN past every number, the zeros one key) then
//! their index, its first `k`. And the same pass timed, for the
//! before-and-after table of a change to the top-k's ladder.

use super::Library;
use crate::device::{Buffer, Context, present};
use backend_gpu::guest::Compiled;
use eta_compiler::codegen::launch::LaunchPackage;
use eta_compiler::codegen::steps::Bases;
use eta_compiler::plan::compile_bound;
use eta_dsl::Traced;
use eta_dsl::prelude::*;
use eta_ir::op::tags;
use eta_ir::registry::{Axis, EngineCaps, OutputDecl, Port};

pub(super) fn leak(channel: Channel) -> &'static Channel {
    Box::leak(Box::new(channel))
}

pub(super) fn logits(vocab: u32) -> Vec<Vec<OutputDecl>> {
    vec![vec![OutputDecl {
        name: "logits".into(),
        axis: Axis::Row,
        width: vocab,
        dtype: eta_ir::Dtype::F32,
        layers: 0,
        readout: true,
    }]]
}

/// An epilogue taking `rows` rows of `vocab` from a channel and putting
/// each row's top `k` values and indices.
fn top_k_program(rows: u32, vocab: u32, k: u32) -> Traced {
    let mut b = Builder::new(vocab, 16);
    b.outputs(logits(vocab));
    b.bind_port(Port::EmbedTokens, leak(Channel::from([42i32])));
    b.bind_port(Port::EmbedIndptr, leak(Channel::from([0u32, 1])));
    b.bind_port(Port::Fold, leak(Channel::from([u32::MAX])));
    let x_in = leak(Channel::seeded([rows, vocab], dtype::f32));
    let values = leak(Channel::new([rows, k], dtype::f32));
    let indices = leak(Channel::new([rows, k], dtype::i32));
    b.stage(Stage::Epilogue, move || {
        let (v, i) = top_k(x_in.take(), k);
        values.put(&v);
        indices.put(cast(&i, dtype::i32));
    });
    b.build().expect("the top-k epilogue traces")
}

pub(super) fn package(traced: &Traced, vocab: u32) -> LaunchPackage {
    let caps = EngineCaps {
        lora: true,
        attn_page_mask: true,
    };
    let bound = eta_ir::validate::bind(traced.container().clone(), logits(vocab), caps)
        .expect("the program binds");
    eta_compiler::codegen::launch::build(&bound, &compile_bound(&bound))
}

/// The runtime's `sort_key`.
fn sort_key(x: f32) -> u32 {
    if x.is_nan() {
        return u32::MAX;
    }
    let b = if x == 0.0 { 0 } else { x.to_bits() };
    let asc = if b & 0x8000_0000 != 0 {
        !b
    } else {
        b | 0x8000_0000
    };
    u32::MAX - asc
}

/// Each row's top `k` indices, as the reference orders them.
fn reference(values: &[f32], rows: u32, vocab: u32, k: u32) -> Vec<u32> {
    let mut out = Vec::new();
    for row in values.chunks(vocab as usize).take(rows as usize) {
        let mut order: Vec<u32> = (0..vocab).collect();
        order.sort_by_key(|&i| (sort_key(row[i as usize]), i));
        out.extend(order.into_iter().take(k.min(vocab) as usize));
    }
    out
}

/// One stage's pass laid in one segment: its four tables, its status, its
/// step records and its heap, every part at the device's table alignment.
pub(super) struct Bench {
    device: Context,
    library: Library,
    segment: Buffer,
    pipelines: Vec<wgpu::ComputePipeline>,
    groups: Vec<u32>,
    records: Vec<u64>,
    /// Which steps are the benched node's.
    top: Vec<bool>,
    status: u64,
    heap: u64,
    offsets: Vec<u64>,
    input: u32,
    outputs: (u32, u32),
    pub scratch: u64,
    /// The ladder the benched node takes.
    pub ladder: eta_compiler::codegen::steps::Ladder,
    /// Its steps' grids, workgroups each.
    pub grids: Vec<u32>,
}

fn up(at: u64, align: u64) -> u64 {
    at.next_multiple_of(align)
}

impl Bench {
    /// `rows` rows of `vocab`, top `k`, on the first device; `None` where
    /// there is none. `resident` is the workgroups the device holds at once,
    /// as the load measures them (`rates`'s `resident_workgroups`).
    pub(super) fn new(rows: u32, vocab: u32, k: u32, resident: u32) -> Option<Bench> {
        Bench::of(&top_k_program(rows, vocab, k), vocab, tags::TOP_K, resident)
    }

    /// The epilogue `traced` over rows of `vocab`, its first node of `tag`
    /// the one benched: its first argument the input, its results the
    /// outputs read.
    pub(super) fn of(traced: &Traced, vocab: u32, tag: u8, resident: u32) -> Option<Bench> {
        if !present() {
            return None;
        }
        let package = package(traced, vocab);
        let plan = &package.plans[0];
        let compiled = Compiled::of(&package).expect("the stage lowers");
        let steps = &compiled.stage(0).expect("one stage").steps;
        let tables = eta_exec::tables::stage_tables(plan, &eta_exec::Extents::default())
            .expect("the stage lays out");
        let device = Context::bind(
            &crate::api::DeviceBoot::default(),
            engine::Allowance {
                budget: Some(8 << 30),
            },
        )
        .expect("the device binds");
        device.hold_resident(resident);
        let align = device.table_align();
        let stride = backend_gpu::guest::session::step_stride(align);

        let mut at = 0u64;
        let mut lay = |bytes: u64| {
            let here = at;
            at = up(at + bytes.max(4), align);
            here
        };
        let table_at: Vec<u64> = tables.tables.iter().map(|t| lay(t.len() as u64)).collect();
        let status = lay(eta_exec::STATUS_BYTES as u64);
        let records_at = lay(stride * steps.len() as u64);
        let heap = lay(tables.scratch);
        let mut segment = Buffer::zeroed(&device, up(at, 4096), backend_gpu::books::owners::TEST)
            .expect("the segment");
        for (bytes, &at) in tables.tables.iter().zip(&table_at) {
            segment.write(at, bytes).expect("a table");
        }
        let word = |byte: u64| u32::try_from(byte / 4).expect("a word");
        let bases = Bases {
            status: word(status),
            descs: word(table_at[0]),
            params: word(table_at[1]),
            offs: word(table_at[2]),
            cfg: word(table_at[3]),
            heap: word(heap),
        };
        let records =
            backend_gpu::guest::session::step_records(steps, &tables.areas, stride, bases);
        segment.write(records_at, &records).expect("the records");

        let outbox = Buffer::with(
            &device,
            4096,
            crate::device::alloc::Memory::Readback,
            backend_gpu::books::owners::GUEST,
        )
        .expect("the outbox");
        let library = Library::build(&device, super::Pool::new(vec![outbox]), &[&segment], None)
            .expect("the library");
        let pipelines = steps
            .iter()
            .map(|step| library.pipeline(step.call).expect("the call's pipeline"))
            .collect();
        let groups =
            backend_gpu::guest::session::step_groups(plan, &tables.descriptors, steps, resident);
        let node = plan
            .ops
            .iter()
            .position(|op| op.tag == tag)
            .expect("a node of the tag");
        let top_steps = steps
            .iter()
            .map(|step| step.node as usize == node)
            .collect();
        let top = &plan.ops[node];
        let grids = groups
            .iter()
            .zip(steps)
            .filter(|(_, step)| step.node as usize == node)
            .map(|(&groups, _)| groups)
            .collect();
        // Its results' ids: each op's results follow every earlier op's.
        let first: u32 = plan.ops[..node]
            .iter()
            .map(|op| u32::from(op.result_count))
            .sum();
        let input = top.args[0];
        Some(Bench {
            device,
            library,
            segment,
            pipelines,
            groups,
            records: (0..steps.len() as u64)
                .map(|s| records_at + s * stride)
                .collect(),
            top: top_steps,
            status,
            heap,
            offsets: tables.offsets.clone(),
            input,
            outputs: (first, first + 1),
            scratch: tables.scratch,
            ladder: eta_compiler::codegen::steps::ladder_of(plan, node, tag),
            grids,
        })
    }

    pub(super) fn load(&mut self, values: &[f32]) {
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        let at = self.heap + self.offsets[self.input as usize];
        self.segment.write(at, &bytes).expect("the input");
    }

    /// One pass; its time from submit to landing, ns, by the host's clock
    /// across the submit and the wait (wgpu's Metal backend times no frame
    /// inside an encoder).
    pub(super) fn pass(&mut self) -> u64 {
        self.segment
            .write(self.status, &[0u8; eta_exec::STATUS_BYTES])
            .expect("the status");
        let group = self
            .library
            .group(&self.segment, &self.segment)
            .expect("the group");
        let frame = self.device.frame().expect("a frame");
        for ((pipeline, &groups), &record) in
            self.pipelines.iter().zip(&self.groups).zip(&self.records)
        {
            frame
                .dispatch_over(
                    "top-k bench",
                    pipeline,
                    group,
                    &[u32::try_from(record).expect("an offset")],
                    Some(&self.library.no_seat),
                    [groups, 1, 1],
                )
                .expect("a dispatch");
        }
        (frame.commit_timed().expect("the pass lands") * 1e9) as u64
    }

    /// The top-k node's steps alone, `reps` times over in one frame (each
    /// time reads the input as the last left it, and writes the same), and
    /// the frame's time from submit to landing over `reps`, ns: the submit
    /// and the wait spread over the reps.
    pub(super) fn time(&mut self, reps: u32) -> f64 {
        let group = self
            .library
            .group(&self.segment, &self.segment)
            .expect("the group");
        let frame = self.device.frame().expect("a frame");
        for _ in 0..reps {
            for (((pipeline, &groups), &record), _) in self
                .pipelines
                .iter()
                .zip(&self.groups)
                .zip(&self.records)
                .zip(&self.top)
                .filter(|(_, top)| **top)
            {
                frame
                    .dispatch_over(
                        "top-k bench",
                        pipeline,
                        group,
                        &[u32::try_from(record).expect("an offset")],
                        Some(&self.library.no_seat),
                        [groups, 1, 1],
                    )
                    .expect("a dispatch");
            }
        }
        frame.commit_timed().expect("the frame lands") * 1e9 / f64::from(reps)
    }

    fn words(&self, at: u64, n: usize) -> Vec<u32> {
        let mut bytes = vec![0u8; n * 4];
        self.segment.read(at, &mut bytes).expect("a read");
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|w| u32::from_le_bytes(*w))
            .collect()
    }

    /// The status's first word, and the first result's first `n` words.
    pub(super) fn read_first(&self, n: usize) -> (u32, Vec<u32>) {
        let status = self.words(self.status, 1)[0];
        (
            status,
            self.words(self.heap + self.offsets[self.outputs.0 as usize], n),
        )
    }

    /// The status's first word, and the values and indices the pass put.
    pub(super) fn read(&self, n: usize) -> (u32, Vec<u32>, Vec<u32>) {
        let status = self.words(self.status, 1)[0];
        let values = self.words(self.heap + self.offsets[self.outputs.0 as usize], n);
        let indices = self.words(self.heap + self.offsets[self.outputs.1 as usize], n);
        (status, values, indices)
    }
}

/// The workgroups this test's device holds at once, as the load measured
/// them on it (`rates`: `resident_workgroups`, 131 on an M5 Max).
pub(super) const RESIDENT: u32 = 131;

pub(super) fn rows_of(rows: u32, vocab: u32, seed: u64, shape: &str) -> Vec<f32> {
    let mut state = seed;
    let mut unit = move || {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((state >> 40) as f32 / 8_388_608.0) - 1.0
    };
    let n = (rows * vocab) as usize;
    match shape {
        // Every element one value: the top `k` all ties, by index.
        "ties" => vec![0.5; n],
        // A few values each many times, and NaNs.
        "coarse" => (0..n)
            .map(|i| {
                let u = unit();
                if i % 97 == 3 {
                    f32::NAN
                } else {
                    (u * 4.0).round()
                }
            })
            .collect(),
        _ => (0..n).map(|_| unit() * 8.0).collect(),
    }
}

fn check(rows: u32, vocab: u32, k: u32, shape: &str) {
    let Some(mut bench) = Bench::new(rows, vocab, k, RESIDENT) else {
        return;
    };
    let values = rows_of(rows, vocab, 0x5eed ^ u64::from(rows * vocab + k), shape);
    // Each row by its own select where its state takes fewer bytes than the
    // sort's area of a row, and the `k` within its candidates.
    let selects = k <= eta_compiler::codegen::steps::SELECT_CAP
        && u64::from(eta_compiler::codegen::wgsl::SELECT_WORDS) * 4 < u64::from(vocab) * 16;
    assert_eq!(
        bench.ladder == eta_compiler::codegen::steps::Ladder::SelectRows,
        selects,
        "{rows}x{vocab} top {k}: {:?}",
        bench.ladder
    );
    bench.load(&values);
    bench.pass();
    let kept = k.min(vocab);
    let (status, got_values, got_indices) = bench.read((rows * kept) as usize);
    assert_eq!(status, 0, "{rows}x{vocab} top {k} ({shape}) faulted");
    let want = reference(&values, rows, vocab, k);
    assert_eq!(
        got_indices, want,
        "{rows}x{vocab} top {k} ({shape}): indices"
    );
    for (j, (&got, &index)) in got_values.iter().zip(&want).enumerate() {
        let row = j / kept as usize;
        let expect = values[row * vocab as usize + index as usize].to_bits();
        assert_eq!(got, expect, "{rows}x{vocab} top {k} ({shape}): value {j}");
    }
}

#[test]
fn a_top_k_answers_the_reference_at_every_row_count() {
    for (rows, vocab, k) in [
        (1, 5000, 20),
        (8, 5000, 20),
        (40, 3000, 1),
        // More rows than the grid's workgroups: a row a workgroup, each
        // walking several.
        (200, 3000, 5),
        // The candidates' every slot.
        (2, 4096, 1024),
        (3, 262_144, 20),
        // The sort's rows.
        (5, 100, 100),
        (3, 64, 64),
        (2, 4096, 1025),
    ] {
        for shape in ["spread", "ties", "coarse"] {
            check(rows, vocab, k, shape);
        }
    }
}

/// The top-k's time a pass (the least of `SAMPLES` frames of `REPS` passes
/// each, after a warm frame), at row counts and vocabularies prompt scoring
/// and decode sampling take.
/// Run alone, the device otherwise idle:
/// `cargo test --release -p backend-wgpu --features wgpu --lib top_k_bench -- --ignored --nocapture`.
#[test]
#[ignore = "a benchmark: run alone on an idle device"]
fn top_k_bench() {
    const SAMPLES: usize = 7;
    const REPS: u32 = 20;
    for vocab in [32_000u32, 151_936, 262_144] {
        for rows in [1u32, 8, 40, 64] {
            for k in [1u32, 20] {
                let Some(mut bench) = Bench::new(rows, vocab, k, RESIDENT) else {
                    return;
                };
                bench.load(&rows_of(rows, vocab, 7, "spread"));
                bench.time(REPS);
                let least = (0..SAMPLES)
                    .map(|_| bench.time(REPS))
                    .fold(f64::INFINITY, f64::min);
                eprintln!(
                    "TOPK vocab {vocab} rows {rows} k {k}: {:.1} us (scratch {} bytes)",
                    least / 1e3,
                    bench.scratch
                );
            }
        }
    }
}
