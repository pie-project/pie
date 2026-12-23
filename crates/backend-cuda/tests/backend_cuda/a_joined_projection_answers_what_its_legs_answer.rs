//! A model whose products of one activation the compiler joins (q, k and v
//! into one weight, split after) answers what the same model answers with
//! each product apart: the joined weight is its legs' rows one after the
//! other, the same values. The joined product is wider, so its kernel tiles
//! it otherwise and rounds the last bf16 place apart, over the layers a few
//! of them: on an L40S, 0.057 of a spread of 6.8 for qwen3 0.6b's 28.
//!
//! The width picks the kernel, not only its tiles: up to 16 rows a bank of
//! at least half the device's multiprocessors in 64-column tiles takes the
//! skinny skeleton, a narrower one the rows skeleton, and past them
//! cuBLASLt's first algorithm, its tile and its split of K, is the
//! shape's. A join wide enough to cross those lines sums its rows in
//! another order than its legs, and over a deep model that order apart
//! carries: Qwen 3.5 0.8B's 24 layers land 0.209 apart over a spread of
//! 12.9, past the 1.5% the rest hold. Such a model is held instead to
//! twice what the same order change moves its legs alone: the legs
//! loaded again off the skinny skeleton (`kernel.gemm.skinny_rows = 0`),
//! which moves Qwen 3.5's by 0.16 to 0.21 over 11, 21 and 41 rows with no
//! join at all. Legs that move past 1.5% themselves grant no more than
//! twice that share, 3% of the spread. A join that lands a leg's rows wrong
//! moves the logits by whole units, a leg of 16 rows as well as one of 6144.

use std::path::{Path, PathBuf};

use crate::common::fnv;
use backend_cuda::{Lane, Shell};
use checkpoint::contract::ModelContract;
use poem::{Dtype, Join, Platform, Request};
use poem_compiler::Budget;
use poem_ir::Trace;

/// A dense model whose package states q, k and v apart.
const ROW: &str = "qwen3(size=0p6b)-bf16-kv-bf16";
const CEILING: u32 = 256;
const PAGE: u32 = 16;

/// A load's scratch checkpoint, removed when it drops: at the load's end,
/// or as a panic anywhere past its creation unwinds.
struct Scratch(PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Where this process's scratch checkpoints lie: `pie-pack/<pid>` under the
/// temp dir. A process killed mid-load (a timeout, a signal) drops nothing,
/// so the first load sweeps every other process's directory whose process
/// is gone (and the flat `pie-pack-<tag>-<pid>` directories this test laid
/// before), each some GB.
fn scratch_root() -> &'static Path {
    static ROOT: std::sync::OnceLock<PathBuf> = std::sync::OnceLock::new();
    ROOT.get_or_init(|| {
        let temp = std::env::temp_dir();
        let parent = temp.join("pie-pack");
        let gone = |pid: &str| {
            pid.parse::<u32>().is_ok_and(|pid| {
                pid != std::process::id()
                    && Path::new("/proc").is_dir()
                    && !Path::new("/proc").join(pid.to_string()).exists()
            })
        };
        for entry in std::fs::read_dir(&parent).into_iter().flatten().flatten() {
            if gone(&entry.file_name().to_string_lossy()) {
                let _ = std::fs::remove_dir_all(entry.path());
            }
        }
        for entry in std::fs::read_dir(&temp).into_iter().flatten().flatten() {
            let name = entry.file_name().to_string_lossy().into_owned();
            if let Some(rest) = name.strip_prefix("pie-pack-")
                && rest.rsplit_once('-').is_some_and(|(_, pid)| gone(pid))
            {
                let _ = std::fs::remove_dir_all(entry.path());
            }
        }
        parent.join(std::process::id().to_string())
    })
}

/// A plane's bf16 values, by its name. A head's q and k norms scale by a
/// quarter: at one, Gemma 4's 256-wide heads under its unit softmax scale
/// score keys 16 apart, an argmax whose near ties a last-place rounding
/// flips: its joined trace answered 6 apart over a spread of 10 with its
/// qkv write fused and with it unfused.
///
/// Each value is the next step of one generator seeded by the name; a
/// chunk starts at its first value's step, jumped to, so the chunks fill
/// on every core the values one walk would.
fn values(name: &str, count: usize) -> Vec<u16> {
    let norm = crate::common::is_norm_plane(name);
    let scale = if crate::common::is_qk_norm_plane(name) {
        0.25
    } else {
        1.0
    };
    let seed = fnv(name);
    let mut plane = vec![0u16; count];
    in_parallel(&mut plane, 1, |at, chunk| {
        let (times, plus) = steps(at as u64);
        let mut seed = seed.wrapping_mul(times).wrapping_add(plus);
        for slot in chunk {
            seed = seed.wrapping_mul(STEP).wrapping_add(1);
            let unit = ((seed >> 33) as f32 / (1u64 << 31) as f32) - 0.5;
            let value = if norm {
                scale * (1.0 + 0.05 * unit)
            } else {
                0.08 * unit
            };
            *slot = (value.to_bits() >> 16) as u16;
        }
    });
    plane
}

/// The generator's multiplier: a step takes `seed` to `seed * STEP + 1`.
const STEP: u64 = 6_364_136_223_846_793_005;

/// `n` steps of the generator as one, `seed * times + plus`: the step's
/// powers by squaring, each composed in where `n` has its bit.
fn steps(mut n: u64) -> (u64, u64) {
    let (mut times, mut plus) = (1u64, 0u64);
    let (mut power, mut power_plus) = (STEP, 1u64);
    while n > 0 {
        if n & 1 == 1 {
            times = times.wrapping_mul(power);
            plus = plus.wrapping_mul(power).wrapping_add(power_plus);
        }
        power_plus = power_plus.wrapping_mul(power).wrapping_add(power_plus);
        power = power.wrapping_mul(power);
        n >>= 1;
    }
    (times, plus)
}

/// `fill` over `out` a chunk to each core, told where (in `unit`s of
/// `out`) its chunk starts: a plane is some GB, and a debug build walks
/// it a value at a time.
fn in_parallel<T: Send>(out: &mut [T], unit: usize, fill: impl Fn(usize, &mut [T]) + Sync) {
    let cores = std::thread::available_parallelism().map_or(1, |n| n.get());
    let per = (out.len() / unit).div_ceil(cores).max(1 << 16) * unit;
    let fill = &fill;
    std::thread::scope(|scope| {
        for (at, chunk) in out.chunks_mut(per).enumerate() {
            scope.spawn(move || fill(at * per / unit, chunk));
        }
    });
}

/// `plane`'s values laid as bytes, `W` to a value by `lay`.
fn laid<const W: usize>(plane: &[u16], lay: impl Fn(u16) -> [u8; W] + Sync) -> Vec<u8> {
    let mut bytes = vec![0u8; plane.len() * W];
    in_parallel(&mut bytes, W, |at, chunk| {
        for (value, out) in plane[at..].iter().zip(chunk.as_chunks_mut::<W>().0) {
            *out = lay(*value);
        }
    });
    bytes
}

/// `trace`'s planes, a joined one its legs' values (`joins`) one after the
/// other along the join's axis (a bank's experts each its legs' rows).
fn write_checkpoint(path: &Path, trace: &Trace, joins: &[Join], unjoined: &Trace) {
    let mut writer = ztensor::Writer::create(path).expect("the checkpoint opens");
    let mut planes: Vec<_> = trace.params.iter().collect();
    planes.sort_by(|a, b| a.name.cmp(&b.name));
    let shape = |t: &Trace, name: &str| -> Vec<u64> {
        t.params
            .iter()
            .find(|p| p.name == name)
            .expect("a leg's param")
            .shape
            .clone()
    };
    let count = |shape: &[u64]| shape.iter().product::<u64>() as usize;
    for param in planes {
        let plane: Vec<u16> = match joins.iter().find(|j| j.name == param.name) {
            Some(join) if join.axis == 0 => join
                .legs
                .iter()
                .map(|leg| values(leg, count(&shape(unjoined, leg))))
                .collect::<Vec<_>>()
                .concat(),
            Some(join) => {
                // A bank: expert by expert, each leg's rows of it.
                let legs: Vec<(Vec<u16>, usize)> = join
                    .legs
                    .iter()
                    .map(|leg| {
                        let s = shape(unjoined, leg);
                        (values(leg, count(&s)), count(&s) / s[0] as usize)
                    })
                    .collect();
                let mut bank = Vec::with_capacity(count(&param.shape));
                for e in 0..param.shape[0] as usize {
                    for (v, per) in &legs {
                        bank.extend_from_slice(&v[e * per..(e + 1) * per]);
                    }
                }
                bank
            }
            None => values(&param.name, count(&param.shape)),
        };
        let (leaf, bytes): (ztensor::Leaf, Vec<u8>) = match param.dtype {
            Dtype::Bf16 => (ztensor::Leaf::BF16, laid(&plane, u16::to_le_bytes)),
            Dtype::F32 => (
                ztensor::Leaf::F32,
                laid(&plane, |v| f32::from_bits(u32::from(v) << 16).to_le_bytes()),
            ),
            other => panic!(
                "`{}` is {other:?}, which this fixture does not write",
                param.name
            ),
        };
        writer
            .add(param.name.as_str(), param.shape.clone(), leaf, &bytes)
            .unwrap_or_else(|why| panic!("`{}`: {why}", param.name));
    }
    writer.finish().expect("the checkpoint closes");
}

fn load(
    trace: &Trace,
    joins: &[Join],
    unjoined: &Trace,
    tag: &str,
    overrides: Option<&str>,
) -> (Shell, Scratch) {
    let dir = scratch_root().join(tag);
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("the scratch directory");
    // Held from here, so a panic in the write or the load removes it too.
    let scratch = Scratch(dir.clone());
    let container = dir.join("model.zt");
    write_checkpoint(&container, trace, joins, unjoined);
    let source = ztensor::Source::open(&container).expect("the fixture opens");
    let contract: ModelContract =
        poem::import::own_contract(&source, &trace.params, 1, Platform::Cuda)
            .expect("a container of the plan's own planes is read by its own names");
    drop(source);
    let staged = Shell::stage(backend_cuda::Boot {
        trace: trace.clone(),
        contract: &contract,
        checkpoint: &container,
        budget: Budget::new(1, CEILING),
        patches: None,
        voxels: None,
        page_size: PAGE,
        context: CEILING,
        slots: 1,
        // The one sequence's tokens, whatever the model's state slots take
        // beside them (a hybrid's records outgrow a fixed pool's bytes).
        kv_budget: Some(backend_cuda::store::KvSize::Tokens(u64::from(CEILING))),
        allowance: engine::Allowance::WHOLE,
        context_declared: false,
        ordinal: 0,
        // Eager: what a joined weight answers is the question, not how a
        // body records it, and capturing every composition of eleven rows
        // twice was most of this test's time.
        knobs: backend_cuda::Knobs {
            pin: Some((backend_cuda::Graphs::Off, None)),
            chip: overrides.map(backend_cuda::chip::profile),
            ..backend_cuda::Knobs::default()
        },
        cache_dir: None,
        runahead: engine::runahead::Runahead::F1,
        residency: backend_cuda::experts::Plan::default(),
        world: backend_cuda::World::default(),
        expert: backend_cuda::World::default(),
        comm: core::ptr::null_mut(),
        steps: engine::StepRules::runtime(),
    })
    .expect("the model loads");
    (staged.finish().expect("the model arms"), scratch)
}

fn logits(
    trace: &Trace,
    joins: &[Join],
    unjoined: &Trace,
    tag: &str,
    overrides: Option<&str>,
    prompt: &[u32],
) -> Vec<f32> {
    let (mut shell, _dir) = load(trace, joins, unjoined, tag, overrides);
    shell.open(0).unwrap();
    let word = trace.facts.word(&Request::new(prompt.len() as u32, false));
    let mut out = shell
        .fire(&[Lane {
            slot: 0,
            word,
            tokens: prompt,
        }])
        .unwrap();
    out.remove(0)
}

/// Text rows of the packages the compiler joins products in: their legs
/// apart (the trace as the package records it) and joined (as it serves).
const ROWS: [&str; 11] = [
    ROW,
    "llama3(layers=4,size=70b)-bf16-kv-bf16",
    "glm4(experts=16,layers=4,size=v4p5_air)-bf16-kv-bf16",
    "gemma4(layers=6,size=e4b,vision=false)-bf16-kv-bf16",
    "hunyuan4(experts=16,layers=4,size=preview)-bf16-kv-bf16",
    "minimax_m3(experts=8,layers=6,size=m3)-bf16-kv-bf16",
    "nemotron_h(experts=16,layers=6,size=nano)-bf16-kv-bf16",
    "qwen3_moe(experts=16,layers=4,size=30b_a3b)-bf16-kv-bf16",
    "qwen35(size=d0p8b)-bf16-kv-bf16",
    "dots3_note(experts=16,layers=6)-bf16-kv-bf16",
    "inkling(experts=8,layers=7,size=small)-bf16-kv-bf16",
];

#[test]
fn a_joined_projection_answers_what_its_legs_answer() {
    if !crate::common::require_device() {
        return;
    }
    let failed: Vec<String> = ROWS
        .iter()
        .filter_map(|name| {
            std::panic::catch_unwind(|| check(name)).err().map(|why| {
                let why = why
                    .downcast_ref::<String>()
                    .cloned()
                    .or_else(|| why.downcast_ref::<&str>().map(|s| s.to_string()))
                    .unwrap_or_default();
                format!("{name}: {why}")
            })
        })
        .collect();
    assert!(failed.is_empty(), "{}", failed.join("\n"));
}

fn check(name: &str) {
    let row =
        poem_compiler::catalog::deployment(name).unwrap_or_else(|| panic!("`{name}` is listed"));
    let mut unjoined = row.recorded(Platform::Cuda).expect("the row traces");
    // A model leaving its cuts to the compiler states them once they are
    // inferred, as the lowering does before it joins.
    poem_compiler::shard::infer::resolve(&mut unjoined, row.deploy.tp);
    let joins = poem_compiler::pack::joins(&unjoined);
    if joins.is_empty() {
        eprintln!("{name}: the compiler joins nothing");
        return;
    }
    let joined = row.trace(Platform::Cuda);

    let vocab = row.model.vocab.max(1);
    let prompt: Vec<u32> = (0..41).map(|t| (t * 7 + 11) % vocab.min(4096)).collect();
    let tag = name.replace('.', "_");
    let apart = logits(
        &unjoined,
        &[],
        &unjoined,
        &format!("{tag}-apart"),
        None,
        &prompt,
    );
    let together = logits(
        &joined,
        &joins,
        &unjoined,
        &format!("{tag}-joined"),
        None,
        &prompt,
    );
    assert_eq!(apart.len(), together.len());
    let spread = apart.iter().copied().fold(f32::NEG_INFINITY, f32::max)
        - apart.iter().copied().fold(f32::INFINITY, f32::min);
    assert!(
        spread > 1e-3,
        "{name}: the logits are a rectangle nothing wrote"
    );
    let worst = widest(&apart, &together);
    eprintln!(
        "{name}: {} joins, worst gap {worst} over a spread of {spread}",
        joins.len()
    );
    let top = |l: &[f32]| {
        (0..l.len())
            .max_by(|&a, &b| l[a].total_cmp(&l[b]))
            .expect("a vocabulary")
    };
    // The joined model's top token is its legs', or one their logits hold
    // within twice the worst gap of it: both logits may move by that, so a
    // near tie that close either form may break.
    let (top_apart, top_joined) = (top(&apart), top(&together));
    let tie = apart[top_apart] - apart[top_joined];
    assert!(
        top_apart == top_joined || tie <= 2.0 * worst,
        "{name}: the joined model picks token {top_joined}, its legs token {top_apart} by {tie}"
    );
    // A routed row a last-bit difference may send to other experts than its
    // legs' (as the anchored regions' test lets a routed step through): past
    // the bound with the same token, with a note.
    if worst > 0.015 * spread && ROUTED.contains(&name) {
        eprintln!("note: {name}: past the bound, the same token: it routes apart");
        return;
    }
    if worst <= 0.015 * spread {
        return;
    }
    // Past the spread's share: the legs again, off the skinny skeleton, an
    // order change of the kind the join's width makes.
    let moved = widest(
        &apart,
        &logits(
            &unjoined,
            &[],
            &unjoined,
            &format!("{tag}-apart-off"),
            Some(SKINNY_OFF),
            &prompt,
        ),
    );
    eprintln!(
        "{name}: worst gap {worst} past {} of the spread; its legs off the skinny skeleton \
         {moved} apart",
        0.015 * spread
    );
    assert!(
        worst <= 2.0 * moved.min(0.015 * spread),
        "{name}: worst gap {worst} over a spread of {spread}, past 1.5% of it and past twice \
         the {moved} its legs move off the skinny skeleton, or past 3% of it"
    );
}

/// The legs' products off the skinny skeleton, past 16 rows each on
/// cuBLASLt's first algorithm for its shape: their sums in another order,
/// as a join's width changes them, with nothing joined.
const SKINNY_OFF: &str = "[kernel]\ngemm.skinny_rows = 0\n";

/// The widest gap between two logit rows.
fn widest(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max)
}

/// The rows that route their tokens to experts and whose step a last-bit
/// difference routes apart from its legs'.
const ROUTED: [&str; 2] = [
    "glm4(experts=16,layers=4,size=v4p5_air)-bf16-kv-bf16",
    "minimax_m3(experts=8,layers=6,size=m3)-bf16-kv-bf16",
];
