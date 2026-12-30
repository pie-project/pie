//! A family's miniature served whole: its program as a test restates it,
//! its planes seeded by name as floats (a packed plane encoded by the
//! import), its load, and the drift between two answers of one row.

use std::path::{Path, PathBuf};

use backend_cuda::Shell;
#[cfg(feature = "cuda")]
use backend_cuda::{Lane, Seated};
#[cfg(feature = "cuda")]
use engine::fire::{FoldLen, Lineage, RsVerb};
#[cfg(feature = "cuda")]
use poem::Request;
use poem::star::{Deploy, Program, Source};
use poem::{Dtype, Platform};
use poem_compiler::Budget;
use poem_compiler::catalog::Deployment;
#[cfg(feature = "cuda")]
use poem_compiler::testing;
use poem_ir::Trace;

use super::{contract_of, fnv};

/// The tokens a fire of a lane reads as long a context as a test states.
pub const CONTEXT: u32 = 1024;
/// The tokens a kv page holds.
#[cfg(feature = "cuda")]
pub const PAGE: u32 = 16;

pub struct Scratch(PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// `entry`'s trace under `deploy`, the file `family` its program is stated in
/// (its family's, or one of `lib/`) restated as
/// `restated` says (each `from` it states once, read as `to`).
pub fn traced(family: &str, entry: &str, restated: &[(&str, &str)], deploy: Deploy) -> Trace {
    let models = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models");
    let mut files = poem::star::shared_files(&models).expect("the shared files are read");
    let (_, text) = files
        .iter_mut()
        .find(|(name, _)| name == family)
        .unwrap_or_else(|| panic!("the models state `{family}`"));
    for (from, to) in restated {
        assert!(text.contains(from), "{family} states `{from}`");
        *text = text.replace(from, to);
    }
    let source = Source::files(files).expect("the files are held");
    let program: Program =
        poem_compiler::catalog::open_spelled_with(&source, entry, &models.join("../importers"))
            .unwrap_or_else(|why| panic!("{why:#}"));
    let row = Deployment::of_target(program, deploy).unwrap_or_else(|why| panic!("{}", why.0));
    row.trace(Platform::Cuda)
}

/// The trace's planes seeded by name as floats: a packed plane as the bf16
/// it is encoded from (its scales made with it).
fn write_floats(path: &Path, trace: &Trace) {
    let made: std::collections::BTreeSet<String> = trace
        .params
        .iter()
        .filter(|param| !matches!(param.dtype, Dtype::Bf16 | Dtype::F32))
        .flat_map(|param| {
            [
                poem::scales_name(&param.name),
                poem::biases_name(&param.name),
                poem::global_scales_name(&param.name),
            ]
        })
        .collect();
    let mut planes: Vec<_> = trace
        .params
        .iter()
        .filter(|param| !made.contains(&param.name))
        .collect();
    planes.sort_by(|a, b| a.name.cmp(&b.name));
    let mut writer = ztensor::Writer::create(path).expect("the checkpoint opens");
    for param in planes {
        let shape = poem::Weight::of_plane(param).shape;
        let count = shape.iter().product::<u64>() as usize;
        let norm = super::is_norm_plane(&param.name);
        let mut seed = fnv(&param.name);
        let values = (0..count).map(|_| {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            let unit = ((seed >> 33) as f32 / (1u64 << 31) as f32) - 0.5;
            if norm { 1.0 + 0.05 * unit } else { 0.08 * unit }
        });
        let (leaf, bytes): (ztensor::Leaf, Vec<u8>) = if param.dtype == Dtype::F32 {
            (
                ztensor::Leaf::F32,
                values.flat_map(f32::to_le_bytes).collect(),
            )
        } else {
            (
                ztensor::Leaf::BF16,
                values
                    .flat_map(|v| super::bf16_bits(v).to_le_bytes())
                    .collect(),
            )
        };
        writer
            .add(param.name.as_str(), shape, leaf, &bytes)
            .unwrap_or_else(|why| panic!("`{}`: {why}", param.name));
    }
    writer.finish().expect("the checkpoint closes");
}

/// The miniature of `trace` imported and loaded for `slots` lanes of
/// [`CONTEXT`] tokens, its experts laid as a serve lays them.
pub fn load(trace: &Trace, tag: &str, slots: u32) -> (Shell, Scratch) {
    load_with(trace, tag, slots, backend_cuda::Knobs::default())
}

/// [`load`] under `knobs`.
pub fn load_with(
    trace: &Trace,
    tag: &str,
    slots: u32,
    knobs: backend_cuda::Knobs,
) -> (Shell, Scratch) {
    load_placed(trace, tag, slots, knobs, 0)
}

/// [`load_with`] with `off` hashed tables off the device, room or not.
pub fn load_placed(
    trace: &Trace,
    tag: &str,
    slots: u32,
    knobs: backend_cuda::Knobs,
    off: usize,
) -> (Shell, Scratch) {
    let dir = std::env::temp_dir().join(format!("pie-{tag}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("the scratch directory is made");
    let scratch = Scratch(dir);
    let floats = scratch.0.join("floats.zt");
    write_floats(&floats, trace);
    let artifact = scratch.0.join("serving.zt");
    checkpoint::testkit::artifact::import(
        &floats,
        &contract_of(&floats, trace),
        &checkpoint::layout::Records::canonical(),
        &artifact,
    )
    .unwrap_or_else(|why| panic!("{tag} imports: {why}"));
    drop(std::fs::remove_file(&floats));
    let contract = contract_of(&artifact, trace);
    let target =
        checkpoint::plan::StorageTarget::for_backend(checkpoint::types::BackendKind::Cuda, 0, 1);
    let prospect = backend_cuda::weights::prospect(trace, &contract, &artifact, target)
        .unwrap_or_else(|why| panic!("{why}"));
    let mut residency = backend_cuda::experts::Plan::cut(&prospect.ranking);
    residency.leave_tables(off);
    let shell = Shell::load(backend_cuda::Boot {
        patches: backend_cuda::tune::patches(trace, slots),
        residency,
        kv_budget: None,
        knobs,
        ..super::boot(
            trace.clone(),
            &contract,
            &artifact,
            Budget::new(slots, 256),
            CONTEXT,
            slots,
        )
    })
    .unwrap_or_else(|why| panic!("{tag} loads: {why}"));
    (shell, scratch)
}

/// One fire of `lanes` (a slot and its tokens each), each lane's last row
/// of logits, every one finite.
#[cfg(feature = "cuda")]
pub fn fire(shell: &mut Shell, trace: &Trace, lanes: &[(u32, &[u32])]) -> Vec<Vec<f32>> {
    let lanes: Vec<Lane<'_>> = lanes
        .iter()
        .map(|&(slot, tokens)| Lane {
            slot,
            word: trace.facts.word(&Request::new(tokens.len() as u32, false)),
            tokens,
        })
        .collect();
    let out = shell
        .fire(&lanes)
        .unwrap_or_else(|why| panic!("a fire of {} lanes: {why}", lanes.len()));
    finite(&out);
    out
}

pub fn finite(out: &[Vec<f32>]) {
    for (lane, row) in out.iter().enumerate() {
        assert!(!row.is_empty(), "lane {lane} answers no logits");
        assert!(
            row.iter().all(|v| v.is_finite()),
            "lane {lane} answers a non-finite logit"
        );
    }
}

/// How far `got` stands from `want`: the largest difference over the
/// largest logit `want` answers.
#[cfg(feature = "cuda")]
pub fn drift(got: &[f32], want: &[f32]) -> f32 {
    assert_eq!(got.len(), want.len(), "one row of logits each");
    let scale = want.iter().fold(1e-3f32, |m, v| m.max(v.abs()));
    testing::worst(got, want) / scale
}

/// The decoded tokens a lane steps through: none a prompt holds.
#[cfg(feature = "cuda")]
pub fn steps(lane: u32, count: u32) -> Vec<u32> {
    (0..count).map(|k| 2000 + lane * 97 + k * 31).collect()
}

/// Two lanes prefilled together and decoded `count` steps together; each
/// step's logits then answer what a fresh prefill of the same prefix
/// answers on `fresh`, within `tolerance`. Their worst drift.
#[cfg(feature = "cuda")]
pub fn decodes_as_it_prefills(
    shell: &mut Shell,
    trace: &Trace,
    prompts: [&[u32]; 2],
    count: u32,
    fresh: u32,
    tolerance: f32,
) -> f32 {
    for slot in [0, 1] {
        shell.open(slot).expect("the slot opens");
    }
    fire(shell, trace, &[(0, prompts[0]), (1, prompts[1])]);
    let mut decoded: [Vec<u32>; 2] = [Vec::new(), Vec::new()];
    let mut answers: Vec<[Vec<f32>; 2]> = Vec::new();
    for (a, b) in steps(0, count).into_iter().zip(steps(1, count)) {
        let out = fire(shell, trace, &[(0, &[a]), (1, &[b])]);
        decoded[0].push(a);
        decoded[1].push(b);
        answers.push([out[0].clone(), out[1].clone()]);
    }
    let mut worst = 0f32;
    for (k, answer) in answers.iter().enumerate() {
        for lane in 0..2 {
            let mut prefix = prompts[lane].to_vec();
            prefix.extend_from_slice(&decoded[lane][..=k]);
            shell.open(fresh).expect("the slot opens");
            let want = fire(shell, trace, &[(fresh, &prefix)]);
            let d = drift(&answer[lane], &want[0]);
            eprintln!("lane {lane} step {k}: drift {d}");
            worst = worst.max(d);
        }
    }
    assert!(
        worst <= tolerance,
        "a decode step answers {worst} away from a fresh prefill of its prefix (at most \
         {tolerance})"
    );
    worst
}

/// The rs pages slot `slot`'s buffer names: more than any of its rows
/// need, whatever rows a page holds.
#[cfg(feature = "cuda")]
fn rs_pages(slot: u32) -> Vec<u32> {
    (slot * 64..(slot + 1) * 64).collect()
}

/// `tokens` on `slot` over `pages`, `held` rows written before, buffering
/// them past its state (folded at `folded`, its buffer from `base`) and
/// folding `fold` rows from there.
#[cfg(feature = "cuda")]
fn buffered<'a>(
    trace: &Trace,
    slot: u32,
    pages: &'a [u32],
    (held, base, folded, fold): (u32, u32, u32, u32),
    tokens: &'a [u32],
) -> Seated<'a> {
    Seated {
        rs: RsVerb::Buffer {
            pages: rs_pages(slot),
            base,
            folded,
            fold: FoldLen::Host(fold),
            lineage: Lineage::Set,
        },
        ..seat(trace, slot, pages, held, tokens)
    }
}

/// A fresh prefill of `tokens` on `slot`: its last row's logits.
#[cfg(feature = "cuda")]
fn fresh(shell: &mut Shell, trace: &Trace, slot: u32, tokens: &[u32]) -> Vec<f32> {
    let per = CONTEXT / PAGE;
    let pages: Vec<u32> = (slot * per..(slot + 1) * per).collect();
    shell.open(slot).expect("the slot opens");
    let out = shell
        .fire_media(&[seat(trace, slot, &pages, 0, tokens)], &[], &[])
        .expect("the fresh prefill fires");
    finite(&out);
    out[0].clone()
}

#[cfg(feature = "cuda")]
fn joined(parts: &[&[u32]]) -> Vec<u32> {
    parts.iter().flat_map(|part| part.iter().copied()).collect()
}

/// A speculative lane on slot 0: drafts buffered, a prefix of them kept as
/// the lane goes on, each answer a fresh prefill's (on slot 3).
#[cfg(feature = "cuda")]
pub fn speculates(shell: &mut Shell, trace: &Trace, tolerance: f32) {
    let per = CONTEXT / PAGE;
    let pages: Vec<u32> = (0..per).collect();
    let prompt: Vec<u32> = (0..37).map(|t| (t * 23 + 9) % 1000).collect();
    let drafts: Vec<u32> = (0..4).map(|t| (t * 29 + 7) % 1000).collect();
    let next: Vec<u32> = vec![411, 523];
    let p = prompt.len() as u32;
    shell.open(0).expect("the slot opens");
    finite(
        &shell
            .fire_media(&[seat(trace, 0, &pages, 0, &prompt)], &[], &[])
            .expect("the prompt fires"),
    );
    let check = |shell: &mut Shell, what: &str, got: &[f32], kept: &[u32]| {
        let want = fresh(shell, trace, 3, kept);
        let d = drift(got, &want);
        eprintln!("speculation, {what}: drift {d}");
        assert!(
            d <= tolerance,
            "a speculative lane's {what} answers {d} away from a fresh prefill"
        );
    };
    // The drafts buffer whole: the state stays at the prompt.
    let out = shell
        .fire_media(
            &[buffered(trace, 0, &pages, (p, p, p, 0), &drafts)],
            &[],
            &[],
        )
        .expect("the drafts fire");
    check(shell, "drafts", &out[0], &joined(&[&prompt, &drafts]));
    // Two drafts kept: a row of its own reads them behind it, none folding.
    let out = shell
        .fire_media(
            &[buffered(trace, 0, &pages, (p + 2, p, p, 0), &next[..1])],
            &[],
            &[],
        )
        .expect("the held decode fires");
    check(
        shell,
        "decode behind held rows",
        &out[0],
        &joined(&[&prompt, &drafts[..2], &next[..1]]),
    );
    // That row taken back, the kept two replay ahead of two rows, and fold.
    let out = shell
        .fire_media(
            &[buffered(trace, 0, &pages, (p + 2, p, p, 2), &next)],
            &[],
            &[],
        )
        .expect("the verify fires");
    check(
        shell,
        "kept drafts and two rows",
        &out[0],
        &joined(&[&prompt, &drafts[..2], &next]),
    );
    // A decode step carrying those two rows folds them and itself.
    let out = shell
        .fire_media(
            &[buffered(trace, 0, &pages, (p + 4, p, p + 2, 3), &[617])],
            &[],
            &[],
        )
        .expect("the carried decode fires");
    check(
        shell,
        "carried decode",
        &out[0],
        &joined(&[&prompt, &drafts[..2], &next, &[617]]),
    );
    // And the lane goes on folding as it runs.
    let out = shell
        .fire_media(&[seat(trace, 0, &pages, p + 5, &[733])], &[], &[])
        .expect("the folding decode fires");
    check(
        shell,
        "folding decode",
        &out[0],
        &joined(&[&prompt, &drafts[..2], &next, &[617, 733]]),
    );
}

/// A lane on slot 0 whose rows stand unfolded in its buffer from a pass of
/// one of `readings`, then goes on in another: each answer a fresh
/// prefill's (on slot 3).
#[cfg(feature = "cuda")]
pub fn changes_reading(shell: &mut Shell, trace: &Trace, readings: [&str; 2], tolerance: f32) {
    let pages: Vec<u32> = (0..CONTEXT / PAGE).collect();
    for (n, [first, then]) in [[0, 0], [0, 1], [1, 0]].into_iter().enumerate() {
        // (rows of its own each time: what an earlier lane left in the pages
        // must not pass for them)
        let n = n as u32 * 101;
        let prompt: Vec<u32> = (0..37).map(|t| (t * 23 + 9 + n) % 1000).collect();
        let (held, next, last) = ([7 + n, 36 + n, 65 + n], [411 + n, 523 + n], [617 + n]);
        let p = prompt.len() as u32;
        let rows = joined(&[&prompt, &held, &next, &last]);
        let [first, then] = [first, then].map(|at: usize| readings[at]);
        shell.open(0).expect("the slot opens");
        // The prompt folds, three rows buffer, two replay them and fold
        // them, a decode folds the two and itself.
        for (reading, tokens, at) in [
            (first, &prompt[..], None),
            (first, &held[..], Some((p, p, p, 0))),
            (then, &next[..], Some((p + 3, p, p, 3))),
            (then, &last[..], Some((p + 5, p, p + 3, 3))),
        ] {
            let mut lane = match at {
                None => seat(trace, 0, &pages, 0, tokens),
                Some(at) => buffered(trace, 0, &pages, at, tokens),
            };
            let request = Request::new(tokens.len() as u32, false).switched("reading", reading);
            lane.lane.word = trace.facts.word(&request);
            let out = shell.fire_media(&[lane], &[], &[]).expect("a pass fires");
            finite(&out);
            let end = at.map_or(0, |(held, ..)| held as usize) + tokens.len();
            let d = drift(&out[0], &fresh(shell, trace, 3, &rows[..end]));
            eprintln!("{first} then {then}, {end} rows: drift {d}");
            assert!(
                d <= tolerance,
                "a lane that went from `{first}` to `{then}` answers {d} away from a fresh \
                 prefill of its {end} rows"
            );
        }
    }
}

/// A lane forked from slot 0's two-page prefix onto slot 1, each branch
/// buffering rows of its own and committing them at its own pace in one
/// fire; each answers a fresh prefill of its branch (on slots 2 and 3).
#[cfg(feature = "cuda")]
pub fn forks(shell: &mut Shell, trace: &Trace, tolerance: f32) {
    let per = CONTEXT / PAGE;
    let pages = |slot: u32| -> Vec<u32> { (slot * per..(slot + 1) * per).collect() };
    let prefix: Vec<u32> = (0..2 * PAGE).map(|t| (t * 31 + 5) % 1000).collect();
    let p = prefix.len() as u32;
    let own = [pages(0), pages(1)];
    for slot in 0..2 {
        shell.open(slot).expect("the slot opens");
    }
    shell
        .fire_media(&[seat(trace, 0, &own[0], 0, &prefix)], &[], &[])
        .expect("the prefix fires");
    shell.fork_state(0, 1).expect("the state forks");
    let shared: Vec<u32> = own[0][..2].iter().chain(&own[1][2..]).copied().collect();
    let tables = [own[0].clone(), shared];
    let branch: [Vec<u32>; 2] = [vec![101, 202, 303], vec![404, 505]];
    let mut kept: [Vec<u32>; 2] = [
        joined(&[&prefix, &branch[0]]),
        joined(&[&prefix, &branch[1]]),
    ];
    let compare = |shell: &mut Shell, step: &str, out: &[Vec<f32>], kept: &[Vec<u32>; 2]| {
        for lane in 0..2 {
            let want = fresh(shell, trace, 2 + lane as u32, &kept[lane]);
            let d = drift(&out[lane], &want);
            eprintln!("fork, {step}, branch {lane}: drift {d}");
            assert!(
                d <= tolerance,
                "a forked branch's {step} answers {d} away from a fresh prefill"
            );
        }
    };
    // Each branch buffers its rows, folding none.
    let out = shell
        .fire_media(
            &[
                buffered(trace, 0, &tables[0], (p, p, p, 0), &branch[0]),
                buffered(trace, 1, &tables[1], (p, p, p, 0), &branch[1]),
            ],
            &[],
            &[],
        )
        .expect("the branches buffer");
    compare(shell, "buffered rows", &out, &kept);
    // A decode step each: branch 0 folds two of its four rows, branch 1
    // all three.
    let steps = [[606u32], [707u32]];
    let out = shell
        .fire_media(
            &[
                buffered(trace, 0, &tables[0], (p + 3, p, p, 2), &steps[0]),
                buffered(trace, 1, &tables[1], (p + 2, p, p, 3), &steps[1]),
            ],
            &[],
            &[],
        )
        .expect("the branches step");
    kept[0].push(steps[0][0]);
    kept[1].push(steps[1][0]);
    compare(shell, "a carried decode", &out, &kept);
    // Branch 0 folds the rows it still carries with its next; branch 1
    // folds as it runs.
    let out = shell
        .fire_media(
            &[
                buffered(trace, 0, &tables[0], (p + 4, p, p + 2, 3), &[808]),
                seat(trace, 1, &tables[1], p + 3, &[909]),
            ],
            &[],
            &[],
        )
        .expect("the branches step again");
    kept[0].push(808);
    kept[1].push(909);
    compare(shell, "a second decode", &out, &kept);
}

/// `tokens` on `slot` over `pages`, `held` rows of them written before.
#[cfg(feature = "cuda")]
pub fn seat<'a>(
    trace: &Trace,
    slot: u32,
    pages: &'a [u32],
    held: u32,
    tokens: &'a [u32],
) -> Seated<'a> {
    Seated {
        pages,
        held: Some(held),
        ..Seated::of(Lane {
            slot,
            word: trace.facts.word(&Request::new(tokens.len() as u32, false)),
            tokens,
        })
    }
}
