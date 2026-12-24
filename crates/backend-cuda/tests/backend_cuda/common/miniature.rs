//! A family's miniature served whole: its program as a test restates it,
//! its planes seeded by name as floats (a packed plane encoded by the
//! import), its load, and the drift between two answers of one row.

use std::path::{Path, PathBuf};

#[cfg(feature = "cuda")]
use backend_cuda::Lane;
use backend_cuda::Shell;
#[cfg(feature = "cuda")]
use poem::Request;
use poem::star::{Deploy, Program, Source};
use poem::{Dtype, Platform};
use poem_compiler::Budget;
use poem_compiler::catalog::Deployment;
use poem_ir::Trace;

use super::{contract_of, fnv};

/// The tokens a fire of a lane reads as long a context as a test states.
pub const CONTEXT: u32 = 1024;

pub struct Scratch(PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// `entry`'s trace under `deploy`, its family's file `family` restated as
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
    let shell = Shell::load(backend_cuda::Boot {
        patches: backend_cuda::tune::patches(trace, slots),
        residency: backend_cuda::experts::Plan::cut(&prospect.ranking),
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
    got.iter()
        .zip(want)
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, f32::max)
        / scale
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
