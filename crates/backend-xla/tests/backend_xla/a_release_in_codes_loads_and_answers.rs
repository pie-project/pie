//! A release stored in codes, its products told to round the activations they
//! multiply (block FP8, MXFP8, MXFP4 at a8), loads and answers. No product
//! here rounds activations: codes a kernel multiplies are multiplied by bf16
//! ones, and the rest land widened, which the load says with the memory that
//! takes. Every fire lowers over a dry device; where a PJRT plugin is named,
//! the coded release answers bit for bit as its values in bf16 do.

use std::path::{Path, PathBuf};

use backend_xla::{Boot, DeviceBoot, Shell, Xla};
use engine::Engine;
use engine::fire::{FrameSubmission, Lane, Readout, Step};
use engine::load::{Budgets, Checkpoint, LoadRequest, Residency};
use poem::star::{Program, Source};
use poem::{Dtype, Platform, Request};
use poem_compiler::catalog::Deployment;

use crate::coded::{HIDDEN, MODEL, VOCAB, write};
use crate::common_dit::contract_for;

/// A projection's format and the experts', each beside the precision its
/// release computes in.
type Case = ((Dtype, &'static str), (Dtype, &'static str));

const CASES: [Case; 6] = [
    ((Dtype::Mxfp4, "mxfp4a8"), (Dtype::Mxfp4, "mxfp4a8")),
    (
        (Dtype::E4m3tile128, "e4m3tile128a8"),
        (Dtype::E4m3tile128, "e4m3tile128a8"),
    ),
    ((Dtype::Fp8b128, "fp8b128a8"), (Dtype::Mxfp4, "mxfp4a8")),
    ((Dtype::Fp8b32, "fp8b32a8g32"), (Dtype::Mxfp4, "mxfp4a8g32")),
    ((Dtype::Mxfp8, "mxfp8a8g32"), (Dtype::Mxfp4, "mxfp4a8g32")),
    ((Dtype::Mxfp4, "mxfp4a8g32"), (Dtype::Mxfp8, "mxfp8a8g32")),
];

/// The formats a product here multiplies as they are stored.
fn kept(format: Dtype) -> bool {
    matches!(format, Dtype::Mxfp4 | Dtype::E4m3tile128)
}

struct Scratch(PathBuf);

impl Scratch {
    fn new(of: &str) -> Scratch {
        let dir = std::env::temp_dir().join(format!("pie-xla-{of}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("a scratch directory");
        Scratch(dir)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// The deployment of the artifact at `path`, its program called with `args`,
/// and what its load says it widened.
fn deployed(path: &Path, args: &[String]) -> (Deployment, Vec<String>) {
    let source = Source::files([("coded.poem", MODEL.to_string())]).expect("the file is held");
    let args = poem::Args::parse(args.iter().map(String::as_str)).expect("the arguments parse");
    let program = Program::open_with_args(&source, "coded.poem", &args)
        .unwrap_or_else(|why| panic!("{why:#}"));
    let src = ztensor::Source::open(path).expect("the artifact opens");
    let formats = checkpoint::file::formats::artifact_formats(&src).expect("its formats");
    let served = Deployment::of_canonical(
        program,
        "coded",
        &src,
        &formats,
        None,
        None,
        1,
        1,
        Platform::Xla,
        &[],
    )
    .unwrap_or_else(|why| panic!("deploying: {}", why.0));
    let said = served.widened(&src, &formats);
    (served, said)
}

fn told((up, bank): (&str, &str)) -> [String; 2] {
    [format!("dtype={up}"), format!("experts_dtype={bank}")]
}

#[test]
fn a_release_in_codes_lowers_in_every_fire() {
    let dir = Scratch::new("coded-dry");
    let mut wrong = Vec::new();
    for ((up, dtype), (bank, experts)) in CASES {
        let case = format!("{dtype} beside experts at {experts}");
        let path = dir.0.join(format!("{dtype}-{experts}.zt"));
        write(&path, &[("up", up, false), ("bank", bank, false)]);
        let (served, said) = deployed(&path, &told((dtype, experts)));
        let trace = served.trace(Platform::Xla);
        for (weight, format) in [("up", up), ("bank", bank)] {
            let param = trace.params.iter().find(|param| param.name == weight);
            let landed = param.expect("the weight lands").dtype;
            if (landed == Dtype::Bf16) == kept(format) {
                wrong.push(format!("{case}: `{weight}` lands as {landed:?}"));
            }
            // A widened weight's line names it and the memory it takes.
            let line = said.iter().any(|line| {
                line.contains("GiB more than stored") && line.ends_with(&format!(": {weight}"))
            });
            if line == kept(format) {
                wrong.push(format!("{case}: of `{weight}` the load says {said:?}"));
            }
        }
        let mut left_out = Vec::new();
        let _ = poem_exec::leaving_out(trace.clone(), |line| {
            left_out.push(line.to_string());
        });
        for format in [up, bank].into_iter().filter(|format| kept(*format)) {
            let held = format!("over {format:?} weights state").to_lowercase();
            if !left_out.iter().any(|line| line.contains(&held)) {
                wrong.push(format!("{case}: left out, {left_out:?}"));
            }
        }
        let contract = checkpoint::contract::ModelContract {
            alignment: 1,
            tensors: Vec::new(),
            groups: Vec::new(),
            factors: Default::default(),
        };
        let rules = engine::StepRules::runtime();
        let boot = Boot {
            trace,
            contract: &contract,
            checkpoint: Path::new("/dev/null"),
            budget: poem_compiler::Budget::new(2, 16),
            patches: None,
            page_size: 16,
            context: 64,
            slots: 2,
            kv_budget: None,
            allowance: engine::Allowance::WHOLE,
            device: &DeviceBoot::default(),
            steps: Some(&rules),
        };
        match Shell::load_dry(boot, None, false) {
            Ok(mut shell) => {
                if let Err(why) = shell.prewarm() {
                    wrong.push(format!("{case}: a fire of the ladder: {why}"));
                }
            }
            Err(why) => wrong.push(format!("{case}: loading: {why}")),
        }
    }
    assert!(wrong.is_empty(), "\n{}", wrong.join("\n"));
}

/// The logits of the artifact at `path`, a token a fire.
fn answered(path: &Path, args: &[String]) -> Vec<f32> {
    let (served, _) = deployed(path, args);
    let trace = served.trace(Platform::Xla);
    let src = ztensor::Source::open(path).expect("the artifact opens");
    let contract = served.contract(&src, Platform::Xla).expect("it is read");
    let mut engine = Xla::new(DeviceBoot::default(), contract_for);
    engine
        .load(LoadRequest {
            trace: trace.clone(),
            checkpoint: Checkpoint::Path(path.to_path_buf()),
            budgets: Budgets {
                max_lanes: 2,
                max_tokens: 16,
                buckets: vec![16],
                page_size: 16,
                max_context: 64,
                slots: 2,
                ..Budgets::default()
            },
            residency: Residency::default(),
            ordinal: 0,
            frames_in_flight: 1,
            steps: Default::default(),
            contract: Some(contract),
        })
        .unwrap_or_else(|why| panic!("loading: {why}"));
    let mut logits = Vec::new();
    for at in 0..12 {
        let step = Step {
            lanes: vec![Lane {
                slot: 0,
                word: trace.facts.word(&Request::new(1, false)),
                tokens: vec![(at * 11 + 3) % VOCAB as u32],
                readout: Readout::Rows(vec![0]),
                kv_less: true,
                ..Lane::default()
            }],
            attachments: Vec::new(),
            media: Vec::new(),
            voxels: Vec::new(),
            shape: None,
        };
        let mut ticket = (engine.submit(&FrameSubmission::of(engine::fire::TOP_RUNG, step)))
            .expect("the frame fires");
        (engine.settle_frame(&mut ticket)).expect("the frame settles");
        let row = &ticket.steps[0].readouts[0].values;
        assert_eq!(row.len() as u64, HIDDEN);
        assert!(row.iter().any(|v| *v != 0.0), "token {at} answers nothing");
        logits.extend_from_slice(row);
    }
    logits
}

#[test]
fn a_release_in_codes_answers_as_its_values_do() {
    if ["PIE_XLA_PLUGIN", "TPU_LIBRARY_PATH"].map(std::env::var_os) == [None, None] {
        eprintln!("not asked: no PJRT plugin named");
        return;
    }
    let _lock = backend_xla::bench::lock_device();
    let dir = Scratch::new("coded");
    let mut wrong = Vec::new();
    for ((up, dtype), (bank, experts)) in CASES {
        let [coded, plain] =
            ["coded", "plain"].map(|of| dir.0.join(format!("{dtype}-{experts}-{of}.zt")));
        write(&coded, &[("up", up, false), ("bank", bank, false)]);
        // Codes multiplied as they lie are weighed against the same codes,
        // told to round nothing: their products need not land as a dense one's.
        write(
            &plain,
            &[("up", up, !kept(up)), ("bank", bank, !kept(bank))],
        );
        if answered(&coded, &told((dtype, experts))) != answered(&plain, &[]) {
            wrong.push(format!("{dtype} beside experts at {experts}"));
        }
    }
    assert!(
        wrong.is_empty(),
        "answer other than their values: {wrong:?}"
    );
}
