//! A release stored in codes, its products told to quantize the activations
//! they multiply (DeepSeek-V4's block FP8, an MXFP8's, MXFP4 experts at a8),
//! loads and answers. No product here quantizes activations: a weight whose
//! codes a kernel multiplies by bf16 rows is multiplied so, and one whose codes
//! none does lands widened, which the load says. Each answers bit for bit as
//! the values its codes hold do in bf16.

use std::path::Path;

use engine::Engine;
use engine::fire::{FrameSubmission, Lane, Readout, Step};
use engine::load::{Budgets, Checkpoint, LoadRequest, Residency};
use poem::star::{Program, Source};
use poem::{Dtype, Request};
use poem_compiler::catalog::Deployment;

use super::outputs::contract_for;
use crate::backend;
use crate::coded::{HIDDEN, MODEL, VOCAB, write};

/// What the artifact at `path` answers, its program called with `args`: its
/// logits and what its load says it widened, else the step that refused it
/// and its words.
fn answered(path: &Path, args: &[String]) -> Result<(Vec<f32>, Vec<String>), String> {
    let source = Source::files([("coded.poem", MODEL.to_string())]).expect("the file is held");
    let args = poem::Args::parse(args.iter().map(String::as_str)).expect("the arguments parse");
    let program = Program::open_with_args(&source, "coded.poem", &args)
        .unwrap_or_else(|why| panic!("{why:#}"));
    let src = ztensor::Source::open(path).expect("the artifact opens");
    let formats = checkpoint::file::formats::artifact_formats(&src).expect("its formats");
    let platform = backend::PLATFORM;
    let served = Deployment::of_canonical(
        program,
        "coded",
        &src,
        &formats,
        None,
        None,
        1,
        1,
        platform,
        &[],
    )
    .map_err(|why| format!("deploying: {}", why.0))?;
    let trace = (served.try_trace(platform)).map_err(|why| format!("tracing: {}", why.0))?;
    let contract = (served.contract(&src, platform)).map_err(|why| format!("reading: {why}"))?;
    let mut engine = backend::Engine::new(
        crate::gpu::fires_stated(crate::gpu::device_boot()),
        contract_for,
    );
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
            residency: Residency {
                device: crate::gpu::share(),
                ..Residency::default()
            },
            ordinal: 0,
            frames_in_flight: 1,
            steps: Default::default(),
            contract: Some(contract),
        })
        .map_err(|why| format!("loading: {why}"))?;
    // A token a fire: a row answers alone as it does beside others.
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
            .map_err(|why| format!("serving: {why}"))?;
        (engine.settle_frame(&mut ticket)).map_err(|why| format!("serving: {why}"))?;
        let row = &ticket.steps[0].readouts[0].values;
        assert_eq!(row.len() as u64, HIDDEN);
        assert!(row.iter().any(|v| *v != 0.0), "token {at} answers nothing");
        logits.extend_from_slice(row);
    }
    Ok((logits, served.widened(&src, &formats)))
}

#[test]
fn a_release_told_to_quantize_its_activations_loads_and_answers() {
    if crate::gpu::bound(&crate::gpu::device_boot()).is_none() {
        eprintln!("not asked: no device");
        return;
    }
    let dir = std::env::temp_dir().join(format!(
        "pie-{}-coded-release-{}",
        backend::NAME,
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("a scratch directory");
    let mut wrong = Vec::new();
    // A projection's format and the experts', each at the precision its
    // release computes in.
    for ((up, dtype), (bank, experts)) in [
        ((Dtype::Fp8b128, "fp8b128a8"), (Dtype::Mxfp4, "mxfp4a8")),
        ((Dtype::Fp8b32, "fp8b32a8g32"), (Dtype::Mxfp4, "mxfp4a8g32")),
        ((Dtype::Mxfp8, "mxfp8a8g32"), (Dtype::Mxfp4, "mxfp4a8g32")),
        ((Dtype::Mxfp4, "mxfp4a8"), (Dtype::Mxfp4, "mxfp4a8")),
        ((Dtype::Nvfp4, "nvfp4a4"), (Dtype::Mxfp4, "mxfp4a8")),
    ] {
        let case = format!("{dtype} beside experts at {experts}");
        let [coded, plain] = ["coded", "plain"].map(|of| dir.join(format!("{dtype}-{of}.zt")));
        write(&coded, &[("up", up, false), ("bank", bank, false)]);
        // The routed product reads MXFP4 codes as they are.
        let kept = bank == Dtype::Mxfp4;
        write(&plain, &[("up", up, true), ("bank", bank, !kept)]);
        let told = [format!("dtype={dtype}"), format!("experts_dtype={experts}")];
        let got = answered(&coded, &told);
        let want = answered(&plain, &[]);
        match (got, want) {
            (Ok((got, said)), Ok((want, _))) => {
                if got != want {
                    wrong.push(format!("{case}: answers other than its values do"));
                }
                let said = said.join("\n");
                let names = |weight: &str| {
                    said.split([' ', ',', '\n'])
                        .any(|word| word.trim_end_matches('.') == weight)
                };
                if !names("up") || names("bank") == kept {
                    wrong.push(format!("{case}: the load says `{said}`"));
                }
            }
            (got, want) => {
                wrong.extend(got.err().map(|why| format!("{case}: {why}")));
                wrong.extend(want.err().map(|why| format!("{case}, untold: {why}")));
            }
        }
    }
    let _ = std::fs::remove_dir_all(&dir);
    assert!(wrong.is_empty(), "\n{}", wrong.join("\n"));
}
