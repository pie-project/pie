//! An attention residual over more closed blocks than generated regions
//! blend well runs on its one kernel (`fused.res_blend`, from
//! `compiler.res_blend_from` blocks up), a decode's row and a prefill's
//! alike, and answers what the host's arithmetic answers; below the
//! threshold no blend is planned onto it.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use backend_cuda::{Boot, Knobs, Lane, Shell};
use poem::star::{Program, Source};
use poem::{Dtype, Platform, Request};
use poem_compiler::Budget;
use poem_ir::Trace;

const VOCAB: usize = 64;
const HIDDEN: usize = 1024;
const PROMPT: [u32; 7] = [3, 41, 9, 27, 60, 14, 33];

struct Scratch(PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// `depth` blends in turn, each of `blocks` tables' rows and the blend
/// before it, its norm's gain held at `gain`.
fn trace(blocks: usize, depth: usize, gain: &str) -> Trace {
    let entry = format!(
        r#"
load("./lib/elemwise.poem", "res_blend")

def forward(s, inputs):
    t = inputs.tokens()
    blocks = [table(t) for table in s.blocks]
    y = s.prefix(t)
    for query in s.queries:
        y = res_blend(y, blocks, s.gain, 1e-5, query)
    output("logits", ops.linear.lm_head(ops.gather.rows(y, inputs.readout_rows()), s.head))

def model():
    return program(struct(
        blocks = [embed({VOCAB}, {HIDDEN}) for _ in range({blocks})],
        prefix = embed({VOCAB}, {HIDDEN}),
        queries = [weight([{HIDDEN}]) for _ in range({depth})],
        gain = weight([{HIDDEN}], dtype.{gain}),
        head = linear({HIDDEN}, {VOCAB}),
    ), forward)
"#
    );
    let models = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models");
    let mut files = poem::star::shared_files(&models).expect("the shared files are read");
    files.push(("blend.poem".into(), entry));
    Program::open(&Source::files(files).unwrap(), "blend.poem")
        .unwrap_or_else(|e| panic!("{e:#}"))
        .trace("blend", Platform::Cuda, &poem::star::Knobs::default())
        .unwrap_or_else(|e| panic!("{e:#}"))
}

/// `trace`'s planes, each within ±0.5 and held at bf16.
fn planes(trace: &Trace) -> BTreeMap<String, Vec<f32>> {
    (trace.params.iter())
        .map(|param| {
            assert_eq!(param.dtype, Dtype::Bf16, "{}", param.name);
            let count = param.shape.iter().product::<u64>() as usize;
            let bytes = crate::common::seeded_plane(&param.name, count, false, false);
            let plane = bytes
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&b| f32::from_bits(u32::from(u16::from_le_bytes(b)) << 16))
                .collect();
            (param.name.to_string(), plane)
        })
        .collect()
}

/// A load of `trace` under the default profile, and its checkpoint's
/// directory.
fn load(trace: &Trace, planes: &BTreeMap<String, Vec<f32>>) -> (Shell, Scratch) {
    let dir = std::env::temp_dir().join(format!("pie-blend-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("a scratch directory");
    let scratch = Scratch(dir.clone());
    let ckpt = dir.join("blend.zt");
    let mut writer = ztensor::Writer::create(&ckpt).expect("a checkpoint writer");
    for (name, plane) in planes {
        let param = (trace.params.iter())
            .find(|p| p.name.as_str() == name)
            .expect("a plane's param");
        let bytes: Vec<u8> = (plane.iter())
            .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
            .collect();
        writer
            .add(
                name.as_str(),
                param.shape.clone(),
                ztensor::Leaf::BF16,
                &bytes,
            )
            .expect("a plane is written");
    }
    writer.finish().expect("the checkpoint is written");
    let source = ztensor::Source::open(&ckpt).expect("the checkpoint opens");
    let contract = poem::import::own_contract(&source, &trace.params, 1, Platform::Cuda)
        .expect("its own contract");
    drop(source);
    let shell = Shell::load(Boot {
        knobs: Knobs {
            profiles: Some(dir),
            chip: Some(backend_cuda::chip::profile("")),
            // The prompt fires whole, whatever rows the estimate would pick.
            every_rung: Some(backend_cuda::EveryRung::To(128)),
            ..Knobs::default()
        },
        ..crate::common::boot(trace.clone(), &contract, &ckpt, Budget::new(1, 256), 512, 1)
    })
    .unwrap_or_else(|why| panic!("the blends load: {why}"));
    (shell, scratch)
}

/// The blends planned onto the one kernel under the default threshold.
fn blends(trace: &Trace) -> usize {
    let planned = poem_compiler::fuse::select::annotate_specs_where(
        trace.clone(),
        &backend_cuda::rules(&backend_cuda::chip::profile("")),
        |spec| spec.stage == poem_ir::KernelStage::Pre,
        &BTreeMap::new(),
    );
    (planned.covers.iter())
        .flat_map(|cover| &cover.candidates)
        .filter(|cand| (cand.call.as_ref()).is_some_and(|call| call.symbol == "fused.res_blend"))
        .count()
}

#[test]
fn a_wide_residual_blend_runs_on_one_kernel() {
    const DEPTH: usize = 2;
    for (blocks, gain, planned) in [
        (2, "bf16", 0),
        (3, "bf16", DEPTH),
        (32, "bf16", DEPTH),
        // The kernel reads one element type.
        (3, "f32", 0),
    ] {
        assert_eq!(
            blends(&trace(blocks, DEPTH, gain)),
            planned,
            "{blocks} blocks under an {gain} gain"
        );
    }
    if !crate::common::require_device() {
        return;
    }
    let _alone = crate::common::card_alone();
    for blocks in [3, 32] {
        let trace = trace(blocks, DEPTH, "bf16");
        let planes = planes(&trace);
        let (mut shell, _scratch) = load(&trace, &planes);
        shell.open(0).expect("slot 0 opens");
        let mut host =
            backend_cpu::Forward::new(trace.clone(), None, &|name, _| planes[name].clone())
                .expect("the host forward builds")
                .at_context(128, 16);
        let mut at = 0;
        // A prefill's rows, then a decode's one.
        for tokens in [&PROMPT[..], &[21]] {
            let word = (trace.facts).word(&Request::new(tokens.len() as u32, false));
            let device = shell
                .fire(&[Lane {
                    slot: 0,
                    word,
                    tokens,
                }])
                .expect("the step fires")
                .remove(0);
            let outs = host.step(tokens, at, word).expect("the host steps");
            at += tokens.len() as u32;
            let logits = outs.into_iter().find(|o| o.name == "logits");
            let backend_cpu::forward::Values::F32(v) = logits.expect("logits").values else {
                panic!("float logits")
            };
            let host = &v[v.len() - VOCAB..];
            let spread = host.iter().fold(0.0f32, |m, v| m.max(v.abs()));
            // Each blend and the head round once to bf16 on either side.
            for (i, (d, h)) in device.iter().zip(host).enumerate() {
                assert!(
                    (d - h).abs() <= 0.016 * spread,
                    "{blocks} blocks, {} rows, logit {i}: {d} vs {h}",
                    tokens.len()
                );
            }
        }
    }
}
