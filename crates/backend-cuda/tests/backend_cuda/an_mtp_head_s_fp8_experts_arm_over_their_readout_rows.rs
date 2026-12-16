//! Qwen 4's MTP head routes its drafted rows through block-FP8 experts over
//! e4m3 activations, as its FP8 release states: a select whose quantized
//! activations no fused GLU takes, then the GLU on its own over the head's
//! readout rows. Those rows are the fire's readouts, not its token window,
//! so the GLU's fan is the eight picks its plane states, not its rows over
//! the window's: armed at any ceiling, the load sizes and fires every
//! prompt width.

use std::path::{Path, PathBuf};

use crate::common::fnv;
use backend_cuda::Lane;
use checkpoint::contract::ModelContract;
use poem::{Dtype, Platform, Precision, Request};
use poem_compiler::Budget;
use poem_ir::{ActQuant, Trace};

/// Qwen 4's miniature with its MTP head, served bf16 but for its routed
/// experts, held as its FP8 release stores them and computed over as it
/// states: block FP8, eight picks a token, e4m3 activations a 1x128 block.
const ENTRY: &str = "qwen4_35b_a3b_mini";
const ROW: &str = "qwen4_35b_a3b_mini-mtp-bf16-e4m3tile128a8-kv-bf16";
/// Lanes and tokens a fire, each a load: their windows' rows divide no
/// readout plane's.
const SHAPES: [(u32, u32); 2] = [(4, 4096), (16, 2048)];
const CONTEXT: u32 = 4096;
/// The widest prompt fired.
const WIDEST: u32 = 40;

struct Scratch(PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// The trace's planes seeded by name, each stored as the plane it is: bf16
/// and f32 values, block-FP8 codes as small e4m3 bytes beside small f32
/// block factors.
fn write_planes(path: &Path, trace: &Trace) {
    let mut planes: Vec<_> = trace.params.iter().collect();
    planes.sort_by(|a, b| a.name.cmp(&b.name));
    let mut writer = ztensor::Writer::create(path).expect("the checkpoint opens");
    for param in planes {
        let shape = param.shape.clone();
        let count = shape.iter().product::<u64>() as usize;
        let norm = crate::common::is_norm_plane(&param.name);
        let mut seed = fnv(&param.name);
        let mut next = || {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            seed >> 33
        };
        let (leaf, bytes): (ztensor::Leaf, Vec<u8>) = match param.dtype {
            Dtype::E4m3 => (
                ztensor::Leaf::E4M3,
                // Below 1 in magnitude, either sign.
                (0..count)
                    .map(|_| ((next() % 0x38) as u8) | (((next() & 1) as u8) << 7))
                    .collect(),
            ),
            Dtype::F32 => {
                let factor = param.name.ends_with("scales");
                let values = (0..count).map(|_| {
                    let unit = (next() as f32 / (1u64 << 31) as f32) - 0.5;
                    if factor {
                        0.01
                    } else if norm {
                        1.0 + 0.05 * unit
                    } else {
                        0.08 * unit
                    }
                });
                (
                    ztensor::Leaf::F32,
                    values.flat_map(f32::to_le_bytes).collect(),
                )
            }
            Dtype::Bf16 => {
                let values = (0..count).map(|_| {
                    let unit = (next() as f32 / (1u64 << 31) as f32) - 0.5;
                    if norm { 1.0 + 0.05 * unit } else { 0.08 * unit }
                });
                (
                    ztensor::Leaf::BF16,
                    values
                        .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
                        .collect(),
                )
            }
            other => panic!(
                "`{}` is stored {other:?}, which this miniature does not seed",
                param.name
            ),
        };
        writer
            .add(param.name.as_str(), shape, leaf, &bytes)
            .unwrap_or_else(|why| panic!("`{}`: {why}", param.name));
    }
    writer.finish().expect("the checkpoint closes");
}

/// The contract a container of the trace's own planes is read by.
fn contract_of(container: &Path, trace: &Trace) -> ModelContract {
    let source = ztensor::Source::open(container).expect("the container opens");
    poem::import::own_contract(&source, &trace.params, 1, Platform::Cuda)
        .expect("a container of the plan's own planes is read by its own names")
}

/// Loads the artifact of `trace` at `ceiling` tokens a fire, as a tuning
/// load lays it (`backend_cuda::tune::load`): `Err` with the panic's text
/// where arming panics.
fn loads(artifact: &Path, trace: &Trace, lanes: u32, ceiling: u32) -> Result<(), String> {
    let (artifact, trace) = (artifact.to_path_buf(), trace.clone());
    let words = trace.facts.clone();
    std::panic::catch_unwind(move || {
        let contract = contract_of(&artifact, &trace);
        let target = checkpoint::plan::StorageTarget::for_backend(
            checkpoint::types::BackendKind::Cuda,
            0,
            1,
        );
        let prospect = backend_cuda::weights::prospect(&trace, &contract, &artifact, target)
            .map_err(|why| why.to_string())?;
        backend_cuda::Shell::load(backend_cuda::Boot {
            voxels: None,
            patches: backend_cuda::tune::patches(&trace, lanes),
            trace,
            contract: &contract,
            checkpoint: &artifact,
            budget: Budget::new(lanes, ceiling),
            page_size: 16,
            context: CONTEXT,
            slots: lanes,
            kv_budget: None,
            allowance: engine::Allowance::WHOLE,
            context_declared: false,
            ordinal: 0,
            knobs: backend_cuda::Knobs::default(),
            cache_dir: None,
            runahead: engine::runahead::Runahead::F1,
            residency: backend_cuda::experts::Plan::cut(&prospect.ranking),
            world: backend_cuda::World::default(),
            expert: backend_cuda::World::default(),
            comm: core::ptr::null_mut(),
            steps: engine::StepRules::runtime(),
        })
        .map_err(|why| why.to_string())
        .and_then(|mut shell| {
            // Prompts of every width to a little past the readout rows a
            // lane drafts, each a fire the MTP head reads out of.
            for width in 1..=WIDEST {
                shell.open(0).map_err(|why| why.to_string())?;
                let tokens: Vec<u32> = (0..width).map(|at| (at * 7 + 3) % 1000).collect();
                let lane = Lane {
                    slot: 0,
                    word: words.word(&Request::new(width, false)),
                    tokens: &tokens,
                };
                shell
                    .fire(&[lane])
                    .map_err(|why| format!("a prompt of {width}: {why}"))?;
            }
            Ok(())
        })
    })
    .unwrap_or_else(|panic| {
        Err(panic
            .downcast_ref::<String>()
            .cloned()
            .or_else(|| panic.downcast_ref::<&str>().map(|s| (*s).to_string()))
            .unwrap_or_default())
    })
}

/// [`ROW`]'s trace, lowered: the program's bf16 target with its MTP head,
/// its `experts` group held at block FP8 over e4m3 activations, which no one
/// target spells.
fn traced() -> Trace {
    let deploy = poem_compiler::catalog::spelled_deploy(ENTRY, "mtp-bf16-kv-bf16")
        .unwrap_or_else(|| panic!("`{ENTRY}` spells its MTP head at bf16"));
    let target = poem_compiler::catalog::target(ENTRY, deploy.clone())
        .unwrap_or_else(|why| panic!("{ENTRY}: {}", why.0));
    let served = target.program().expect("a target is its program's");
    let mut knobs = served.knobs.clone();
    let mut held = 0;
    for (name, group) in served.program.groups() {
        if group == "experts" {
            knobs
                .precisions
                .insert(name.clone(), Precision::of(Dtype::E4m3tile128));
            held += 1;
        }
    }
    assert!(held > 0, "`{ENTRY}` has routed experts");
    knobs.act = Some(
        [("experts".to_string(), ActQuant::E4m3 { gran: 128 })]
            .into_iter()
            .collect(),
    );
    let trace = served
        .program
        .trace(ROW, Platform::Cuda, &knobs)
        .unwrap_or_else(|why| panic!("{ROW}: {why:#}"));
    poem_compiler::catalog::lowered(trace, &deploy).unwrap_or_else(|why| panic!("{ROW}: {why}"))
}

#[test]
fn an_mtp_head_s_fp8_experts_arm_over_their_readout_rows() {
    if !backend_cuda::device::present() {
        eprintln!("skipping: no CUDA device on this machine");
        return;
    }
    let trace = traced();
    assert!(
        trace.params.iter().any(|param| param.dtype == Dtype::E4m3),
        "{ROW} holds block-FP8 experts"
    );
    let dir = std::env::temp_dir().join(format!("pie-mtp-fp8-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("the scratch directory is made");
    let scratch = Scratch(dir);
    let floats = scratch.0.join("floats.zt");
    write_planes(&floats, &trace);
    let artifact = scratch.0.join("serving.zt");
    checkpoint::testkit::artifact::import(
        &floats,
        &contract_of(&floats, &trace),
        &checkpoint::serving::Stamp::of("cuda", ROW),
        &[],
        &artifact,
    )
    .unwrap_or_else(|why| panic!("{ROW} imports: {why}"));
    let refused: Vec<(u32, u32, String)> = SHAPES
        .iter()
        .filter_map(|&(lanes, ceiling)| {
            loads(&artifact, &trace, lanes, ceiling)
                .err()
                .map(|why| (lanes, ceiling, why))
        })
        .collect();
    assert!(refused.is_empty(), "refused: {refused:#?}");
}
