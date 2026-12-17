//! DeepSeek-V4.1 replays a bounded window: its decoder layers attend over
//! each window above a replay floor, which only the fused pool attention
//! reads, and its engram's query and key norms read `[streams, hidden]`
//! gains, one row every row reads whole. The miniature loads under this
//! card's own profile (generated regions on, replay on) and fires every
//! prompt width, finite.

use std::path::{Path, PathBuf};

use crate::common::fnv;
use backend_cuda::Lane;
use checkpoint::contract::ModelContract;
use poem::star::{Program, Source};
use poem::{Dtype, Platform, Request};
use poem_compiler::Budget;
use poem_compiler::catalog::Deployment;
use poem_ir::{Attn, Linear, Operation, Trace};

/// The V4.1 miniature's program.
const ENTRY: &str = "deepseek4(size=v4p1_flash_mini).poem";
/// The file of its family, whose `SIZES` the test restates.
const FAMILY: &str = "deepseek4.poem";
/// The miniature, a size of the tests' own read after its family's.
const MINIATURE: &str = "../poem-compiler/tests/poem_compiler/sizes/deepseek4.poem";
/// What the test restates of the miniature: every expert narrowed so the
/// checkpoint stays small.
const RESTATED: [(&str, &str); 2] = [
    ("moe_inter = 2304,", "moe_inter = 256,"),
    ("shared_inter = 2304,", "shared_inter = 256,"),
];
const CEILING: u32 = 256;
const CONTEXT: u32 = 1024;
/// The prompt widths fired: a decode's one row, and prefills past a
/// drafted block.
const WIDTHS: [u32; 3] = [1, 7, 41];

struct Scratch(PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// The V4.1 miniature's program as [`RESTATED`] restates it: every other
/// statement as the miniature makes it.
fn program() -> Program {
    let models = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models");
    let read = |path: &Path| std::fs::read_to_string(path).expect("a model's file is read");
    let mut family = read(&models.join(FAMILY));
    family.push('\n');
    family.push_str(&read(
        &Path::new(env!("CARGO_MANIFEST_DIR")).join(MINIATURE),
    ));
    for (from, to) in RESTATED {
        assert!(family.contains(from), "{FAMILY} states `{from}`");
        family = family.replace(from, to);
    }
    let mut files: Vec<_> = poem::star::shared_files(&models)
        .expect("the shared files are read")
        .into_iter()
        .filter(|(name, _)| name != FAMILY)
        .collect();
    files.push((FAMILY.to_string(), family));
    let source = Source::files(files).expect("the files are held");
    // Held in memory, it is read by the family's importer in the checkout.
    poem_compiler::catalog::open_spelled_with(&source, ENTRY, &models.join("../importers"))
        .unwrap_or_else(|why| panic!("{why:#}"))
}

/// The routed expert counts `trace` selects over, each once.
fn counts(trace: &Trace) -> std::collections::BTreeSet<u32> {
    trace
        .nodes
        .iter()
        .filter_map(|node| match &node.op {
            Operation::Linear(Linear::MoeRoute { experts, .. }) => Some(*experts),
            _ => None,
        })
        .collect()
}

/// The trace's planes seeded by name: bf16 and f32 values, and a hashed
/// route's table naming experts each of the fewest any route picks over.
fn write_planes(path: &Path, trace: &Trace) {
    let fewest = u64::from(counts(trace).first().copied().unwrap_or(1));
    let mut planes: Vec<_> = trace.params.iter().collect();
    planes.sort_by(|a, b| a.name.cmp(&b.name));
    let mut writer = ztensor::Writer::create(path).expect("the checkpoint opens");
    for param in planes {
        let shape = param.shape.clone();
        let count = shape.iter().product::<u64>();
        let norm = crate::common::is_norm_plane(&param.name);
        let mut seed = fnv(&param.name);
        let mut unit = || {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            ((seed >> 33) as f32 / (1u64 << 31) as f32) - 0.5
        };
        let (leaf, bytes): (ztensor::Leaf, Vec<u8>) = match param.dtype {
            Dtype::I64 => {
                let picks = shape.last().copied().unwrap_or(1);
                (
                    ztensor::Leaf::I64,
                    (0..count)
                        .flat_map(|at| (((at / picks) * 3 + at % picks) % fewest).to_le_bytes())
                        .collect(),
                )
            }
            Dtype::F32 => (
                ztensor::Leaf::F32,
                (0..count)
                    .map(|_| {
                        if norm {
                            1.0 + 0.05 * unit()
                        } else {
                            0.08 * unit()
                        }
                    })
                    .flat_map(f32::to_le_bytes)
                    .collect(),
            ),
            Dtype::Bf16 => (
                ztensor::Leaf::BF16,
                (0..count)
                    .map(|_| {
                        if norm {
                            1.0 + 0.05 * unit()
                        } else {
                            0.08 * unit()
                        }
                    })
                    .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
                    .collect(),
            ),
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

/// Loads the artifact of `trace` with the residency plan its prospect
/// ranks, as a serve lays it, and fires every width of [`WIDTHS`].
fn serves(artifact: &Path, trace: &Trace) -> Result<(), String> {
    let contract = contract_of(artifact, trace);
    let target =
        checkpoint::plan::StorageTarget::for_backend(checkpoint::types::BackendKind::Cuda, 0, 1);
    let prospect = backend_cuda::weights::prospect(trace, &contract, artifact, target)
        .map_err(|why| why.to_string())?;
    let mut shell = backend_cuda::Shell::load(backend_cuda::Boot {
        voxels: None,
        patches: backend_cuda::tune::patches(trace, 1),
        trace: trace.clone(),
        contract: &contract,
        checkpoint: artifact,
        budget: Budget::new(1, CEILING),
        page_size: 16,
        context: CONTEXT,
        slots: 1,
        kv_budget: None,
        allowance: engine::Allowance::WHOLE,
        context_declared: false,
        ordinal: 0,
        // The card's own profile: its generated regions, and replay.
        knobs: backend_cuda::Knobs::default(),
        cache_dir: None,
        runahead: engine::runahead::Runahead::F1,
        residency: backend_cuda::experts::Plan::cut(&prospect.ranking),
        world: backend_cuda::World::default(),
        expert: backend_cuda::World::default(),
        comm: core::ptr::null_mut(),
        steps: engine::StepRules::runtime(),
    })
    .map_err(|why| why.to_string())?;
    for width in WIDTHS {
        shell.open(0).map_err(|why| why.to_string())?;
        let tokens: Vec<u32> = (0..width).map(|at| (at * 7 + 3) % 1000).collect();
        let lane = Lane {
            slot: 0,
            word: trace.facts.word(&Request::new(width, false)),
            tokens: &tokens,
        };
        let out = shell
            .fire(&[lane])
            .map_err(|why| format!("a prompt of {width}: {why}"))?;
        if !out.iter().flatten().all(|v| v.is_finite()) {
            return Err(format!("a prompt of {width}: a non-finite logit"));
        }
    }
    Ok(())
}

#[test]
fn a_bounded_replay_serves_under_generated_regions() {
    if !backend_cuda::device::present() {
        eprintln!("skipping: no CUDA device on this machine");
        return;
    }
    let deploy = poem_compiler::catalog::one_rank(Dtype::Bf16, Dtype::Bf16);
    let row = Deployment::of_target(program(), deploy).unwrap_or_else(|why| panic!("{}", why.0));
    let trace = row.trace(Platform::Cuda);
    assert!(
        trace.nodes.iter().any(|node| matches!(
            &node.op,
            Operation::Attn(Attn::Paged { floor: Some(_), .. })
        )),
        "the miniature's decoder layers replay"
    );
    let dir = std::env::temp_dir().join(format!("pie-bounded-replay-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("the scratch directory is made");
    let scratch = Scratch(dir);
    let floats = scratch.0.join("floats.zt");
    write_planes(&floats, &trace);
    let artifact = scratch.0.join("serving.zt");
    checkpoint::testkit::artifact::import(
        &floats,
        &contract_of(&floats, &trace),
        &checkpoint::layout::Records::canonical(),
        &artifact,
    )
    .unwrap_or_else(|why| panic!("{} imports: {why}", row.name));
    drop(std::fs::remove_file(&floats));
    if let Err(why) = serves(&artifact, &trace) {
        panic!("{}: {why}", row.name);
    }
}
