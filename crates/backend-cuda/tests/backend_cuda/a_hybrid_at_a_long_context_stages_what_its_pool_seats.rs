//! A hybrid's beam work names its sets' rs buffer pages, an rs page a
//! token's rows: bounded by lanes and contexts alone, a fire's staged
//! tables are every lane's context in pages, gigabytes a staging slot at
//! Qwen 3.5's 262144 tokens, a slot a fire in flight, each pinned and
//! faulted in at load (Qwen3.5-0.8B under a 16 GB budget grew the host
//! past 28 GB before it was ready). A fire names no more pages than the
//! pool seats: the Qwen 3.5 miniature loads at that context with its
//! staging and its slab a pool's pages, and serves.

use std::path::{Path, PathBuf};

use crate::common::fnv;
use backend_cuda::Lane;
use checkpoint::contract::ModelContract;
use poem::star::{Program, Source};
use poem::{Dtype, Platform, Request};
use poem_compiler::Budget;
use poem_compiler::catalog::Deployment;
use poem_ir::Trace;

const ENTRY: &str = "qwen35_tiny.poem";
/// Qwen 3.5's own context.
const CONTEXT: u32 = 262_144;
const LANES: u32 = 128;
const CEILING: u32 = 256;
/// What the load may take of the card, as a serve's budget states it.
const ALLOWANCE: u64 = 4 << 30;
/// The staging slots' pinned bytes the load may hold, every slot's: 230
/// MiB of them a pool's pages, 1090 MiB the lanes' contexts in rs pages.
const STAGING_MAX: u64 = 384 << 20;
/// The inputs' slab on the device: 121 MiB of it a pool's pages, 292 MiB
/// the lanes' contexts.
const SLAB_MAX: u64 = 192 << 20;

struct Scratch(PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn program() -> Program {
    let models = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models");
    let read = |path: &Path| std::fs::read_to_string(path).expect("a model's file is read");
    let mut files = vec![(ENTRY.to_string(), read(&models.join(ENTRY)))];
    for lib in std::fs::read_dir(models.join("lib")).expect("models/lib is read") {
        let path = lib.expect("a lib file").path();
        if path.is_file() {
            let name = path.file_name().expect("its name").to_string_lossy();
            files.push((format!("lib/{name}"), read(&path)));
        }
    }
    let source = Source::files(files).expect("the files are held");
    Program::open(&source, ENTRY).unwrap_or_else(|why| panic!("{why:#}"))
}

/// The trace's planes seeded by name, small around zero (a norm's around
/// one).
fn write_planes(path: &Path, trace: &Trace) {
    let mut planes: Vec<_> = trace.params.iter().collect();
    planes.sort_by(|a, b| a.name.cmp(&b.name));
    let mut writer = ztensor::Writer::create(path).expect("the checkpoint opens");
    for param in planes {
        let count = param.shape.iter().product::<u64>();
        let norm = crate::common::is_norm_plane(&param.name);
        let mut seed = fnv(&param.name);
        let mut value = || {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            let unit = ((seed >> 33) as f32 / (1u64 << 31) as f32) - 0.5;
            if norm { 1.0 + 0.05 * unit } else { 0.08 * unit }
        };
        let (leaf, bytes): (ztensor::Leaf, Vec<u8>) = match param.dtype {
            Dtype::F32 => (
                ztensor::Leaf::F32,
                (0..count).flat_map(|_| value().to_le_bytes()).collect(),
            ),
            Dtype::Bf16 => (
                ztensor::Leaf::BF16,
                (0..count)
                    .flat_map(|_| crate::common::bf16_bits(value()).to_le_bytes())
                    .collect(),
            ),
            other => panic!(
                "`{}` is stored {other:?}, which this test does not seed",
                param.name
            ),
        };
        writer
            .add(param.name.as_str(), param.shape.clone(), leaf, &bytes)
            .unwrap_or_else(|why| panic!("`{}`: {why}", param.name));
    }
    writer.finish().expect("the checkpoint closes");
}

fn contract_of(container: &Path, trace: &Trace) -> ModelContract {
    let source = ztensor::Source::open(container).expect("the container opens");
    poem::import::own_contract(&source, &trace.params, 1, Platform::Cuda)
        .expect("a container of the plan's own planes is read by its own names")
}

/// The miniature, imported, loaded at [`CONTEXT`] tokens for `lanes`
/// lanes and fires of `ceiling` rows; `None` with no CUDA device.
fn load(lanes: u32, ceiling: u32) -> Option<(backend_cuda::Shell, Trace, String, Scratch)> {
    if !backend_cuda::device::present() {
        eprintln!("skipping: no CUDA device on this machine");
        return None;
    }
    let deploy = poem_compiler::catalog::one_rank(Dtype::Bf16, Dtype::Bf16);
    let row = Deployment::of_target(program(), deploy).unwrap_or_else(|why| panic!("{}", why.0));
    let trace = row.trace(Platform::Cuda);
    let dir = std::env::temp_dir().join(format!(
        "pie-hybrid-staging-{}-{lanes}-{ceiling}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).expect("the scratch directory is made");
    let scratch = Scratch(dir);
    let floats = scratch.0.join("floats.zt");
    write_planes(&floats, &trace);
    let artifact = scratch.0.join("serving.zt");
    checkpoint::testkit::artifact::import(
        &floats,
        &contract_of(&floats, &trace),
        &checkpoint::serving::Stamp::of("cuda", &row.name),
        &[],
        &artifact,
    )
    .unwrap_or_else(|why| panic!("{} imports: {why}", row.name));
    drop(std::fs::remove_file(&floats));

    let contract = contract_of(&artifact, &trace);
    let target =
        checkpoint::plan::StorageTarget::for_backend(checkpoint::types::BackendKind::Cuda, 0, 1);
    let prospect = backend_cuda::weights::prospect(&trace, &contract, &artifact, target)
        .unwrap_or_else(|why| panic!("{why}"));
    let shell = backend_cuda::Shell::load(backend_cuda::Boot {
        voxels: None,
        patches: backend_cuda::tune::patches(&trace, 1),
        trace: trace.clone(),
        contract: &contract,
        checkpoint: &artifact,
        budget: Budget::new(lanes, ceiling),
        page_size: 16,
        context: CONTEXT,
        slots: lanes,
        kv_budget: None,
        allowance: engine::Allowance {
            budget: Some(ALLOWANCE),
        },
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
    .unwrap_or_else(|why| panic!("{} loads: {why}", row.name));
    Some((shell, trace, row.name.clone(), scratch))
}

#[test]
fn a_hybrid_at_a_long_context_stages_what_its_pool_seats() {
    let Some((mut shell, trace, name, _scratch)) = load(LANES, CEILING) else {
        return;
    };
    let staging = shell.staging_bytes();
    let (_, _, _, slab) = shell.footprint();
    eprintln!(
        "{} at {CONTEXT} tokens, {LANES} lanes: staging {} MiB pinned, slab {} MiB",
        name,
        staging >> 20,
        slab >> 20
    );
    assert!(
        staging <= STAGING_MAX,
        "the staging slots pin {staging} bytes at a {CONTEXT}-token context, more than \
         {STAGING_MAX}: a fire's tables are sized by its lanes' contexts, not its pool"
    );
    assert!(
        slab <= SLAB_MAX,
        "the inputs' slab is {slab} bytes at a {CONTEXT}-token context, more than {SLAB_MAX}"
    );

    // And it serves: a prompt, then a decode on the same lane.
    shell.open(0).unwrap_or_else(|why| panic!("{why}"));
    for (width, from) in [(7u32, 0u32), (1, 7)] {
        let tokens: Vec<u32> = (from..from + width).map(|at| (at * 7 + 3) % 1000).collect();
        let lane = Lane {
            slot: 0,
            word: trace.facts.word(&Request::new(width, false)),
            tokens: &tokens,
        };
        let out = shell
            .fire(&[lane])
            .unwrap_or_else(|why| panic!("a fire of {width}: {why}"));
        assert!(
            out.iter().flatten().all(|v| v.is_finite()),
            "a fire of {width}: a non-finite logit"
        );
    }
}

/// A fire of 8192 rows at 262144 tokens: a dense plane at every row by the
/// context is 256 MiB a staging slot. The masks its lanes state hold to the
/// allowance, 2048 rows at the context, which the load states; a mask the
/// device resolves takes a lane's row beside them.
#[test]
fn a_wide_fire_at_a_long_context_stages_its_masks_by_the_allowance() {
    const WIDE: u32 = 8192;
    const FEW: u32 = 8;
    let Some((shell, _trace, name, _scratch)) = load(FEW, WIDE) else {
        return;
    };
    let staging = shell.staging_bytes();
    let rows = shell.mask_bits() / u64::from(CONTEXT);
    eprintln!(
        "{name} at {CONTEXT} tokens, {WIDE} rows: staging {} MiB pinned, masks of {rows} rows",
        staging >> 20
    );
    assert!(
        staging <= WIDE_STAGING_MAX,
        "the staging slots pin {staging} bytes for {WIDE}-row fires at a {CONTEXT}-token \
         context, more than {WIDE_STAGING_MAX}: a fire's masks are laid at every row by the \
         context"
    );
    assert_eq!(
        shell.mask_bits(),
        (backend_cuda::inputs::MASK_ALLOWANCE * 8 / u64::from(CONTEXT)) * u64::from(CONTEXT),
        "the stated masks hold to the allowance's rows at the context"
    );
}

/// What [`a_wide_fire_at_a_long_context_stages_its_masks_by_the_allowance`]'s
/// load may pin: its masks a slot are 64 MiB and a lane's row each, where
/// every row by the context was 256 MiB, five slots of them.
const WIDE_STAGING_MAX: u64 = 512 << 20;
