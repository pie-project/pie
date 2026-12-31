//! The fixtures of the expert-parallel group tests: the MoE micro, its
//! checkpoint (every expert; a rank's load keeps its own slots), prompts,
//! an engine's load and steps, and how close two ranks' logits are held to
//! one rank's.

use std::path::{Path, PathBuf};

use checkpoint::contract::ModelContract;
use engine::Engine;
use engine::load::{Budgets, Checkpoint, LoadRequest, Residency};
use poem::{Dtype, Platform};
use poem_compiler::testing;
use poem_ir::Trace;

use crate::drawn::{drawn, laid};

pub const MICRO: &str = "qwen35(experts=32,layers=4,size=a3b)";

/// The group's ranks: `PIE_EP_RANKS` (2, 4 or 8), two by default.
pub fn ranks() -> u32 {
    let ranks = std::env::var("PIE_EP_RANKS").map_or(2, |word| {
        word.parse()
            .unwrap_or_else(|_| panic!("PIE_EP_RANKS is a rank count, not `{word}`"))
    });
    assert!(
        matches!(ranks, 2 | 4 | 8),
        "an expert-parallel group is 2, 4 or 8 ranks, not {ranks}"
    );
    ranks
}

/// Each rank's device: rank `r` on device `r % count`, so two ranks run on
/// two peers and a larger group shares each device among its ranks.
pub fn ordinals(ranks: u32) -> Vec<i32> {
    let count = backend_cuda::device::ctx::count().max(1) as u32;
    (0..ranks).map(|rank| (rank % count) as i32).collect()
}

/// What one rank may take of its device past what this process's context
/// and modules charge it (`[engine.memory] budget_device`): small and
/// fixed, so the ranks sharing a device fit beside each other. The a3b's
/// untied embedding and head (248320 rows of 2048) are 1.9 GiB of it before
/// a layer, and a rank that runs out of it mid-fire leaves its peer spinning
/// in the collective until the device's barrier traps.
const ROOM: u64 = if cfg!(feature = "rocm") {
    6 << 30
} else {
    4 << 30
};

/// What a load may take of its device: [`ROOM`] for each rank the device
/// holds, past the charge the engine states for this process's context and
/// modules ([`charged`]), so the ranks get the same room on any card,
/// whatever its context takes. The ranks are this process's threads, and a
/// budget is measured against all this process holds on the device, the
/// other ranks' loads with it.
pub fn allowance() -> engine::Allowance {
    let count = backend_cuda::device::ctx::count().max(1) as u32;
    let sharing = u64::from(ranks().div_ceil(count));
    engine::Allowance {
        budget: Some(charged() + ROOM * sharing),
    }
}

/// The probe's budget in MiB: past a context's charge, short of the micro's
/// weights.
const PROBE: u64 = 1024;

/// What this process's context and modules charge a load's budget: the
/// budget less the room the engine states for the weights under it ("this
/// load has N MiB there"), read once, off a load of the micro on the first
/// rank's device under a budget its weights do not fit.
fn charged() -> u64 {
    static CHARGED: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *CHARGED.get_or_init(|| {
        let whole =
            poem_compiler::catalog::trace_of(MICRO, Dtype::Bf16, Dtype::Bf16, Platform::Cuda);
        let (_dir, path) = checkpoint(&whole, "charge");
        let mut probe =
            backend_cuda::open(boot(ordinals(1)[0]), contract_for).expect("the engine opens");
        let short = engine::Allowance {
            budget: Some(PROBE << 20),
        };
        let why = match probe.load(request_under(&whole, &path, short)) {
            Ok(_) => panic!("a {PROBE} MiB budget served the micro"),
            Err(why) => why.to_string(),
        };
        let room = why
            .split_once("this load has ")
            .and_then(|(_, tail)| tail.split_once(" MiB there"))
            .and_then(|(digits, _)| digits.parse::<u64>().ok())
            .filter(|&room| room > 0)
            .unwrap_or_else(|| panic!("the refusal states no room for the weights: {why}"));
        let mib = PROBE - room;
        println!("this process's context and modules: {mib} MiB of the budget");
        mib << 20
    })
}

/// Each load's kv.
pub const KV: u64 = 256 << 20;

pub struct Scratch(pub PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn fnv(name: &str) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for byte in name.as_bytes() {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

/// A plane's values, by its name: the same for one rank's whole bank and
/// a rank's slots cut from it. Drawn on every core ([`drawn`]): the micro's
/// planes are 1.56 G values, and an unoptimized walk of them on one thread
/// took two minutes a checkpoint.
pub fn values(name: &str, count: usize) -> Vec<u16> {
    let norm = crate::norm_plane::is_norm_plane(name);
    drawn(fnv(name), count, |seed| value(seed, norm))
}

/// The bf16 value a step's `seed` draws: near one for a norm's plane,
/// small otherwise.
fn value(seed: u64, norm: bool) -> u16 {
    let unit = ((seed >> 33) as f32 / (1u64 << 31) as f32) - 0.5;
    let value = if norm { 1.0 + 0.05 * unit } else { 0.08 * unit };
    (value.to_bits() >> 16) as u16
}

/// `whole`'s planes, every expert of every bank: what each rank of a group
/// reads its own slots from.
pub fn write_checkpoint(path: &Path, whole: &Trace) {
    let mut writer = ztensor::Writer::create(path).expect("the checkpoint opens");
    let mut planes: Vec<_> = whole.params.iter().collect();
    planes.sort_by(|a, b| a.name.cmp(&b.name));
    for param in planes {
        // A plane the program states at f32 (a gated delta's `a_log`) is
        // written so, its values the same bf16 ones widened.
        let wide = match param.dtype {
            Dtype::Bf16 => false,
            Dtype::F32 => true,
            other => panic!("`{}` is {other:?}, neither bf16 nor f32", param.name),
        };
        assert!(
            param.experts.is_none(),
            "`{}` is a rank's part of a bank",
            param.name
        );
        let count: usize = param.shape.iter().product::<u64>() as usize;
        let values = values(&param.name, count);
        let (leaf, bytes) = if wide {
            let bytes = laid(&values, |v| (u32::from(v) << 16).to_le_bytes());
            (ztensor::Leaf::F32, bytes)
        } else {
            (ztensor::Leaf::BF16, laid(&values, u16::to_le_bytes))
        };
        writer
            .add(param.name.as_str(), param.shape.clone(), leaf, &bytes)
            .unwrap_or_else(|why| panic!("`{}`: {why}", param.name));
    }
    writer.finish().expect("the checkpoint closes");
}

pub fn prompt(len: u32, seed: u32) -> Vec<u32> {
    (0..len).map(|t| (t * 7 + 11 + seed * 131) % 2048).collect()
}

pub fn close(got: &[f32], want: &[f32], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: the vocabularies differ");
    let spread = want.iter().copied().fold(f32::NEG_INFINITY, f32::max)
        - want.iter().copied().fold(f32::INFINITY, f32::min);
    let worst = testing::worst(got, want);
    assert!(
        spread > 1e-3,
        "{what}: the logits are a rectangle nothing wrote"
    );
    // The experts' products see other row counts on two ranks (every rank's
    // received rows, not one rank's own), so a kernel of another tiling
    // rounds the last bf16 place: 0.0625 of a spread of 8 is one ulp there.
    assert!(
        worst <= 0.015 * spread,
        "{what}: worst gap {worst} over a spread of {spread}"
    );
}

// An engine's load and steps, as a worker drives one.

pub fn contract_for(trace: &Trace, path: &Path) -> Result<ModelContract, String> {
    let source = ztensor::Source::open(path).map_err(|why| why.to_string())?;
    poem::import::own_contract(&source, &trace.params, 1, Platform::Cuda)
        .map_err(|why| why.to_string())
}

/// [`LoadRequest`] under `device`.
fn request_under(trace: &Trace, checkpoint: &Path, device: engine::Allowance) -> LoadRequest {
    LoadRequest {
        trace: trace.clone(),
        checkpoint: Checkpoint::Path(checkpoint.to_path_buf()),
        budgets: Budgets {
            max_lanes: 2,
            max_tokens: 256,
            buckets: vec![16, 64, 256],
            page_size: 16,
            max_context: 256,
            context_from: Default::default(),
            slots: 2,
            max_patches: None,
            max_images: None,
            max_voxels: None,
            max_clips: None,
        },
        // Ranks sharing a device: each a small budget of it, and a small kv.
        residency: Residency {
            device,
            device_kv_budget: Some(KV),
            host_kv_budget: Some(64 << 20),
            disk_kv_budget: Some(0),
            ..Residency::default()
        },
        ordinal: -1,
        frames_in_flight: 1,
        steps: Default::default(),
        contract: None,
    }
}

/// The diagnostics every boot of the process states, as a worker's boots
/// would: `PIE_EP_DIAG`'s words (the sync guard: `sync-guard`,
/// `sync-guard=panic`), none by default.
pub fn diagnostics() -> backend_cuda::Diagnostics {
    std::env::var("PIE_EP_DIAG").map_or_else(
        |_| backend_cuda::Diagnostics::default(),
        |words| {
            words
                .parse()
                .unwrap_or_else(|why| panic!("PIE_EP_DIAG: {why}"))
        },
    )
}

/// The registry's defaults under stated rates, so a load weighs its rungs
/// the same on any card, one without a profile too, and times nothing. The
/// answers are checked, not the speed: round figures of an L40S's order.
pub fn chip() -> profile::Profile {
    backend_cuda::chip::profile(
        "[rates]\n\
         launch_ns = 904\n\
         gemm_tflops_by_rows = [[1024, [[256, 50.0], [8192, 200.0]]], \
         [4096, [[256, 140.0], [8192, 200.0]]]]\n\
         attn_tflops_by_keys = [[512, 95.0], [8192, 360.0]]\n\
         hbm_gbps = 650.0\n\
         elementwise_gbps = 650.0\n\
         scan_gelems = 2700.0\n\
         few_row_tflops = 12.0\n\
         workgroups_per_core = 2.0\n",
    )
}

/// A rank's boot on `ordinal`, or a one-rank engine's.
pub fn boot(ordinal: i32) -> backend_cuda::DeviceBoot {
    let mut boot = backend_cuda::DeviceBoot {
        ordinal,
        ..backend_cuda::DeviceBoot::default()
    };
    boot.knobs.diagnostics = diagnostics();
    boot.knobs.work_queues = Some(work_queues());
    boot.knobs.chip = Some(chip());
    boot
}

/// The work queues this binary's constructor started CUDA with.
pub fn work_queues() -> u32 {
    let var = if cfg!(feature = "rocm") {
        "GPU_MAX_HW_QUEUES"
    } else {
        "CUDA_DEVICE_MAX_CONNECTIONS"
    };
    std::env::var(var)
        .ok()
        .and_then(|word| word.trim().parse().ok())
        .unwrap_or(backend_cuda::ep::DEFAULT_WORK_QUEUES)
}

/// `whole`'s checkpoint, every expert, in a directory of its own.
pub fn checkpoint(whole: &Trace, tag: &str) -> (Scratch, std::path::PathBuf) {
    let dir = std::env::temp_dir().join(format!("pie-ep-engine-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("the scratch directory");
    let path = dir.join("micro.zt");
    write_checkpoint(&path, whole);
    (Scratch(dir), path)
}

/// A plane drawn on every core holds what one walk of the generator from
/// its name's seed holds, value for value: the jump to each chunk's start
/// is the steps before it.
#[test]
fn a_plane_drawn_on_every_core_is_the_walk_of_one_thread() {
    let name = "layers.0.mlp.experts.gate_up";
    let count = 3 << 20;
    let mut seed = fnv(name);
    let walked: Vec<u16> = (0..count)
        .map(|_| {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            value(seed, crate::norm_plane::is_norm_plane(name))
        })
        .collect();
    assert!(
        values(name, count) == walked,
        "the drawn plane is the walk's"
    );
}
