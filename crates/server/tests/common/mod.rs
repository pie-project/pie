//! Shared helpers for `crates/worker/tests/*` integration gates.
#![allow(dead_code)]

#[cfg(any(feature = "cuda", feature = "rocm", feature = "vulkan"))]
use std::path::Path;

#[cfg(all(
    any(feature = "cuda", feature = "rocm", feature = "vulkan"),
    feature = "net"
))]
pub const CUDA_ZT: &str = "/tmp/pie-bench-home/artifacts/Qwen--Qwen3-0.6B/qwen--qwen3-0-6b.qwen3-0-6b-bf16-kv-bf16.cuda.zt";
#[cfg(all(
    any(feature = "cuda", feature = "rocm", feature = "vulkan"),
    feature = "net"
))]
pub const PAGE_SIZE: u32 = 16;
#[cfg(all(
    any(feature = "cuda", feature = "rocm", feature = "vulkan"),
    feature = "net"
))]
pub const DECODE_STEPS: usize = 32;
#[cfg(all(
    any(feature = "cuda", feature = "rocm", feature = "vulkan"),
    feature = "net"
))]
pub const PROMPT_TOKENS: [u32; 24] = [
    151644, 872, 198, 840, 20772, 1246, 264, 15971, 15897, 36000, 12951, 3941, 14635, 304, 2326,
    2805, 22994, 13, 151645, 198, 151644, 77091, 198, 32313,
];

pub fn rel_rmse(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len(), "logits vocab length mismatch");
    let (mut diff_sq, mut ref_sq) = (0.0f64, 0.0f64);
    for (&x, &y) in a.iter().zip(b.iter()) {
        let d = f64::from(x) - f64::from(y);
        diff_sq += d * d;
        ref_sq += f64::from(x) * f64::from(x);
    }
    if ref_sq == 0.0 {
        diff_sq.sqrt()
    } else {
        (diff_sq / ref_sq).sqrt()
    }
}

pub fn argmax(logits: &[f32]) -> u32 {
    logits
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .map_or(0, |(i, _)| i as u32)
}

#[cfg(all(
    any(feature = "cuda", feature = "rocm", feature = "vulkan"),
    feature = "net"
))]
pub fn gpu_load_req(
    deployment: &str,
    platform: poem_ir::Platform,
    ckpt: &Path,
    frames_in_flight: u8,
) -> engine::load::LoadRequest {
    let trace = poem_compiler::catalog::deployment(deployment)
        .unwrap_or_else(|| panic!("{deployment} deployment in catalog"))
        .trace(platform);
    engine::load::LoadRequest {
        trace,
        checkpoint: engine::load::Checkpoint::Path(ckpt.to_path_buf()),
        budgets: engine::load::Budgets {
            max_lanes: 64,
            max_tokens: 512,
            buckets: Vec::new(),
            max_adapters: 0,
            page_size: PAGE_SIZE,
            max_context: 1024,
            context_from: Default::default(),
            slots: 0,
            max_patches: None,
            max_images: None,
            max_voxels: None,
            max_clips: None,
        },
        residency: engine::load::Residency {
            device: engine::load::Allowance {
                budget: Some(10u64 << 30),
            },
            device_kv_budget: Some(512 << 20),
            disk_kv_budget: Some(0),
            ..Default::default()
        },
        ordinal: 0,
        frames_in_flight,
        steps: engine::StepRules::default(),
        contract: None,
    }
}

#[cfg(all(any(feature = "cuda", feature = "rocm"), feature = "net"))]
pub fn open_cuda(cache_dir: &Path) -> Box<dyn engine::driver::DeviceDriver> {
    let boot = backend_cuda::DeviceBoot {
        ordinal: 0,
        world: backend_cuda::World::default(),
        comm: None,
        knobs: backend_cuda::Knobs {
            measuring: engine::rates::Measuring::Skip,
            ..Default::default()
        },
        cache_dir: Some(cache_dir.to_path_buf()),
    };
    Box::new(
        backend_cuda::open(boot, runtime::engine::load::contract_for).expect("open backend_cuda"),
    )
}

#[cfg(all(feature = "vulkan", feature = "net"))]
pub fn open_vulkan(cache_dir: &Path) -> Box<dyn engine::driver::DeviceDriver> {
    let boot = format!(
        "[vulkan]\ndevice_index = 0\nvalidation = false\npipeline_cache = {}\nprofiles = {}\nmeasure = false\n",
        toml::Value::String(cache_dir.join("vk-pipelines.bin").display().to_string()),
        toml::Value::String(cache_dir.join("profiles").display().to_string()),
    );
    Box::new(
        backend_vulkan::open(boot.as_bytes(), runtime::engine::load::contract_for)
            .expect("open backend_vulkan"),
    )
}

#[cfg(all(
    any(feature = "cuda", feature = "rocm", feature = "vulkan"),
    feature = "net"
))]
pub trait TestRunner {
    fn alloc_kv(&mut self, pages: &[u32]);
    fn submit_step(&mut self, step: engine::fire::Step) -> Vec<f32>;
}

#[cfg(all(
    any(feature = "cuda", feature = "rocm", feature = "vulkan"),
    feature = "net"
))]
impl TestRunner for shard::Shard {
    fn alloc_kv(&mut self, pages: &[u32]) {
        self.alloc_pages(engine::wire::PageKind::Kv, pages)
            .expect("alloc kv pages");
    }
    fn submit_step(&mut self, step: engine::fire::Step) -> Vec<f32> {
        let mut ticket = self
            .submit(&engine::fire::FrameSubmission { steps: vec![step] })
            .expect("submit");
        self.settle_frame(&mut ticket).expect("settle");
        ticket.steps[0].readouts[0].values.clone()
    }
}

#[cfg(all(
    any(feature = "cuda", feature = "rocm", feature = "vulkan"),
    feature = "net"
))]
impl TestRunner for shard::group::ShardGroup {
    fn alloc_kv(&mut self, pages: &[u32]) {
        self.alloc_pages(engine::wire::PageKind::Kv, pages)
            .expect("alloc kv pages");
    }
    fn submit_step(&mut self, step: engine::fire::Step) -> Vec<f32> {
        let mut ticket = self
            .submit(&engine::fire::FrameSubmission { steps: vec![step] })
            .expect("submit");
        self.settle_frame(&mut ticket).expect("settle");
        ticket.steps[0].readouts[0].values.clone()
    }
}

#[cfg(all(
    any(feature = "cuda", feature = "rocm", feature = "vulkan"),
    feature = "net"
))]
pub fn run_teacher_forced<R: TestRunner + ?Sized>(
    eng: &mut R,
    loaded: &engine::load::Loaded,
    teacher_tokens: Option<&[u32]>,
) -> (Vec<u32>, Vec<Vec<f32>>) {
    use engine::chunk::SlotRole;
    use engine::fire::{KvDelta, Lane, Readout, Step};

    let stated = &loaded.caps.steps;
    // The stated set's digest: a load states it from profile, budget and
    // model alone, so runs of one gate print one digest.
    {
        let mut hash = 0xcbf2_9ce4_8422_2325u64;
        for shape in &stated.shapes.shapes {
            for b in shape.to_string().bytes() {
                hash = (hash ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
            }
        }
        eprintln!(
            "stated set: {} shapes, digest {hash:016x}",
            stated.shapes.shapes.len()
        );
    }
    let decode_word = loaded
        .caps
        .facts
        .table
        .iter()
        .position(|f| *f == poem_ir::Fact::Builtin(poem_ir::Builtin::SingleToken))
        .map_or(0, |bit| 1u64 << bit);
    let kv_shape = loaded
        .caps
        .chunks
        .shapes
        .iter()
        .find(|s| s.role == SlotRole::State)
        .expect("state shape")
        .id;
    let num_pages = ((PROMPT_TOKENS.len() + DECODE_STEPS) as u32).div_ceil(PAGE_SIZE);
    let pages: Vec<u32> = (0..num_pages).collect();
    eng.alloc_kv(&pages);

    let submit_step = |eng: &mut R, tokens: &[u32], pos: u32, p_len: usize, word: u64| {
        let n = tokens.len() as u32;
        let mut step = Step {
            lanes: vec![Lane {
                slot: 0,
                word,
                tokens: tokens.to_vec(),
                positions: (pos..pos + n).collect(),
                kv: KvDelta {
                    held: pos,
                    folded: pos,
                    write_end: pos + n,
                    readable: pos,
                    set: 0,
                },
                readout: Readout::Last,
                tables: vec![(kv_shape, pages[..p_len].to_vec())],
                ..Lane::default()
            }],
            ..Step::default()
        };
        let comp = engine::StepComposition::of(&step.lanes);
        let shape = stated.shapes.fire_shape(&comp).unwrap_or_else(|e| {
            // Every shape the load stated, to tell a missing class or rung
            // from a lattice that moved between runs.
            let all: Vec<String> = stated
                .shapes
                .shapes
                .iter()
                .enumerate()
                .map(|(i, s)| format!("  [{i}] {s}"))
                .collect();
            panic!(
                "no rung for {comp}: {e}\nthe load stated {} shapes:\n{}",
                all.len(),
                all.join("\n")
            )
        });
        assert!(
            !stated.eager.contains(&shape.id),
            "step {comp} matched eager rung {}",
            shape.id
        );
        step.shape = Some(shape);
        eng.submit_step(step)
    };

    let mut generated = Vec::with_capacity(DECODE_STEPS);
    let mut all_logits = Vec::with_capacity(DECODE_STEPS + 1);
    let prefill_pages = (PROMPT_TOKENS.len() as u32).div_ceil(PAGE_SIZE) as usize;
    let l0 = submit_step(eng, &PROMPT_TOKENS, 0, prefill_pages, 0);
    let mut next_tok = teacher_tokens.map_or_else(|| argmax(&l0), |t| t[0]);
    generated.push(next_tok);
    all_logits.push(l0);

    for step_idx in 0..DECODE_STEPS {
        let pos = (PROMPT_TOKENS.len() + step_idx) as u32;
        let used = (pos + 1).div_ceil(PAGE_SIZE) as usize;
        let l = submit_step(eng, &[next_tok], pos, used, decode_word);
        if step_idx + 1 < DECODE_STEPS {
            next_tok = teacher_tokens.map_or_else(|| argmax(&l), |t| t[step_idx + 1]);
            generated.push(next_tok);
        }
        all_logits.push(l);
    }
    (generated, all_logits)
}

#[cfg(all(
    any(feature = "cuda", feature = "rocm", feature = "vulkan"),
    feature = "net"
))]
pub fn assert_recorded_tallies(group: &shard::group::ShardGroup, label: &str, expected_fires: u64) {
    let per = group.per_shard_live().expect("per_shard_live");
    for (sid, (kind, tallies)) in &per {
        let get = |k: &str| tallies.iter().find(|(n, _)| n == k).map_or(0, |(_, v)| *v);
        eprintln!(
            "{label} shard={sid} ({kind}): unrecorded={} eager={} compiled={} built_in_fire={} fires_folds={}",
            get("unrecorded"),
            get("eager"),
            get("compiled"),
            get("built_in_fire"),
            get("fires_folds"),
        );
        assert_eq!(get("unrecorded"), 0);
        assert_eq!(get("eager"), 0);
        assert_eq!(get("compiled"), 0);
        assert_eq!(get("built_in_fire"), 0);
        assert_eq!(get("fires_folds"), expected_fires);
    }
}
