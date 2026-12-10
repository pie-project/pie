#![cfg(feature = "device")]

use std::path::{Path, PathBuf};

use crate::common::bf16_bits;
use backend_cuda::{Boot, Diagnostics, Graphs, Knobs, Lane, Shell};
use checkpoint::contract::ModelContract;
use poem::{Dtype, ForwardHybrid, Input, Platform, StateRows, Weight, ops, trace_hybrid};
use poem_compiler::Budget;
use poem_ir::GluAct;
use poem_ir::{Binding, Trace};

const VOCAB: u32 = 1000;
// The packed gate-up plane decodes to 16 MiB of bf16 and the down plane to
// 8 MiB, one tile grain apart; the bf16 head decodes nothing.
const HIDDEN: u64 = 1024;
const INTER: u32 = 4096;
const GROUP: usize = 64;
const PAGE: u32 = 16;
const TOKENS: u32 = 32;

struct Micro {
    embed: Weight,
    gate_up: Weight,
    down: Weight,
    head: Weight,
}

impl Micro {
    fn new() -> Micro {
        Micro {
            embed: Weight::sym("embed", [u64::from(VOCAB), HIDDEN], Dtype::Bf16),
            gate_up: Weight::sym("gate_up", [2 * u64::from(INTER), HIDDEN], Dtype::U4g64),
            down: Weight::sym("down", [HIDDEN, u64::from(INTER)], Dtype::U4g64),
            head: Weight::sym("lm_head", [u64::from(VOCAB), HIDDEN], Dtype::Bf16),
        }
    }
}

impl ForwardHybrid for Micro {
    fn states(&self) -> StateRows {
        StateRows::new()
    }

    fn forward(&self, inputs: Input) {
        let x = ops::gather::embed(&inputs.tokens(), &self.embed, VOCAB);
        let act = ops::linear::glu(
            &ops::linear::matmul(&x, &self.gate_up),
            GluAct::Swiglu,
            Some(INTER),
            None,
            None,
            None,
        );
        let h = ops::linear::matmul(&act, &self.down);
        let logits = ops::linear::lm_head(&h, &self.head);
        poem::output("logits", &logits, None);
    }
}

struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        self.0
    }

    fn code(&mut self) -> u8 {
        ((self.next() >> 33) & 0xF) as u8
    }

    fn unit(&mut self) -> f32 {
        ((self.next() >> 33) as f32 / (1u64 << 31) as f32) - 0.5
    }
}

fn affine_tensor(writer: &mut ztensor::Writer, name: &str, rows: usize, k: usize, seed: u64) {
    let mut rng = Lcg(seed);
    let mut codes = vec![0u8; rows * k / 2];
    for at in 0..(rows * k) {
        codes[at / 2] |= rng.code() << (4 * (at % 2));
    }
    let groups = k / GROUP;
    let mut scales = Vec::with_capacity(rows * groups * 2);
    let mut biases = Vec::with_capacity(rows * groups * 2);
    for _ in 0..(rows * groups) {
        scales.extend_from_slice(&bf16_bits(0.06 * (rng.unit() + 0.6)).to_le_bytes());
        biases.extend_from_slice(&bf16_bits(0.2 * rng.unit()).to_le_bytes());
    }
    let term =
        ztensor::Term::parse(&format!("g{GROUP}_u4_bf16_b_bf16")).expect("the affine term parses");
    writer
        .object(name, |o| {
            o.shape(vec![rows as u64, k as u64])
                .term(term.clone())
                .planes([codes.as_slice(), scales.as_slice(), biases.as_slice()])
        })
        .unwrap_or_else(|why| panic!("`{name}`: {why}"));
}

fn dense_tensor(writer: &mut ztensor::Writer, name: &str, rows: usize, k: usize, seed: u64) {
    let mut rng = Lcg(seed);
    let mut bytes = Vec::with_capacity(rows * k * 2);
    for _ in 0..(rows * k) {
        bytes.extend_from_slice(&bf16_bits(0.08 * rng.unit()).to_le_bytes());
    }
    writer
        .add(
            name,
            vec![rows as u64, k as u64],
            ztensor::Leaf::BF16,
            &bytes,
        )
        .unwrap_or_else(|why| panic!("`{name}`: {why}"));
}

fn write_checkpoint(path: &Path) {
    let mut writer =
        ztensor::Writer::create(path).unwrap_or_else(|why| panic!("{}: {why}", path.display()));
    affine_tensor(&mut writer, "down", HIDDEN as usize, INTER as usize, 0xd0e4);
    dense_tensor(
        &mut writer,
        "embed",
        VOCAB as usize,
        HIDDEN as usize,
        0xe1b_e11,
    );
    affine_tensor(
        &mut writer,
        "gate_up",
        2 * INTER as usize,
        HIDDEN as usize,
        0x9a7e,
    );
    dense_tensor(
        &mut writer,
        "lm_head",
        VOCAB as usize,
        HIDDEN as usize,
        0x4ead,
    );
    writer
        .finish()
        .unwrap_or_else(|why| panic!("{}: {why}", path.display()));
}

struct Scratch(PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

struct Fixture {
    trace: Trace,
    contract: ModelContract,
    container: PathBuf,
    _dir: Scratch,
}

fn fixture() -> Fixture {
    let trace = trace_hybrid("swiglu-affine-micro", &Micro::new(), Platform::Cuda);
    let dir = std::env::temp_dir().join(format!("pie-swiglu-tile-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap_or_else(|why| panic!("{}: {why}", dir.display()));
    let container = dir.join("micro.zt");
    write_checkpoint(&container);
    let source = ztensor::Source::open(&container).expect("the fixture opens");
    let contract = poem::import::own_contract(&source, &trace.params, 1, Platform::Cuda)
        .expect("a container of the plan's own planes is read by the plan's own names");
    drop(source);
    Fixture {
        trace,
        contract,
        container,
        _dir: Scratch(dir),
    }
}

fn fire(fixture: &Fixture, knobs: Knobs) -> backend_cuda::Result<(Vec<f32>, Vec<u64>)> {
    let ceiling = TOKENS.next_multiple_of(PAGE);
    let mut shell = Shell::load(Boot {
        trace: fixture.trace.clone(),
        contract: &fixture.contract,
        checkpoint: &fixture.container,
        budget: Budget::new(1, ceiling),
        patches: None,
        voxels: None,
        page_size: PAGE,
        context: ceiling,
        slots: 1,
        kv_budget: Some(backend_cuda::store::KvSize::Bytes(crate::POOL)),
        allowance: engine::Allowance::WHOLE,
        context_from: Default::default(),
        ordinal: 0,
        // Eager: the fold is read off the walk, not a recorded body.
        knobs: Knobs {
            pin: Some((Graphs::Off, None)),
            ..knobs
        },
        cache_dir: None,
        runahead: engine::runahead::Runahead::F1,
        residency: backend_cuda::experts::Plan::default(),
        world: backend_cuda::World::default(),
        expert: backend_cuda::World::default(),
        comm: core::ptr::null_mut(),
        steps: engine::StepRules::runtime(),
    })?;
    shell.open(0).expect("slot 0 opens");
    let prompt: Vec<u32> = (0..TOKENS).map(|t| (t * 7 + 11) % VOCAB).collect();
    let mut rows = shell.fire(&[Lane {
        slot: 0,
        word: 0,
        tokens: &prompt,
    }])?;
    Ok((rows.remove(0), shell.decoded_tiles().to_vec()))
}

/// A fused gate-up projection whose fused kernel passes on a quantised bank
/// runs its matmul through the decoded tile, as the unfused matmul did: the
/// tile is sized to the packed plane, not only to the planes plain linears
/// read.
#[test]
fn a_fused_swiglu_sizes_the_decoded_tile_to_its_packed_plane() {
    if !backend_cuda::device::present() {
        eprintln!("skipping: no CUDA device on this machine");
        return;
    }
    let fixture = fixture();

    let catalog = poem_compiler::kernels::catalog_for_forms(&[("fused.matmul_glu", "")]);
    let fused = poem_compiler::fuse::select::annotate_specs(
        fixture.trace.clone(),
        &catalog,
        &std::collections::BTreeMap::new(),
    );
    assert!(
        fused.covers.iter().any(|c| c.candidates.iter().any(|cand| {
            matches!(cand.binding, Binding::Pack(_))
                && cand
                    .call
                    .as_ref()
                    .is_some_and(|call| call.symbol == "fused.matmul_glu")
        })),
        "the gate-up matmul and the swiglu over it form one cover"
    );

    let (folded, tiles) = fire(&fixture, Knobs::default()).expect("the folded pair serves");
    let (apart, apart_tiles) = fire(
        &fixture,
        Knobs {
            diagnostics: Diagnostics {
                fuse_chains: false,
                ..Diagnostics::default()
            },
            ..Knobs::default()
        },
    )
    .expect("the unfolded pair serves");

    let packed = 2 * u64::from(INTER) * HIDDEN * 2;
    assert!(
        tiles.first().is_some_and(|tile| *tile >= packed),
        "the main stream's decoded tile {tiles:?} holds the {packed}-byte packed gate-up plane"
    );
    assert_eq!(tiles, apart_tiles, "folding the pair moves no tile");
    assert!(
        folded.iter().all(|value| value.is_finite()),
        "the folded fire read out a non-finite logit"
    );
    assert_eq!(
        folded, apart,
        "the folded pair decodes the same plane into the same tile as the pair apart, so it \
         answers the same logits"
    );
}
