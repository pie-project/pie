#![cfg(feature = "device")]

//! `attn.rel_pos` through the engine (`kernels/cuda/attn/rel_pos.cu`, launched by
//! `kernels/cuda/attn/attn.poem`: the sinusoids, their projection and the attention, three
//! passes over one scratch) against backend-cpu's host reference on the same trace and
//! weights: two clips of unequal length a fire, over the whole clip and by chunks, at the
//! FastConformer encoders' widths (8 heads of 128 and of 160) and a small one.

use std::path::Path;

use backend_cpu::Forward;
use backend_cpu::forward::{Output, StreamLane, StreamStep, Values};
use backend_cuda::serve::{Clips, Seated};
use backend_cuda::{Boot, Graphs, Knobs, Lane, Recording, Shell};
use poem::{Dtype, ForwardHybrid, Input, Platform, StateRows, Weight, trace_hybrid};
use poem_compiler::{Budget, VoxelLadder};
use poem_ir::{InputAxis, Request, Trace};

use crate::common::bf16_bits;

struct Case {
    heads: usize,
    head_dim: usize,
    clips: [usize; 2],
    chunks: Option<(u32, u32)>,
}

impl Case {
    fn width(&self) -> usize {
        self.heads * self.head_dim
    }
}

struct RelPos<'a>(&'a Case);

impl ForwardHybrid for RelPos<'_> {
    fn states(&self) -> StateRows {
        StateRows::new()
    }

    fn forward(&self, inputs: Input) {
        let case = self.0;
        let c = case.width();
        let grid = inputs.grid();
        let x = inputs.input("x", Dtype::Bf16, InputAxis::Voxel, 3 * c as u32, None);
        let qkv = poem::ops::gather::split_cols(&x, &[c as u32; 3]);
        let (h, d) = (case.heads as u64, case.head_dim as u64);
        let o = poem::ops::attn::rel_pos(
            &qkv[0],
            &qkv[1],
            &qkv[2],
            &grid,
            &Weight::sym("rel_k", [c as u64, c as u64], Dtype::Bf16),
            &Weight::sym("bias_u", [h, d], Dtype::F32),
            &Weight::sym("bias_v", [h, d], Dtype::F32),
            1.0 / (case.head_dim as f32).sqrt(),
            case.chunks.map(|k| k.0),
            case.chunks.map(|k| k.1),
            None,
        )
        .unwrap();
        poem::output("o", &o, Some(&grid));
    }
}

struct Lcg(u64);

impl Lcg {
    fn unit(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        ((self.0 >> 33) as f32 / (1u64 << 31) as f32) - 0.5
    }
}

fn bf16_round(v: f32) -> f32 {
    f32::from_bits(u32::from(bf16_bits(v)) << 16)
}

struct Draws {
    /// Each clip's `[n, 3C]` rows, bf16-exact.
    x: Vec<Vec<f32>>,
    rel_k: Vec<f32>,
    bias_u: Vec<f32>,
    bias_v: Vec<f32>,
}

fn draws(case: &Case, seed: u64) -> Draws {
    let c = case.width();
    let mut rng = Lcg(seed);
    let x = (case.clips.iter())
        .map(|&n| {
            (0..n * 3 * c)
                .map(|_| bf16_round(rng.unit() * 2.0))
                .collect()
        })
        .collect();
    let s = 2.0 / (c as f32).sqrt();
    let rel_k = (0..c * c).map(|_| bf16_round(rng.unit() * s)).collect();
    let bias_u = (0..c).map(|_| rng.unit() * 0.5).collect();
    let bias_v = (0..c).map(|_| rng.unit() * 0.5).collect();
    Draws {
        x,
        rel_k,
        bias_u,
        bias_v,
    }
}

fn write_checkpoint(path: &Path, case: &Case, d: &Draws) {
    let c = case.width() as u64;
    let bf16 =
        |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| bf16_bits(*x).to_le_bytes()).collect() };
    let f32s = |v: &[f32]| -> Vec<u8> { v.iter().flat_map(|x| x.to_le_bytes()).collect() };
    let (h, hd) = (case.heads as u64, case.head_dim as u64);
    let mut writer = ztensor::Writer::create(path).expect("the container opens");
    writer
        .add("bias_u", vec![h, hd], ztensor::Leaf::F32, &f32s(&d.bias_u))
        .expect("bias_u");
    writer
        .add("bias_v", vec![h, hd], ztensor::Leaf::F32, &f32s(&d.bias_v))
        .expect("bias_v");
    writer
        .add("rel_k", vec![c, c], ztensor::Leaf::BF16, &bf16(&d.rel_k))
        .expect("rel_k");
    writer.finish().expect("the container closes");
}

/// backend-cpu's `o` over the case's clips: the reference.
fn host(trace: &Trace, case: &Case, d: &Draws) -> Vec<f32> {
    let plane = |name: &str, count: usize| -> Vec<f32> {
        let p = match name {
            "rel_k" => &d.rel_k,
            "bias_u" => &d.bias_u,
            "bias_v" => &d.bias_v,
            other => panic!("no weight `{other}`"),
        };
        assert_eq!(p.len(), count, "`{name}`");
        p.clone()
    };
    let mut forward = Forward::new(trace.clone(), None, &plane).expect("the host loads");
    let step = StreamStep {
        lanes: (case.clips.iter())
            .map(|&n| StreamLane {
                word: trace.facts.word(&Request::new(n as u32, false)),
                rows: n,
                clip: Some([1, 1, n as u32]),
            })
            .collect(),
        inputs: vec![("x", d.x.concat())],
        tokens: Vec::new(),
    };
    let outs = forward.stream(&step).expect("the host step runs");
    match outs.iter().find(|o| o.name == "o") {
        Some(Output {
            values: Values::F32(v),
            ..
        }) => v.clone(),
        _ => panic!("the host reads out no `o`"),
    }
}

/// The device's `o`, a clip a lane, against the host's: the largest absolute difference.
fn device_against_host(case: &Case, seed: u64, knobs: Knobs) -> f32 {
    let dir = std::env::temp_dir().join(format!(
        "pie-rel-pos-{}-{}-{seed}",
        std::process::id(),
        case.width()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("a scratch directory");
    let container = dir.join("rel_pos.zt");
    let d = draws(case, seed);
    write_checkpoint(&container, case, &d);

    let model = RelPos(case);
    let trace = trace_hybrid("rel-pos", &model, Platform::Cuda);
    let want = host(&trace, case, &d);
    let source = ztensor::Source::open(&container).expect("the container opens");
    let contract = {
        let mut b = poem::import::Builder::new(&source, 1, Platform::Cuda);
        let (c, h, hd) = (case.width() as u64, case.heads as u64, case.head_dim as u64);
        for w in [
            Weight::sym("rel_k", [c, c], Dtype::Bf16),
            Weight::sym("bias_u", [h, hd], Dtype::F32),
            Weight::sym("bias_v", [h, hd], Dtype::F32),
        ] {
            b.read_own(&w)
                .unwrap_or_else(|why| panic!("`{}`: {why}", w.name));
        }
        b.build().expect("the contract builds")
    };
    drop(source);

    let total: usize = case.clips.iter().sum();
    let mut shell = Shell::load(Boot {
        voxels: Some(VoxelLadder::new((total as u32 + 8) * 4, 4)),
        knobs,
        ..crate::common::boot(trace, &contract, &container, Budget::new(4, 16), 64, 4)
    })
    .expect("the attention loads");
    shell.open(0).expect("slot 0 opens");
    shell.open(1).expect("slot 1 opens");
    let payloads: Vec<Vec<u8>> = (d.x.iter())
        .map(|x| x.iter().flat_map(|v| bf16_bits(*v).to_le_bytes()).collect())
        .collect();
    let tokens = [0u32];
    let lanes = [0, 1].map(|slot| {
        Seated::of(Lane {
            slot,
            word: 0,
            tokens: &tokens,
        })
    });
    let boxes = case.clips.map(|n| [[1, 1, n as u32]]);
    let clips = [0, 1].map(|l| Clips {
        lane: l,
        clips: &boxes[l as usize],
        payload: &payloads[l as usize],
        input: 0,
    });
    let answered = shell
        .fire_voxels(&lanes, &clips)
        .expect("the attention fires");
    assert_eq!(answered.len(), 2, "one answer a lane");
    let c = case.width();
    let mut worst = 0f32;
    let mut at = 0;
    for (l, (got, got_boxes)) in answered.iter().enumerate() {
        let n = case.clips[l];
        assert_eq!(
            got_boxes,
            &vec![[1, 1, n as u32]],
            "lane {l}'s clip comes back whole"
        );
        assert_eq!(got.len(), n * c, "lane {l}: a row a voxel, {c} wide");
        let want = &want[at * c..(at + n) * c];
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            assert!(g.is_finite(), "lane {l} row {} col {}: {g}", i / c, i % c);
            worst = worst.max((g - w).abs());
        }
        let live = got.iter().filter(|v| v.abs() > 1e-3).count();
        assert!(
            live * 2 > got.len(),
            "lane {l}: mostly zeros, not an attention"
        );
        at += n;
    }
    drop(shell);
    let _ = std::fs::remove_dir_all(&dir);
    worst
}

#[test]
fn relative_position_attention_answers_the_host_reference() {
    if !crate::common::require_device() {
        return;
    }
    let cases = [
        Case {
            heads: 2,
            head_dim: 96,
            clips: [13, 30],
            chunks: None,
        },
        Case {
            heads: 2,
            head_dim: 96,
            clips: [13, 30],
            chunks: Some((4, 2)),
        },
        Case {
            heads: 8,
            head_dim: 128,
            clips: [37, 150],
            chunks: None,
        },
        Case {
            heads: 8,
            head_dim: 128,
            clips: [37, 150],
            chunks: Some((4, 14)),
        },
        Case {
            heads: 8,
            head_dim: 160,
            clips: [64, 101],
            chunks: None,
        },
    ];
    for (i, case) in cases.iter().enumerate() {
        // the last as serving fires it, the others launched eagerly
        let knobs = if i + 1 == cases.len() {
            Knobs::default()
        } else {
            Knobs {
                pin: Some((Graphs::Off, Some(Recording::Off))),
                ..Knobs::default()
            }
        };
        let worst = device_against_host(case, 0x7e1 + i as u64, knobs);
        eprintln!(
            "rel_pos {} heads of {}, clips {:?}, chunks {:?}: max |cuda - cpu| {worst:.3e}",
            case.heads, case.head_dim, case.clips, case.chunks
        );
        // both round the output to bf16: a unit in its last place
        assert!(worst <= 2e-3, "case {i}: max |err| {worst}");
    }
}

/// The voxel rows a load of `case` derives (`VoxelLadder` at 0 rows) when
/// the card allows it `allowed` bytes.
fn derived_rows(case: &Case, allowed: u64) -> u32 {
    let dir = std::env::temp_dir().join(format!(
        "pie-rel-pos-rung-{}-{}",
        std::process::id(),
        case.chunks.is_some()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("a scratch directory");
    let container = dir.join("rel_pos.zt");
    write_checkpoint(&container, case, &draws(case, 1));
    let trace = trace_hybrid("rel-pos", &RelPos(case), Platform::Cuda);
    let source = ztensor::Source::open(&container).expect("the container opens");
    let contract = {
        let mut b = poem::import::Builder::new(&source, 1, Platform::Cuda);
        let (c, h, hd) = (case.width() as u64, case.heads as u64, case.head_dim as u64);
        for w in [
            Weight::sym("rel_k", [c, c], Dtype::Bf16),
            Weight::sym("bias_u", [h, hd], Dtype::F32),
            Weight::sym("bias_v", [h, hd], Dtype::F32),
        ] {
            b.read_own(&w)
                .unwrap_or_else(|why| panic!("`{}`: {why}", w.name));
        }
        b.build().expect("the contract builds")
    };
    drop(source);
    let shell = Shell::load(Boot {
        voxels: Some(VoxelLadder::new(0, 4)),
        allowance: engine::Allowance {
            budget: Some(allowed),
        },
        ..crate::common::boot(trace, &contract, &container, Budget::new(4, 16), 64, 4)
    })
    .expect("the attention loads");
    let (_, rows) = shell.voxel_limits();
    drop(shell);
    let _ = std::fs::remove_dir_all(&dir);
    rows
}

/// A whole-clip relative-position attention states two `[2·rows − 1, C]`
/// f32 tables of scratch, more than its rows take of the arena; by chunks
/// they span the window alone. Under one allowance, the whole-clip load's
/// derived voxel rung is cut to what its tables leave room for, so it is
/// the smaller of the two, though their arenas are alike.
#[test]
fn a_derived_voxel_rung_leaves_room_for_the_tables_its_attention_states() {
    if !crate::common::require_device() {
        return;
    }
    let case = |chunks| Case {
        heads: 8,
        head_dim: 128,
        clips: [37, 150],
        chunks,
    };
    let allowed = 6 << 30;
    let whole = derived_rows(&case(None), allowed);
    let chunked = derived_rows(&case(Some((4, 14))), allowed);
    eprintln!("derived voxel rows: whole clip {whole}, by chunks {chunked}");
    assert!(whole > 0, "the whole-clip load seats a voxel rung");
    assert!(
        whole * 3 < chunked * 2,
        "the whole-clip rung ({whole} rows) leaves no room for its tables beside \
         the chunked one's ({chunked} rows)"
    );
}
