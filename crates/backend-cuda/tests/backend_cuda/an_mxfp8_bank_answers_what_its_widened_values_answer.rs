#![cfg(all(feature = "device", feature = "cuda"))]

//! A routed bank held as FP8 answers the logits the same bank widened to
//! bf16 answers: every value here is exact at bf16, so the two differ only by
//! rounding. As MXFP8 (e4m3 codes, an e8m0 exponent a 32 of each row, no
//! activation quantization), its down projection's K 384, twelve exponents a
//! row (three atom columns), as Inkling 2's 1152 is. As block FP8 (an f32
//! factor a 128x128 block), at extents that end part way through a block,
//! as Nemotron-3 Nano's experts (1856) and its Mamba projection (10304) do.

use std::path::Path;

use crate::common::{contract_of, fnv};
use backend_cuda::{Graphs, Knobs, Lane, Shell};
use poem::{Dtype, ForwardHybrid, Input, Platform, Request, StateRows, Weight, ops, trace_hybrid};
use poem_compiler::Budget;
use poem_ir::{ActQuant, RouteScore, Trace};

const VOCAB: u32 = 64;
const EXPERTS: u32 = 8;
const TOP_K: u32 = 4;
const CEILING: u32 = 128;

/// A model's extents: its rows, its experts' inner rows and, where it has
/// one, the dense pair's after them.
#[derive(Clone, Copy)]
struct Sizes {
    hidden: u64,
    inter: u64,
    dense: Option<u64>,
}

struct Moe {
    embed: Weight,
    router: Weight,
    up: Weight,
    down: Weight,
    dense: Option<[Weight; 2]>,
    head: Weight,
}

impl Moe {
    fn new(bank: Dtype, act: Option<ActQuant>, sizes: Sizes) -> Self {
        let (e, hidden, inter) = (u64::from(EXPERTS), sizes.hidden, sizes.inter);
        let held = |weight: Weight| Weight { act, ..weight };
        Self {
            embed: Weight::sym("embed", [u64::from(VOCAB), hidden], Dtype::Bf16),
            router: Weight::sym("moe.router", [e, hidden], Dtype::Bf16),
            up: held(Weight::sym("moe.up", [e, inter, hidden], bank)),
            down: held(Weight::sym("moe.down", [e, hidden, inter], bank)),
            dense: sizes.dense.map(|n| {
                [
                    held(Weight::sym("held.up", [n, hidden], bank)),
                    held(Weight::sym("held.down", [hidden, n], bank)),
                ]
            }),
            head: Weight::sym("lm_head", [u64::from(VOCAB), hidden], Dtype::Bf16),
        }
    }
}

impl ForwardHybrid for Moe {
    fn states(&self) -> StateRows {
        StateRows::new()
    }

    fn forward(&self, inputs: Input) {
        let x = ops::gather::embed(&inputs.tokens(), &self.embed, VOCAB);
        let r_logits = ops::linear::matmul(&x, &self.router);
        let (routes, weights) = ops::linear::moe_route(
            &r_logits,
            EXPERTS,
            TOP_K,
            RouteScore::Softmax,
            None,
            None,
            None,
            None,
            None,
        );
        let up = ops::linear::indexed_matmul(&x, &self.up, &routes, TOP_K, None);
        let act = ops::elemwise::gelu(&up, true);
        let down = ops::linear::indexed_matmul(&act, &self.down, &routes, TOP_K, None);
        let mut combined = ops::linear::weighted_sum(&down, &weights);
        if let Some([up, down]) = &self.dense {
            combined = ops::linear::matmul(&ops::linear::matmul(&combined, up), down);
        }
        let logits = ops::linear::lm_head(&combined, &self.head);
        poem::output("logits", &logits, None);
    }
}

fn e4m3(code: u8) -> f32 {
    let (sign, exp, man) = (code >> 7, (code >> 3) & 15, f32::from(code & 7));
    let v = if exp == 0 {
        man / 8.0 * 2f32.powi(-6)
    } else {
        (1.0 + man / 8.0) * 2f32.powi(i32::from(exp) - 7)
    };
    if sign == 1 { -v } else { v }
}

/// The seed's next draw.
fn next(seed: &mut u64) -> u64 {
    *seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
    *seed >> 33
}

/// An FP8 weight's codes, seeded by its name, short of NaN.
fn codes(name: &str, count: usize) -> Vec<u8> {
    let mut seed = fnv(name);
    (0..count)
        .map(|_| ((next(&mut seed) % 0x70) as u8) | (((next(&mut seed) & 1) as u8) << 7))
        .collect()
}

/// Its scales, each a power of two (its e8m0 exponent), 2^-7..2^-2.
fn exponents(name: &str, count: usize) -> Vec<u8> {
    let mut seed = fnv(name) ^ 1;
    (0..count)
        .map(|_| 120 + (next(&mut seed) % 6) as u8)
        .collect()
}

fn power(exponent: u8) -> f32 {
    2f32.powi(i32::from(exponent) - 127)
}

/// The FP8 weight `name` of `shape` at bf16, a scale a block of `block`
/// (rows, columns), the last of a side what is left of it.
fn widened(name: &str, shape: &[u64], block: (usize, usize)) -> Vec<u8> {
    let [leads @ .., rows, columns] = shape else {
        panic!("`{name}` is no projection");
    };
    let (rows, columns) = (*rows as usize, *columns as usize);
    let leads = leads.iter().product::<u64>() as usize;
    let across = columns.div_ceil(block.1);
    let down = rows.div_ceil(block.0);
    let exps = exponents(name, leads * down * across);
    codes(name, leads * rows * columns)
        .iter()
        .enumerate()
        .flat_map(|(at, &c)| {
            let (row, column) = (at / columns, at % columns);
            let (lead, row) = (row / rows, row % rows);
            let block = (lead * down + row / block.0) * across + column / block.1;
            let v = e4m3(c) * power(exps[block]);
            ((v.to_bits() >> 16) as u16).to_le_bytes()
        })
        .collect()
}

fn write(path: &Path, trace: &Trace, block: (usize, usize)) {
    let mut planes: Vec<_> = trace.params.iter().collect();
    planes.sort_by(|a, b| a.name.cmp(&b.name));
    let mut writer = ztensor::Writer::create(path).expect("the checkpoint opens");
    for param in planes {
        let shape = param.shape.clone();
        let count = shape.iter().product::<u64>() as usize;
        let stem = param
            .name
            .strip_suffix(poem_ir::SCALES)
            .unwrap_or(&param.name);
        let (leaf, bytes): (ztensor::Leaf, Vec<u8>) = match param.dtype {
            Dtype::E4m3 => (ztensor::Leaf::E4M3, codes(stem, count)),
            Dtype::E8m0 => (ztensor::Leaf::E8M0, exponents(stem, count)),
            Dtype::F32 => {
                let factors = exponents(stem, count).into_iter().map(power);
                let bytes = factors.flat_map(f32::to_le_bytes).collect();
                (ztensor::Leaf::F32, bytes)
            }
            Dtype::Bf16 if stem.ends_with(".up") || stem.ends_with(".down") => {
                (ztensor::Leaf::BF16, widened(stem, &shape, block))
            }
            Dtype::Bf16 => {
                let mut seed = fnv(&param.name);
                let bytes = (0..count)
                    .flat_map(|_| {
                        seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                        let v = 0.5 * (((seed >> 33) as f32 / (1u64 << 31) as f32) - 0.5);
                        ((v.to_bits() >> 16) as u16).to_le_bytes()
                    })
                    .collect();
                (ztensor::Leaf::BF16, bytes)
            }
            other => panic!(
                "`{}` is {other:?}, which this miniature does not seed",
                param.name
            ),
        };
        writer
            .add(param.name.as_str(), shape, leaf, &bytes)
            .unwrap_or_else(|why| panic!("`{}`: {why}", param.name));
    }
    writer.finish().expect("the checkpoint closes");
}

/// Where a load keeps its experts.
#[derive(Clone, Copy, Debug)]
enum Load {
    /// On the device, beside the other weights.
    Dense,
    /// In the pool for its life, each slot filled from the serving file.
    Held,
    /// Told so too, of a pool that has no room for them: in a host copy.
    Short,
    /// In a host copy, read there or from the slots the pool has for them.
    Copied,
}

/// The logits of a prompt of each of `prompts` rows, one after another.
fn logits(
    bank: Dtype,
    act: Option<ActQuant>,
    sizes: Sizes,
    block: (usize, usize),
    prompts: &[u32],
) -> Vec<Vec<f32>> {
    loaded(Load::Dense, bank, act, sizes, block, prompts)
}

fn loaded(
    load: Load,
    bank: Dtype,
    act: Option<ActQuant>,
    sizes: Sizes,
    block: (usize, usize),
    prompts: &[u32],
) -> Vec<Vec<f32>> {
    let model = Moe::new(bank, act, sizes);
    let trace = trace_hybrid(&format!("moe-{bank:?}"), &model, Platform::Cuda);
    let dir = tempfile::tempdir().expect("scratch dir");
    let container = dir.path().join("model.zt");
    write(&container, &trace, block);
    // The serving file: each block of a plane beside its digest, which a
    // load filling its slots from it checks.
    let artifact = dir.path().join("serving.zt");
    checkpoint::testkit::artifact::import(
        &container,
        &contract_of(&container, &trace),
        &checkpoint::layout::Records::canonical(),
        &artifact,
    )
    .expect("the serving file is written");
    let contract = {
        let source = ztensor::Source::open(&artifact).expect("it opens");
        poem::import::own_contract(&source, &trace.params, 1, Platform::Cuda)
            .expect("it holds the trace's planes")
    };
    let target =
        checkpoint::plan::StorageTarget::for_backend(checkpoint::types::BackendKind::Cuda, 0, 1);
    let prospect = backend_cuda::weights::prospect(&trace, &contract, &artifact, target)
        .expect("its planes are ranked");
    let mut budget = Budget::new(1, CEILING);
    budget.buckets = vec![1, 16, 64, CEILING];
    let staged = Shell::stage(backend_cuda::Boot {
        knobs: Knobs {
            pin: Some((Graphs::Off, None)),
            weights: match load {
                Load::Dense => backend_cuda::WeightPin::Dense,
                Load::Held | Load::Short | Load::Copied => Knobs::default().weights,
            },
            weights_held: matches!(load, Load::Held | Load::Short),
            ..Knobs::default()
        },
        // (a pool of stated bytes is its cache rows' alone)
        kv_budget: match load {
            Load::Held => None,
            Load::Dense | Load::Short | Load::Copied => {
                Some(backend_cuda::store::KvSize::Bytes(crate::common::POOL))
            }
        },
        residency: match load {
            Load::Dense => backend_cuda::experts::Plan::default(),
            Load::Held | Load::Short | Load::Copied => {
                backend_cuda::experts::Plan::cut(&prospect.ranking)
            }
        },
        ..crate::common::boot(trace.clone(), &contract, &artifact, budget, CEILING, 1)
    })
    .expect("model stages");
    let mut shell = staged.finish().expect("model arms");
    if !matches!(load, Load::Dense) {
        let facts = shell.chunk_facts().expect("the pool is stated");
        let seated = facts.weights.iter().all(|shape| shape.seated.is_some());
        assert_eq!(seated, matches!(load, Load::Held), "{load:?}");
    }
    let mut fired = Vec::new();
    for &rows in prompts {
        // (which clears what the last prompt left in it)
        shell.open(0).expect("slot opens");
        let prompt: Vec<u32> = (0..rows).map(|t| (t * 7 + 3) % VOCAB).collect();
        let word = trace.facts.word(&Request::new(rows, false));
        let mut out = shell
            .fire(&[Lane {
                slot: 0,
                word,
                tokens: &prompt,
            }])
            .expect("fire succeeds");
        fired.push(out.remove(0));
    }
    fired
}

/// Asserts `held` and `wide`, a prompt's logits each, point one way.
fn agree(prompts: &[u32], held: &[Vec<f32>], wide: &[Vec<f32>]) {
    for ((rows, held), wide) in prompts.iter().zip(held).zip(wide) {
        assert_eq!(held.len(), wide.len());
        let (mut dot, mut a, mut b) = (0f64, 0f64, 0f64);
        for (&x, &y) in held.iter().zip(wide) {
            dot += f64::from(x) * f64::from(y);
            a += f64::from(x) * f64::from(x);
            b += f64::from(y) * f64::from(y);
        }
        let cos = dot / (a.sqrt() * b.sqrt()).max(1e-30);
        eprintln!("{rows} rows, held vs widened: cos={cos:.6}");
        assert!(
            cos > 0.999,
            "at {rows} rows the logits drift from the widened values' (cos {cos})"
        );
    }
}

#[test]
fn an_mxfp8_bank_answers_what_its_widened_values_answer() {
    if !crate::common::require_device() {
        return;
    }
    let sizes = Sizes {
        hidden: 256,
        inter: 384,
        dense: None,
    };
    let of = |bank| logits(bank, None, sizes, (1, 32), &[24]);
    agree(&[24], &of(Dtype::Mxfp8), &of(Dtype::Bf16));
}

/// The prompts take each kernel a product or a select fires in: a decode's
/// few rows, a tiled batch's, and the plane widened whole.
#[test]
fn a_block_fp8_weight_ending_within_a_block_answers_what_its_widened_values_answer() {
    if !crate::common::require_device() {
        return;
    }
    let sizes = Sizes {
        hidden: 2688,
        inter: 1856,
        dense: Some(10304),
    };
    let prompts = [1, 8, 24, 48, 100];
    let of = |bank, act| logits(bank, act, sizes, (128, 128), &prompts);
    let wide = of(Dtype::Bf16, None);
    let quantized = Some(ActQuant::E4m3 { gran: 128 });
    agree(&prompts, &of(Dtype::E4m3tile128, quantized), &wide);

    // A bank its product quantizes no activation for: a draft head's, beside
    // layers in other codes.
    let sizes = Sizes {
        dense: None,
        ..sizes
    };
    let of = |bank| logits(bank, None, sizes, (128, 128), &prompts);
    agree(&prompts, &of(Dtype::E4m3tile128), &of(Dtype::Bf16));
}

/// An FP8 bank's codes and scales are laid for its kernels wherever a load
/// keeps it: on the device, in slots filled from the file, in a host copy, one
/// made because the pool has no room for the slots among them.
/// Each answers the same logits, bit for bit.
#[test]
fn an_fp8_bank_answers_the_same_wherever_its_load_lays_it() {
    if !crate::common::require_device() {
        return;
    }
    let prompts = [1, 24, 100];
    let act = |gran| Some(ActQuant::E4m3 { gran });
    for (bank, act, hidden, inter, block) in [
        (Dtype::E4m3tile128, act(128), 2688, 1856, (128, 128)),
        (Dtype::E4m3tile128, act(128), 256, 384, (128, 128)),
        (Dtype::Mxfp8, act(32), 256, 384, (1, 32)),
    ] {
        let sizes = Sizes {
            hidden,
            inter,
            dense: None,
        };
        let of = |load| loaded(load, bank, act, sizes, block, &prompts);
        let dense = of(Load::Dense);
        for load in [Load::Held, Load::Short, Load::Copied] {
            assert!(
                of(load) == dense,
                "{bank:?} of {inter} inner rows, {load:?}: other logits than held dense"
            );
        }
    }
}
