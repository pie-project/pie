//! Latent attention's two batched products over its `kv_b` plane
//! (`attn.mla_absorb_q` over each head's key half, `attn.mla_absorb_out`
//! over its value half) answer on the device what their sums say, computed
//! here on the host. The heads, the rows, the rank and the two head widths
//! all differ, so no stride, leading dimension or transposition stands in
//! for another; each op has a row of its own, fired at every prompt length.

use std::path::PathBuf;

use crate::common::fnv;
use backend_cuda::{Boot, Knobs, Lane, Shell};
use poem::star::{Program, Source};
use poem::{Dtype, Platform, Request};
use poem_compiler::Budget;

const VOCAB: usize = 64;
const HEADS: usize = 5;
const RANK: usize = 9;
const NOPE: usize = 12;
const VALUE: usize = 20;
const PROMPT: [u32; 7] = [3, 41, 9, 27, 60, 14, 33];

struct Scratch(PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// `count` values within ±0.5, held at bf16, `name`'s own.
fn plane(name: &str, count: usize) -> Vec<f32> {
    let mut seed = fnv(name);
    (0..count)
        .map(|_| {
            seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            let unit = ((seed >> 33) as f32 / (1u64 << 31) as f32) - 0.5;
            f32::from_bits(unit.to_bits() & 0xffff_0000)
        })
        .collect()
}

/// `[heads, from]` by each head's `kv_b` half: `q[h, k] * K_h[k, r]` summed
/// over the key width (`out` false), or `l[h, r] * V_h[v, r]` over the rank.
fn absorbed(x: &[f32], kv_b: &[f32], out: bool) -> Vec<f32> {
    let at = |h: usize, row: usize, r: usize| kv_b[(h * (NOPE + VALUE) + row) * RANK + r];
    let mut y = Vec::new();
    for h in 0..HEADS {
        if out {
            for v in 0..VALUE {
                y.push(
                    (0..RANK)
                        .map(|r| x[h * RANK + r] * at(h, NOPE + v, r))
                        .sum(),
                );
            }
        } else {
            for r in 0..RANK {
                y.push((0..NOPE).map(|k| x[h * NOPE + k] * at(h, k, r)).sum());
            }
        }
    }
    y
}

fn answers_its_formula(op: &str, from: usize, to: usize, out: bool) {
    let (wide, read) = (HEADS * from, HEADS * to);
    let planed = HEADS * (NOPE + VALUE);
    let entry = format!(
        r#"
def forward(s, inputs):
    x = ops.attn.{op}(s.embed(inputs.tokens()), s.kv_b, {HEADS}, {RANK}, {NOPE}, {VALUE})
    output("logits", ops.linear.lm_head(ops.gather.rows(x, inputs.readout_rows()), s.head))

def model():
    return program(struct(
    embed = embed({VOCAB}, {wide}),
    head = linear({read}, {VOCAB}),
    kv_b = linear({RANK}, {planed}),
), forward)
"#
    );
    let trace = Program::open(&Source::files([("t.poem", entry)]).unwrap(), "t.poem")
        .unwrap_or_else(|e| panic!("{e:#}"))
        .trace("absorb", Platform::Cuda, &poem::star::Knobs::default())
        .unwrap_or_else(|e| panic!("{e:#}"));

    let dir = std::env::temp_dir().join(format!("pie-{op}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("a scratch directory");
    let _scratch = Scratch(dir.clone());
    let ckpt = dir.join("t.zt");
    let mut writer = ztensor::Writer::create(&ckpt).expect("a checkpoint writer");
    let mut params: Vec<_> = trace.params.iter().collect();
    params.sort_by_key(|p| p.name.to_string());
    for param in params {
        assert_eq!(param.dtype, Dtype::Bf16, "{}", param.name);
        let count = param.shape.iter().product::<u64>() as usize;
        let bytes: Vec<u8> = (plane(&param.name.to_string(), count).iter())
            .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
            .collect();
        writer
            .add(
                param.name.as_str(),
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

    let mut shell = Shell::load(Boot {
        knobs: Knobs {
            profiles: Some(dir.clone()),
            // A prompt fires whole, whatever rows the estimate would pick.
            every_rung: Some(backend_cuda::EveryRung::To(128)),
            ..Default::default()
        },
        ..crate::common::boot(trace.clone(), &contract, &ckpt, Budget::new(1, 128), 128, 1)
    })
    .unwrap_or_else(|e| panic!("the row loads: {e}"));
    shell.open(0).expect("slot 0 opens");

    let embed = plane("embed", VOCAB * wide);
    let kv_b = plane("kv_b", planed * RANK);
    let head = plane("head", VOCAB * read);
    for rows in 1..=PROMPT.len() {
        let device = shell
            .fire(&[Lane {
                slot: 0,
                word: trace.facts.word(&Request::new(rows as u32, false)),
                tokens: &PROMPT[..rows],
            }])
            .expect("the prompt fires")
            .remove(0);
        let token = PROMPT[rows - 1] as usize;
        let y = absorbed(&embed[token * wide..(token + 1) * wide], &kv_b, out);
        let want: Vec<f32> = (head.chunks(read))
            .map(|w| w.iter().zip(&y).map(|(a, b)| a * b).sum())
            .collect();
        assert_eq!(device.len(), want.len());
        let top = want.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        // Two bf16 roundings, each within 2^-8.
        for (i, (d, w)) in device.iter().zip(&want).enumerate() {
            assert!(
                (d - w).abs() <= 0.01 * top,
                "{op} at {rows} rows, logit {i}: {d} vs {w}"
            );
        }
    }
}

#[test]
fn an_mla_absorb_answers_its_formula() {
    if !backend_cuda::device::present() {
        eprintln!("skipping: no CUDA device on this machine");
        return;
    }
    answers_its_formula("mla_absorb_q", NOPE, RANK, false);
    answers_its_formula("mla_absorb_out", RANK, VALUE, true);
}
