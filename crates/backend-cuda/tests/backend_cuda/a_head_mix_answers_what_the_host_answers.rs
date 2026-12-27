//! A row whose attention-shaped heads are mixed both ways
//! (`linear.mix_heads`, its weight `[n, heads]` and then `[heads, n]`)
//! answers on the device what the host forward answers: the mixes' weights
//! are unlike under every transposition, and the row without them answers
//! otherwise.

use std::collections::BTreeMap;
use std::path::PathBuf;

use crate::common::fnv;
use backend_cuda::{Boot, Knobs, Lane, Shell};
use poem::star::{Program, Source};
use poem::{Dtype, Platform, Request};
use poem_compiler::Budget;
use poem_ir::{Linear, Operation, Trace};

const CEILING: u32 = 256;
const VOCAB: usize = 64;
const PROMPT: [u32; 7] = [3, 41, 9, 27, 60, 14, 33];

struct Scratch(PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// An attention's eight heads of 16, mixed to five and back, then each
/// through a projection of its own (the batched product beside the mix's),
/// or (`mixed` false) left be.
fn trace(mixed: bool) -> Trace {
    let mix = if mixed {
        "    x = ops.linear.einsum(\"mhd,nh->mnd\", x, s.down)\n    \
         x = ops.linear.einsum(\"mhd,hn->mnd\", x, s.up)\n    \
         x = ops.linear.einsum(\"mbk,bnk->mbn\", x, s.by_head)\n"
    } else {
        ""
    };
    let entry = format!(
        r#"
def forward(s, inputs):
    x = s.embed(inputs.tokens())
    plan = ops.attn.plan(inputs, 8, 8, 16)
    ops.attn.kv_append(x, x, s.kv)
    x = ops.attn.paged(x, plan, inputs.kv(s.kv), None, 16, 8, 0.25)
    x = ops.gather.reshape(x, [8, 16])
{mix}    x = ops.gather.rows(ops.gather.reshape(x, [128]), inputs.readout_rows())
    output("logits", ops.linear.lm_head(x, s.head))

def model():
    return program(struct(
    embed = embed({VOCAB}, 128),
    kv = state([tokens, 2, 8, 16]),
    down = weight([5, 8]),
    up = weight([5, 8]),
    by_head = weight([8, 16, 16]),
    head = linear(128, {VOCAB}),
), forward)
"#
    );
    Program::open(&Source::files([("mix.poem", entry)]).unwrap(), "mix.poem")
        .unwrap_or_else(|e| panic!("{e:#}"))
        .trace("head-mix", Platform::Cuda, &poem::star::Knobs::default())
        .unwrap_or_else(|e| panic!("{e:#}"))
}

/// Each row's heads projected through one of two banks by its lane's side,
/// a side's rows holding no other product.
fn sided() -> Trace {
    let entry = format!(
        r#"
def forward(s, inputs):
    switch("side", ["near", "far"])
    near = fact.switch("side", "near")
    x = ops.gather.reshape(s.embed(inputs.tokens()), [8, 16])
    by = lambda x, w: ops.linear.einsum("mbk,bnk->mbn", ops.linear.einsum("mhd,nh->mnd", x, s.mix), w)
    x = merge([by(x.on(near), s.near), by(x.on(~near), s.far)])
    x = ops.gather.rows(ops.gather.reshape(x, [128]), inputs.readout_rows())
    output("logits", ops.linear.lm_head(x, s.head))

def model():
    return program(struct(
    embed = embed({VOCAB}, 128),
    mix = weight([8, 8]),
    near = weight([8, 16, 16]),
    far = weight([8, 16, 16]),
    head = linear(128, {VOCAB}),
), forward)
"#
    );
    Program::open(&Source::files([("mix.poem", entry)]).unwrap(), "mix.poem")
        .unwrap_or_else(|e| panic!("{e:#}"))
        .trace("sided-heads", Platform::Cuda, &poem::star::Knobs::default())
        .unwrap_or_else(|e| panic!("{e:#}"))
}

/// `trace`'s planes, each within ±0.5 and held at bf16.
fn planes(trace: &Trace) -> BTreeMap<String, Vec<f32>> {
    (trace.params.iter())
        .map(|param| {
            assert_eq!(param.dtype, Dtype::Bf16, "{}", param.name);
            let mut seed = fnv(&param.name);
            let count = param.shape.iter().product::<u64>() as usize;
            let v = (0..count)
                .map(|_| {
                    seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                    let unit = ((seed >> 33) as f32 / (1u64 << 31) as f32) - 0.5;
                    f32::from_bits(unit.to_bits() & 0xffff_0000)
                })
                .collect();
            (param.name.to_string(), v)
        })
        .collect()
}

/// `trace` over `planes`, loaded for `slots` lanes, each open.
fn loaded(
    trace: &Trace,
    planes: &BTreeMap<String, Vec<f32>>,
    slots: u32,
    name: &str,
) -> (Shell, Scratch) {
    let dir = std::env::temp_dir().join(format!("pie-head-mix-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("a scratch directory");
    let scratch = Scratch(dir.clone());
    let ckpt = dir.join("mix.zt");
    let mut writer = ztensor::Writer::create(&ckpt).expect("a checkpoint writer");
    // The canonical form takes its tensors by name, in order.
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

    let mut shell = Shell::load(Boot {
        knobs: Knobs {
            profiles: Some(dir.clone()),
            // The prompt fires whole, whatever rows the estimate would pick.
            every_rung: Some(backend_cuda::EveryRung::To(128)),
            ..Default::default()
        },
        ..crate::common::boot(
            trace.clone(),
            &contract,
            &ckpt,
            Budget::new(slots, CEILING),
            128,
            slots,
        )
    })
    .unwrap_or_else(|e| panic!("the row loads: {e}"));
    for slot in 0..slots {
        shell.open(slot).expect("the slot opens");
    }
    (shell, scratch)
}

/// The host's logits of the prompt's last row.
fn host(trace: &Trace, planes: &BTreeMap<String, Vec<f32>>, word: u64) -> Vec<f32> {
    let mut host = backend_cpu::Forward::new(trace.clone(), None, &|name, _| planes[name].clone())
        .expect("the host forward builds")
        .at_context(128, 16);
    let outs = host.step(&PROMPT, 0, word).expect("the host steps");
    let logits = outs.into_iter().find(|o| o.name == "logits");
    let backend_cpu::forward::Values::F32(v) = logits.expect("logits").values else {
        panic!("float logits")
    };
    v[v.len() - VOCAB..].to_vec()
}

/// The last row's logits: the device's, then the host's.
fn answers(mixed: bool) -> (Vec<f32>, Vec<f32>) {
    let trace = trace(mixed);
    let mixes = (trace.nodes.iter())
        .filter(|n| matches!(n.op, Operation::Linear(Linear::MixHeads { .. })))
        .count();
    assert_eq!(mixes, if mixed { 2 } else { 0 });
    let planes = planes(&trace);
    let (mut shell, _scratch) = loaded(&trace, &planes, 1, &mixed.to_string());
    let word = trace.facts.word(&Request::new(PROMPT.len() as u32, false));
    let device = shell
        .fire(&[Lane {
            slot: 0,
            word,
            tokens: &PROMPT,
        }])
        .expect("the prefill fires")
        .remove(0);

    (device, host(&trace, &planes, word))
}

#[test]
fn a_head_mix_answers_what_the_host_answers() {
    if !crate::common::require_device() {
        return;
    }
    let (device, host) = answers(true);
    assert_eq!(device.len(), VOCAB);
    let spread = host.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    // Four bf16 roundings on either side, each within 2^-8.
    for (i, (d, h)) in device.iter().zip(&host).enumerate() {
        assert!((d - h).abs() <= 0.016 * spread, "logit {i}: {d} vs {h}");
    }
    let (plain, _) = answers(false);
    assert!(
        plain
            .iter()
            .zip(&host)
            .any(|(p, h)| (p - h).abs() > 0.2 * spread),
        "the mixes move the logits"
    );
}

/// Two lanes fired together, each side's rows a class of its own whose
/// region is the head products alone: the side behind answers from its own
/// rows, not the fire's first.
#[test]
fn a_side_s_head_products_keep_to_its_own_rows() {
    if !crate::common::require_device() {
        return;
    }
    let trace = sided();
    let planes = planes(&trace);
    let (mut shell, _scratch) = loaded(&trace, &planes, 2, "sided");
    let words = ["near", "far"].map(|side| {
        (trace.facts).word(&Request::new(PROMPT.len() as u32, false).switched("side", side))
    });
    let behind: Vec<u32> = PROMPT.iter().rev().copied().collect();
    let lanes = [
        Lane {
            slot: 0,
            word: words[0],
            tokens: &behind,
        },
        Lane {
            slot: 1,
            word: words[1],
            tokens: &PROMPT,
        },
    ];
    let flipped = [
        Lane {
            slot: 0,
            word: words[0],
            tokens: &PROMPT,
        },
        Lane {
            slot: 1,
            word: words[1],
            tokens: &behind,
        },
    ];
    let far = shell.fire(&lanes).expect("the two lanes fire").remove(1);
    let near = shell.fire(&flipped).expect("the two lanes fire").remove(0);
    for (side, device, word) in [("near", near, words[0]), ("far", far, words[1])] {
        let host = host(&trace, &planes, word);
        let spread = host.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        for (i, (d, h)) in device.iter().zip(&host).enumerate() {
            assert!(
                (d - h).abs() <= 0.016 * spread,
                "{side}, logit {i}: {d} vs {h}"
            );
        }
    }
}
