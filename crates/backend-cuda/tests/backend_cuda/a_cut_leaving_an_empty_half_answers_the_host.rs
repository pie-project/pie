//! A column cut leaving its right half empty (a latent rotating no dims,
//! split from the rotated part it has none of) answers on the device what
//! the host forward answers.

use std::collections::BTreeMap;
use std::path::PathBuf;

use crate::common::fnv;
use backend_cuda::{Boot, Knobs, Lane, Shell};
use poem::star::{Program, Source};
use poem::{Dtype, Platform, Request};
use poem_compiler::Budget;
use poem_ir::{Gather, Operation, Trace};

const CEILING: u32 = 256;
const VOCAB: usize = 64;
const PROMPT: [u32; 7] = [3, 41, 9, 27, 60, 14, 33];

struct Scratch(PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Each row cut after all its 64 columns, the empty right half left be.
fn trace() -> Trace {
    let entry = format!(
        r#"
def forward(s, inputs):
    x = s.embed(inputs.tokens())
    x, _ = ops.gather.split_cols(x, 64)
    x = ops.gather.rows(x, inputs.readout_rows())
    output("logits", ops.linear.lm_head(x, s.head))

def model():
    return program(struct(
    embed = embed({VOCAB}, 64),
    head = linear(64, {VOCAB}),
), forward)
"#
    );
    Program::open(&Source::files([("cut.poem", entry)]).unwrap(), "cut.poem")
        .unwrap_or_else(|e| panic!("{e:#}"))
        .trace("empty-cut", Platform::Cuda, &poem::star::Knobs::default())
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

/// The last row's logits: the device's, then the host's.
fn answers() -> (Vec<f32>, Vec<f32>) {
    let trace = trace();
    let cuts = (trace.nodes.iter())
        .filter(|n| matches!(&n.op, Operation::Gather(Gather::SplitCols { widths, .. }) if widths.last() == Some(&0)))
        .count();
    assert_eq!(cuts, 1, "one cut, its right half empty");
    let planes = planes(&trace);
    let dir = std::env::temp_dir().join(format!("pie-empty-cut-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("a scratch directory");
    let _scratch = Scratch(dir.clone());
    let ckpt = dir.join("cut.zt");
    let mut writer = ztensor::Writer::create(&ckpt).expect("a checkpoint writer");
    // The canonical form takes its tensors by name, in order.
    for (name, plane) in &planes {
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
            Budget::new(1, CEILING),
            128,
            1,
        )
    })
    .unwrap_or_else(|e| panic!("the cut loads: {e}"));
    shell.open(0).expect("slot 0 opens");
    let word = trace.facts.word(&Request::new(PROMPT.len() as u32, false));
    let device = shell
        .fire(&[Lane {
            slot: 0,
            word,
            tokens: &PROMPT,
        }])
        .expect("the prefill fires")
        .remove(0);

    let mut host = backend_cpu::Forward::new(trace, None, &|name, _| planes[name].clone())
        .expect("the host forward builds")
        .at_context(128, 16);
    let outs = host.step(&PROMPT, 0, word).expect("the host steps");
    let logits = outs.into_iter().find(|o| o.name == "logits");
    let backend_cpu::forward::Values::F32(v) = logits.expect("logits").values else {
        panic!("float logits")
    };
    (device, v[v.len() - VOCAB..].to_vec())
}

#[test]
fn a_cut_leaving_an_empty_half_answers_the_host() {
    if !crate::common::require_device() {
        return;
    }
    let (device, host) = answers();
    assert_eq!(device.len(), VOCAB);
    let spread = host.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    for (i, (d, h)) in device.iter().zip(&host).enumerate() {
        assert!((d - h).abs() <= 0.016 * spread, "logit {i}: {d} vs {h}");
    }
}
