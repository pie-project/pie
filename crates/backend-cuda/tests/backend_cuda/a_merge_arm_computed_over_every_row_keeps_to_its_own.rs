//! A merge's arm computed over every row of the fire and restricted only as
//! it joins writes its own rows and no other arm's: two lanes fired
//! together, one of each arm, each answer on the device what the host
//! answers of it alone.

use std::collections::BTreeMap;
use std::path::PathBuf;

use crate::common::fnv;
use backend_cuda::{Boot, Lane, Shell};
use poem::star::{Program, Source};
use poem::{Dtype, Platform, Request};
use poem_compiler::Budget;
use poem_ir::Trace;

const VOCAB: usize = 64;
const PROMPT: [u32; 5] = [3, 41, 9, 27, 60];

struct Scratch(PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Each row doubled over every row, then kept on the `kept` lanes and
/// zeroed, again over every row, on the others.
fn trace() -> Trace {
    let entry = format!(
        r#"
def forward(s, inputs):
    switch("side", ["kept", "zeroed"])
    kept = fact.switch("side", "kept")
    x = s.embed(inputs.tokens())
    doubled = ops.elemwise.scale(2.0, x)
    x = merge([doubled.on(kept), ops.elemwise.scale(0.0, doubled).on(~kept)])
    output("logits", ops.linear.lm_head(ops.gather.rows(x, inputs.readout_rows()), s.head))

def model():
    return program(struct(
    embed = embed({VOCAB}, 128),
    head = linear(128, {VOCAB}),
), forward)
"#
    );
    Program::open(
        &Source::files([("merge.poem", entry)]).unwrap(),
        "merge.poem",
    )
    .unwrap_or_else(|e| panic!("{e:#}"))
    .trace("merge-arms", Platform::Cuda, &poem::star::Knobs::default())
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

#[test]
fn a_merge_arm_computed_over_every_row_keeps_to_its_own() {
    if !crate::common::require_device() {
        return;
    }
    let trace = trace();
    let planes = planes(&trace);
    let dir = std::env::temp_dir().join(format!("pie-merge-arms-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("a scratch directory");
    let _scratch = Scratch(dir.clone());
    let ckpt = dir.join("merge.zt");
    let mut writer = ztensor::Writer::create(&ckpt).expect("a checkpoint writer");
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
        ..crate::common::boot(trace.clone(), &contract, &ckpt, Budget::new(2, 256), 128, 2)
    })
    .unwrap_or_else(|e| panic!("the merge loads: {e}"));
    shell.open(0).expect("slot 0 opens");
    shell.open(1).expect("slot 1 opens");
    let word = |side: &str| {
        trace
            .facts
            .word(&Request::new(PROMPT.len() as u32, false).switched("side", side))
    };
    let device = shell
        .fire(&[
            Lane {
                slot: 0,
                word: word("kept"),
                tokens: &PROMPT,
            },
            Lane {
                slot: 1,
                word: word("zeroed"),
                tokens: &PROMPT,
            },
        ])
        .expect("the two lanes fire");

    for (lane, side) in ["kept", "zeroed"].into_iter().enumerate() {
        let mut host =
            backend_cpu::Forward::new(trace.clone(), None, &|name, _| planes[name].clone())
                .expect("the host forward builds")
                .at_context(128, 16);
        let outs = host.step(&PROMPT, 0, word(side)).expect("the host steps");
        let backend_cpu::forward::Values::F32(v) = outs
            .into_iter()
            .find(|o| o.name == "logits")
            .expect("logits")
            .values
        else {
            panic!("float logits")
        };
        let host = &v[v.len() - VOCAB..];
        let spread = host.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        assert_eq!(spread > 0.0, side == "kept", "{side}: the host's logits");
        for (i, (d, h)) in device[lane].iter().zip(host).enumerate() {
            assert!(
                (d - h).abs() <= 0.016 * spread.max(1e-3),
                "{side} lane, logit {i}: the device answers {d}, the host {h}"
            );
        }
    }
}
