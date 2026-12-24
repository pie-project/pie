//! A weighted gather (`gather.embed` with a weight per tap, as a text
//! connector lays its registers) answers on the device what the host
//! forward answers: each row its table row times its weight. A tap past
//! the table the host refuses by name.

use std::collections::BTreeMap;
use std::path::PathBuf;

use crate::common::fnv;
use backend_cuda::{Boot, Knobs, Lane, Shell};
use poem::star::{Program, Source};
use poem::{Dtype, Platform, Request};
use poem_compiler::Budget;
use poem_ir::Trace;

const CEILING: u32 = 256;
const C: usize = 64;
const PROMPT: [u32; 7] = [3, 41, 9, 27, 60, 14, 33];

struct Scratch(PathBuf);

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn trace() -> Trace {
    let entry = format!(
        r#"
def forward(s, inputs):
    ids = inputs.tokens()
    w = ops.elemwise.scale(0.01, ids.cast(dtype.f32))
    y = ops.gather.embed_weighted(ids, w, s.table, 64)
    output("logits", ops.gather.rows(y, inputs.readout_rows()).cast(dtype.f32))

def model():
    return program(struct(
    table = weight([64, {C}]),
), forward)
"#
    );
    Program::open(
        &Source::files([("weighted.poem", entry)]).unwrap(),
        "weighted.poem",
    )
    .unwrap_or_else(|e| panic!("{e:#}"))
    .trace(
        "weighted-embed",
        Platform::Cuda,
        &poem::star::Knobs::default(),
    )
    .unwrap_or_else(|e| panic!("{e:#}"))
}

/// `trace`'s planes: a bf16 table within ±0.5.
fn planes(trace: &Trace) -> BTreeMap<String, Vec<f32>> {
    (trace.params.iter())
        .map(|param| {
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

/// The last row's gather: the device's, then the host's.
fn answers() -> (Vec<f32>, Vec<f32>) {
    let trace = trace();
    let planes = planes(&trace);
    let dir = std::env::temp_dir().join(format!("pie-weighted-embed-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("a scratch directory");
    let _scratch = Scratch(dir.clone());
    let ckpt = dir.join("weighted.zt");
    let mut writer = ztensor::Writer::create(&ckpt).expect("a checkpoint writer");
    // The canonical form takes its tensors by name, in order.
    for (name, plane) in &planes {
        let param = (trace.params.iter())
            .find(|p| p.name.as_str() == name)
            .expect("a plane's param");
        let (leaf, bytes): (_, Vec<u8>) = if param.dtype == Dtype::F32 {
            let bytes = plane.iter().flat_map(|v| v.to_le_bytes()).collect();
            (ztensor::Leaf::F32, bytes)
        } else {
            let bytes = (plane.iter())
                .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
                .collect();
            (ztensor::Leaf::BF16, bytes)
        };
        writer
            .add(name.as_str(), param.shape.clone(), leaf, &bytes)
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
    .unwrap_or_else(|e| panic!("the program loads: {e}"));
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
        panic!("float rows")
    };
    // and both the token's row times its weight
    let last = PROMPT[PROMPT.len() - 1] as usize;
    let weight = 0.01 * last as f32;
    let want: Vec<f32> = (planes["table"][last * C..(last + 1) * C].iter())
        .map(|&v| f32::from_bits((weight * v).to_bits() & 0xffff_0000))
        .collect();
    let host = v[v.len() - C..].to_vec();
    for (c, (h, w)) in host.iter().zip(&want).enumerate() {
        assert!(
            (h - w).abs() <= 1e-2 * w.abs().max(1e-3),
            "host channel {c}: {h} vs {w}"
        );
    }
    (device, host)
}

#[test]
fn a_weighted_gather_answers_the_host() {
    if !crate::common::require_device() {
        return;
    }
    let (device, host) = answers();
    assert_eq!(device.len(), C);
    for (c, (d, h)) in device.iter().zip(&host).enumerate() {
        assert!(d == h, "channel {c}: {d} vs {h}");
    }
}

#[test]
fn a_weighted_gather_s_tap_past_the_table_is_refused_by_name() {
    let trace = trace();
    let planes = planes(&trace);
    let word = trace.facts.word(&Request::new(2, false));
    let mut host = backend_cpu::Forward::new(trace, None, &|name, _| planes[name].clone())
        .expect("the host forward builds")
        .at_context(128, 16);
    let Err(why) = host.step(&[3, 70], 0, word) else {
        panic!("a tap past the table steps")
    };
    assert!(
        why.contains("id 70 at row 1, past the table's 64 rows"),
        "{why}"
    );
}
