//! A number beside a per-channel weight (Snake's `x / (alpha + 1e-9)`)
//! answers on the device what the host forward answers: the sum keeps the
//! weight's `[C]` shape, so each row divides by it channel for channel,
//! not row for row as a `[C, 1]` column read past its `C` values (off by
//! thousands, then NaN).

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
    x = ops.gather.rows(s.embed(inputs.tokens()), inputs.readout_rows()).cast(dtype.f32)
    output("logits", x / (s.alpha + 1e-9))

def model():
    return program(struct(
    embed = embed(64, {C}),
    alpha = weight([{C}], dtype.f32),
), forward)
"#
    );
    Program::open(
        &Source::files([("snake.poem", entry)]).unwrap(),
        "snake.poem",
    )
    .unwrap_or_else(|e| panic!("{e:#}"))
    .trace("snake-alpha", Platform::Cuda, &poem::star::Knobs::default())
    .unwrap_or_else(|e| panic!("{e:#}"))
}

/// `trace`'s planes: a bf16 table within ±0.5, and each channel's f32
/// `alpha` its own, within [0.25, 1.25].
fn planes(trace: &Trace) -> BTreeMap<String, Vec<f32>> {
    (trace.params.iter())
        .map(|param| {
            let mut seed = fnv(&param.name);
            let count = param.shape.iter().product::<u64>() as usize;
            let v = (0..count)
                .map(|_| {
                    seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                    let unit = ((seed >> 33) as f32 / (1u64 << 31) as f32) - 0.5;
                    if param.name.as_str() == "alpha" {
                        unit + 0.75
                    } else {
                        f32::from_bits(unit.to_bits() & 0xffff_0000)
                    }
                })
                .collect();
            (param.name.to_string(), v)
        })
        .collect()
}

/// The last row's quotient: the device's, then the host's.
fn answers() -> (Vec<f32>, Vec<f32>) {
    let trace = trace();
    let planes = planes(&trace);
    let dir = std::env::temp_dir().join(format!("pie-snake-alpha-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("a scratch directory");
    let _scratch = Scratch(dir.clone());
    let ckpt = dir.join("snake.zt");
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
    // and both what the release computes, channel for channel
    let (embed, alpha) = (&planes["embed"], &planes["alpha"]);
    let last = PROMPT[PROMPT.len() - 1] as usize;
    let want: Vec<f32> = (0..C)
        .map(|c| embed[last * C + c] / (alpha[c] + 1e-9))
        .collect();
    let host = v[v.len() - C..].to_vec();
    for (c, (h, w)) in host.iter().zip(&want).enumerate() {
        assert!(
            (h - w).abs() <= 1e-6 * w.abs().max(1.0),
            "host channel {c}: {h} vs {w}"
        );
    }
    (device, host)
}

#[test]
fn a_scalar_beside_a_channel_weight_answers_the_host() {
    if !crate::common::require_device() {
        return;
    }
    let (device, host) = answers();
    assert_eq!(device.len(), C);
    for (c, (d, h)) in device.iter().zip(&host).enumerate() {
        assert!(
            (d - h).abs() <= 1e-5 * h.abs().max(1.0),
            "channel {c}: {d} vs {h}"
        );
    }
}
