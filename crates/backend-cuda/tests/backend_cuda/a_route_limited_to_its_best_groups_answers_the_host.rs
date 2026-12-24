//! A sigmoid route limited to its best groups of experts (each group scored
//! by its two best scores, the pick drawn from the best two of eight groups)
//! picks and weighs on the device what the host forward does, and not what
//! the same route unlimited picks.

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

/// Each row routed to four of sixteen experts by their sigmoid scores, the
/// pick limited to the experts of `groups` where given, the experts'
/// products weighed and summed.
fn trace(groups: &str) -> Trace {
    let entry = format!(
        r#"
def forward(s, inputs):
    x = s.embed(inputs.tokens())
    logits = s.router(x)
    rule = routing.sigmoid(renormalize = True, scaling = 2.5)
    routes, weights = ops.linear.moe_route(logits, 16, 4, rule, groups = {groups})
    x = ops.linear.weighted_sum(ops.linear.indexed_matmul(x, s.bank, routes, 4), weights)
    x = ops.gather.rows(x, inputs.readout_rows())
    output("logits", ops.linear.lm_head(x, s.head))

def model():
    return program(struct(
    embed = embed({VOCAB}, 64),
    router = linear(64, 16),
    bank = weight([16, 64, 64]),
    head = linear(64, {VOCAB}),
), forward)
"#
    );
    Program::open(
        &Source::files([("route.poem", entry)]).unwrap(),
        "route.poem",
    )
    .unwrap_or_else(|e| panic!("{e:#}"))
    .trace(
        "grouped-route",
        Platform::Cuda,
        &poem::star::Knobs::default(),
    )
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
fn answers(groups: &str) -> (Vec<f32>, Vec<f32>) {
    let trace = trace(groups);
    let limited = (trace.nodes.iter())
        .filter(|n| {
            matches!(
                n.op,
                Operation::Linear(Linear::MoeRoute {
                    groups: Some(_),
                    ..
                })
            )
        })
        .count();
    assert_eq!(
        limited,
        usize::from(groups != "None"),
        "the route states its groups"
    );
    let planes = planes(&trace);
    let dir = std::env::temp_dir().join(format!(
        "pie-grouped-route-{}-{}",
        groups.len(),
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("a scratch directory");
    let _scratch = Scratch(dir.clone());
    let ckpt = dir.join("route.zt");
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
    .unwrap_or_else(|e| panic!("the route loads: {e}"));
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
fn a_route_limited_to_its_best_groups_answers_the_host() {
    if !crate::common::require_device() {
        return;
    }
    let (device, host) = answers("(8, 2)");
    assert_eq!(device.len(), VOCAB);
    let spread = host.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    for (i, (d, h)) in device.iter().zip(&host).enumerate() {
        assert!((d - h).abs() <= 0.016 * spread, "logit {i}: {d} vs {h}");
    }
    let (_, unlimited) = answers("None");
    let apart = (host.iter().zip(&unlimited))
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    assert!(
        apart > 0.1 * spread,
        "the limit changes the pick: {apart} of {spread}"
    );
}
