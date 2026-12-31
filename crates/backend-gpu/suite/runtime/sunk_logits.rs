//! gpt-oss's own attention (`models/gpt_oss.poem`), a windowed layer and a
//! full one, held to the CPU engine's rows: biased products, YaRN's turn and
//! factor, and a learned sink a head, over one key, over prompts longer than
//! the window brought in parts, and over steps of two lanes round its ring.

use std::path::Path;

use backend_cpu::Forward;
use backend_cpu::forward::Values;
use poem::star::{Program, Source};
use poem_compiler::testing;

use crate::backend::{Lane, Seated};
use crate::model_logits::{CONTEXT, Fixture, PAGE, fixture_in, load_on, seeded_bf16, word};

const ENTRY: &str = r#"
load("./gpt_oss.poem", "attention", "config")
load("./lib/elemwise.poem", "residual_add")
load("./lib/nn.poem", "rmsnorm")

def model():
    c = config(size = "20b", layers = 2, hidden = 256, q_heads = 16, kv_heads = 2, window = 32, vocab = 2048)
    s = struct(
        embed = embed(c.vocab, c.hidden),
        norms = [rmsnorm(c.hidden, eps = c.norm_eps) for _ in range(2)],
        layers = [attention(c, windowed) for windowed in [True, False]],
        final_norm = rmsnorm(c.hidden, eps = c.norm_eps),
        head = linear(c.hidden, c.vocab),
    )

    def forward(s, inputs):
        positions = inputs.positions()
        y = s.embed(inputs.tokens())
        for norm, layer in zip(s.norms, s.layers):
            y = residual_add(layer(norm(y), inputs, positions), y)
        output("logits", ops.linear.lm_head(s.final_norm(y).read(), s.head))

    return program(s, forward)
"#;

fn program() -> Program {
    let models = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models");
    let mut files = poem::star::shared_files(&models).expect("the shared files are read");
    let family = std::fs::read_to_string(models.join("gpt_oss.poem")).expect("the family is read");
    files.push(("gpt_oss.poem".into(), family));
    files.push(("sunk.poem".into(), ENTRY.into()));
    let source = Source::files(files).expect("the files are held");
    Program::open(&source, "sunk.poem").unwrap_or_else(|why| panic!("the entry opens: {why:#}"))
}

/// The plane `name`'s values, each one a bf16 holds.
fn weights(name: &str, count: usize) -> Vec<f32> {
    // (a norm's near one, the rest so sized that the sinks, the biases and
    // the turn's factor each move a row by a tenth or more)
    let (add, by) = match name.rsplit('.').next() {
        _ if name.contains("norm") => (1.0, 1.0),
        Some("sinks") => (0.0, 100.0),
        Some("bias") => (0.0, 4.0),
        _ if name.ends_with(".q.w") || name.ends_with(".k.w") => (0.0, 5.0),
        _ if name.contains("layers") => (0.0, 8.0),
        _ => (0.0, 1.0),
    };
    let mut values: Vec<f32> = (seeded_bf16(name, count).iter())
        .map(|v| f32::from_bits((add + v * by).to_bits() & 0xffff_0000))
        .collect();
    if name.ends_with("embed") {
        // (the first lane's first token)
        values[11 * (count / 2048) + 5] = 16.0;
    }
    values
}

fn of_weights(fixture: Fixture) -> Fixture {
    let container = fixture.container.with_extension("sized.zt");
    let mut writer = ztensor::Writer::create(&container).expect("the fixture writes");
    let mut planes: Vec<_> = fixture.trace.params.iter().collect();
    planes.sort_by(|a, b| a.name.cmp(&b.name));
    for plane in planes {
        let shape = poem::Weight::of_plane(plane).shape;
        let values = weights(&plane.name, shape.iter().product::<u64>() as usize);
        let (leaf, bytes): (_, Vec<u8>) = match plane.dtype {
            poem::Dtype::Bf16 => (
                ztensor::Leaf::BF16,
                (values.iter())
                    .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
                    .collect(),
            ),
            poem::Dtype::F32 => (
                ztensor::Leaf::F32,
                values.iter().flat_map(|v| v.to_le_bytes()).collect(),
            ),
            other => panic!("`{}` is {other:?}", plane.name),
        };
        writer
            .add(plane.name.clone(), shape, leaf, &bytes)
            .expect("a plane lands");
    }
    writer.finish().expect("the fixture lands");
    Fixture {
        container,
        ..fixture
    }
}

#[test]
fn a_sunk_windowed_yarn_attention_answers_as_the_cpu_does() {
    let fixture = of_weights(fixture_in(Some(&program()), "sunk", None, ""));
    let trace = &fixture.trace;
    let device = crate::gpu::fires_stated(crate::gpu::device_boot());
    let (residency, runahead) = (Default::default(), engine::runahead::Runahead::F1);
    let Some(mut shell) = load_on(&fixture, PAGE, CONTEXT, &device, residency, runahead) else {
        return;
    };
    let mut hosts = [0, 1].map(|slot| {
        shell.open(slot).expect("the slot opens");
        let host = Forward::new(trace.clone(), None, &weights).expect("the host builds");
        (host.at_context(CONTEXT, PAGE), 0u32)
    });
    // (lane, rows): one token alone, prompts past the window in parts, steps
    // of both lanes, a prompt beside a step.
    let step = vec![(0, 1), (1, 1)];
    let mut fires = vec![vec![(0, 1)], vec![(0, 39)], vec![(1, 20)]];
    fires.extend([
        step.clone(),
        step.clone(),
        vec![(0, 1), (1, 30)],
        step.clone(),
        step,
    ]);
    for (at, fire) in fires.iter().enumerate() {
        let tokens: Vec<Vec<u32>> = (fire.iter())
            .map(|&(slot, rows)| {
                let from = hosts[slot].1;
                let token = |t: u32| (t * 37 + 11 + slot as u32 * 101) % 2000;
                (from..from + rows).map(token).collect()
            })
            .collect();
        let seated: Vec<Seated<'_>> = (fire.iter().zip(&tokens))
            .map(|(&(slot, rows), tokens)| Seated {
                held: Some(hosts[slot].1),
                ..Seated::of(Lane {
                    slot: slot as u32,
                    word: word(trace, rows),
                    tokens,
                })
            })
            .collect();
        let got = shell.fire_seated(&seated).expect("the fire lands");
        for ((&(slot, rows), tokens), got) in fire.iter().zip(&tokens).zip(&got) {
            let (host, held) = &mut hosts[slot];
            let outs = host
                .step(tokens, *held, word(trace, rows))
                .expect("the host steps");
            *held += rows;
            let logits = outs.iter().find(|out| out.name == "logits");
            let Some(Values::F32(want)) = logits.map(|out| &out.values) else {
                panic!("the host reads out no logits");
            };
            let top = want.iter().fold(0.0f32, |top, v| top.max(v.abs()));
            let off = testing::worst(got, want) / top;
            assert!(
                off < 0.03,
                "fire {at}, lane {slot}: {off} of the largest logit off"
            );
        }
    }
}
