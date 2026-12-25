#![cfg(target_vendor = "apple")]

//! The fused norms of bf16 rows read weight planes held in F32 at that
//! element: a model that holds its norms so answers as the host does.

use backend_metal::Lane;
use poem::star::{Program, Source};
use poem::{Platform, Request};

use super::a_scattered_pool_serves_the_same_logits::{fixture_from, load_with};
use super::the_served_logits_answer_the_cpu_oracle::floats;

const PROGRAM: &str = r#"
load("./lib/norm.poem", "layernorm", "rmsnorm", "rmsnorm_grouped_plus_one", "rmsnorm_per_head", "standardize")

def forward(s, inputs):
    x = standardize(s.embed(inputs.tokens()), s.bias, s.scale)
    x = ops.linear.matmul(layernorm(x, s.w, s.b, 1e-5), s.a)
    x = rmsnorm_per_head(ops.linear.matmul(rmsnorm(x, s.r, 1e-5), s.a), s.h, 64, 1e-5)
    y = ops.elemwise.add(x, ops.linear.matmul(x, s.a))
    x = ops.linear.matmul(rmsnorm_grouped_plus_one(y, s.g, 128, 1e-5), s.a)
    output("logits", ops.linear.lm_head(ops.gather.rows(ops.elemwise.add(x, y), inputs.readout_rows()), s.head))

def model():
    row = lambda: weight([512], dtype.f32)
    return program(struct(
        embed = embed(64, 512),
        bias = row(),
        scale = row(),
        w = row(),
        b = row(),
        r = row(),
        g = row(),
        h = weight([64], dtype.f32),
        a = weight([512, 512]),
        head = linear(512, 64),
    ), forward)
"#;

#[test]
fn a_norm_reads_the_f32_planes_a_model_holds() {
    let _device = crate::device_alone();
    if !backend_metal::device::present() {
        return;
    }
    let trace = Program::open(
        &Source::files([
            ("norms.poem", PROGRAM),
            (
                "lib/norm.poem",
                include_str!("../../../../models/lib/norm.poem"),
            ),
        ])
        .expect("a source"),
        "norms.poem",
    )
    .and_then(|p| {
        p.trace(
            "standardize",
            Platform::Metal,
            &poem::star::Knobs::default(),
        )
    })
    .unwrap_or_else(|why| panic!("{why:#}"));
    let fixture = fixture_from(trace, "norms");
    let word = fixture.trace.facts.word(&Request::new(100, false));
    let tokens: Vec<u32> = (0..100).map(|at| (11 + at * 37) % 64).collect();

    let mut shell = load_with(&fixture, 256);
    shell.open(0).expect("the slot opens");
    let served = shell
        .fire(&[Lane {
            slot: 0,
            word,
            tokens: &tokens,
        }])
        .expect("the prompt fires")
        .remove(0);

    let planes = floats(&fixture.trace);
    let mut host =
        backend_cpu::Forward::new(fixture.trace.clone(), None, &|name, _| planes[name].clone())
            .expect("the host reads every op")
            .at_context(256, 16);
    let outs = host.step(&tokens, 0, word).expect("the host steps");
    let logits = outs.into_iter().find(|o| o.name == "logits");
    let backend_cpu::forward::Values::F32(all) = logits.expect("logits").values else {
        panic!("float logits");
    };
    let host = &all[all.len() - served.len()..];
    let spread = host.iter().fold(0.0f32, |m, v| m.max(v.abs()));
    for (at, (have, want)) in served.iter().zip(host).enumerate() {
        assert!(
            (have - want).abs() <= 0.02 * spread,
            "logit {at}: {have}, not {want}"
        );
    }
}
