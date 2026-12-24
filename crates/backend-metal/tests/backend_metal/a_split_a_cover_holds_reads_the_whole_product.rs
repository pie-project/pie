#![cfg(target_vendor = "apple")]

//! A projection whose two halves a latent attention reads through one fused
//! launch (`fused.mla_latents`: the split, and its first half's norm) lands
//! whole, as that launch reads it, where a split run on its own would have
//! its halves landed in its place: the answer is the host's.

use backend_metal::Lane;
use poem::star::{Program, Source};
use poem::{Platform, Request};

use super::a_scattered_pool_serves_the_same_logits::{fixture_from, load_with};
use super::the_served_logits_answer_the_cpu_oracle::floats;

const PROGRAM: &str = r#"
load("./lib/norm.poem", "rmsnorm")

def forward(s, inputs):
    x = s.embed(inputs.tokens())
    pair = ops.linear.matmul(x, s.pair)
    latent, tail = ops.gather.split_cols(pair, 512)
    x = ops.gather.concat_cols([rmsnorm(latent, s.norm, 1e-5), tail, x])
    output("logits", ops.linear.lm_head(ops.gather.rows(x, inputs.readout_rows()), s.head))

def model():
    return program(struct(
        embed = embed(64, 512),
        pair = weight([576, 512]),
        norm = weight([512]),
        head = linear(1088, 64),
    ), forward)
"#;

#[test]
fn a_split_a_cover_holds_reads_the_whole_product() {
    let _device = crate::device_alone();
    if !backend_metal::device::present() {
        return;
    }
    let trace = Program::open(
        &Source::files([
            ("split.poem", PROGRAM),
            (
                "lib/norm.poem",
                include_str!("../../../../models/lib/norm.poem"),
            ),
        ])
        .expect("a source"),
        "split.poem",
    )
    .and_then(|p| p.trace("split", Platform::Metal, &poem::star::Knobs::default()))
    .unwrap_or_else(|why| panic!("{why:#}"));
    let fixture = fixture_from(trace, "split");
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
