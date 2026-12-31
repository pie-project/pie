#![cfg(target_vendor = "apple")]

//! A model whose routed block FP8 banks end part way through a tile, along
//! their rows and across them, loads as it is stored and answers as the host
//! does over the values its codes and factors hold.

use std::collections::BTreeMap;

use backend_metal::Lane;
use checkpoint::codec::fp8::fp8_e4m3_to_f32;
use poem::star::{Knobs, Program, Source};
use poem::{Dtype, Platform, Precision, Request};

use super::a_scattered_pool_serves_the_same_logits::{fixture_from, load_with, seeded};
use super::common::bf16_round;
use super::the_served_logits_answer_the_cpu_oracle::floats;

// A tile and a half, and two and a half.
const PROGRAM: &str = r#"
def forward(s, inputs):
    x = s.embed(inputs.tokens())
    routes, weights = ops.linear.moe_route(ops.linear.matmul_f32(x, s.router), 4, 2, routing.softmax())
    y = ops.elemwise.silu(ops.linear.indexed_matmul(x, s.up, routes, 2))
    y = ops.linear.weighted_sum(ops.linear.indexed_matmul(y, s.down, routes, 2), weights)
    output("logits", ops.linear.lm_head(ops.elemwise.add(x, y).read(), s.head))

def model():
    return program(struct(
        embed = embed(64, 192),
        router = linear(192, 4),
        up = expert_bank(4, 320, 192),
        down = expert_bank(4, 192, 320),
        head = linear(192, 64),
    ), forward)
"#;

const BANKS: [&str; 2] = ["up", "down"];

#[test]
fn a_block_fp8_bank_ending_within_a_tile_answers_the_host() {
    let _device = crate::device_alone();
    if !backend_metal::device::present() {
        return;
    }
    let source = Source::files([("m.poem", PROGRAM)]).expect("a source");
    let program = Program::open(&source, "m.poem").unwrap_or_else(|why| panic!("{why:#}"));
    let trace = |stored: Dtype| {
        let knobs = Knobs {
            precisions: BANKS
                .map(|bank| (bank.to_string(), Precision::of(stored)))
                .into(),
            ..Knobs::default()
        };
        (program.trace("m", Platform::Metal, &knobs)).unwrap_or_else(|why| panic!("{why:#}"))
    };
    let fixture = fixture_from(trace(Dtype::E4m3tile128), "tiles");
    let shape = |name: &str| {
        let param = fixture.trace.params.iter().find(|p| p.name == name);
        param.unwrap_or_else(|| panic!("no `{name}`")).shape.clone()
    };
    assert_eq!(shape(&format!("up{}", poem_ir::SCALES)), [4, 3, 2]);
    assert_eq!(shape(&format!("down{}", poem_ir::SCALES)), [4, 2, 3]);

    // The values the container holds, each bank's its codes by their tiles'
    // factors.
    let mut planes = floats(&fixture.trace);
    let codes: BTreeMap<String, Vec<u8>> = (seeded(&fixture.trace).into_iter())
        .filter(|(_, _, leaf, _)| *leaf == ztensor::Leaf::E4M3)
        .map(|(name, _, _, bytes)| (name, bytes))
        .collect();
    for bank in BANKS {
        let [_, rows, columns] = shape(bank)[..] else {
            panic!("a bank of three axes");
        };
        let (rows, columns) = (rows as usize, columns as usize);
        let (down, across) = (rows.div_ceil(128), columns.div_ceil(128));
        let factors = planes[&format!("{bank}{}", poem_ir::SCALES)].clone();
        let held = codes[bank].iter().enumerate().map(|(at, &code)| {
            let (row, column) = (at / columns, at % columns);
            let (expert, row) = (row / rows, row % rows);
            let tile = (expert * down + row / 128) * across + column / 128;
            bf16_round(fp8_e4m3_to_f32(code) * factors[tile])
        });
        let held = held.collect();
        planes.insert(bank.to_string(), held);
    }
    let wide = trace(Dtype::Bf16);
    let mut shell = load_with(&fixture, 256);
    // (a decode's few routes, and enough for the sorted tiles)
    for rows in [1u32, 9, 150] {
        let word = fixture.trace.facts.word(&Request::new(rows, false));
        let tokens: Vec<u32> = (0..rows).map(|at| (11 + at * 37) % 64).collect();
        shell.open(0).expect("the slot opens");
        let served = shell
            .fire(&[Lane {
                slot: 0,
                word,
                tokens: &tokens,
            }])
            .expect("the prompt fires")
            .remove(0);
        let mut host =
            backend_cpu::Forward::new(wide.clone(), None, &|name, _| planes[name].clone())
                .expect("the host reads every op")
                .at_context(256, 16);
        let word = wide.facts.word(&Request::new(rows, false));
        let outs = host.step(&tokens, 0, word).expect("the host steps");
        let logits = outs.into_iter().find(|out| out.name == "logits");
        let backend_cpu::forward::Values::F32(all) = logits.expect("logits").values else {
            panic!("float logits");
        };
        let host = &all[all.len() - served.len()..];
        let spread = host.iter().fold(0.0f32, |most, v| most.max(v.abs()));
        for (at, (have, want)) in served.iter().zip(host).enumerate() {
            assert!(
                (have - want).abs() <= 0.02 * spread,
                "{rows} rows, logit {at}: {have}, not {want}"
            );
        }
    }
}
