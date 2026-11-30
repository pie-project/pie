#![cfg(target_vendor = "apple")]

//! The load's walk takes the step set (CONTRACT-BC 24) shape by shape,
//! smallest first, and fires each at the rows and readout tiers its spans
//! hold: a step of any row count its set states, reading out any count of
//! its rows, meets only pipelines built before ready (the few-rows gemvs,
//! `dense_gemv_t_rows2/4/8`, included).

use engine_metal::serve::Seated;
use engine_metal::{Lane, Shell};

use super::a_scattered_pool_serves_the_same_logits::{
    Load, deployed_fixture, fixture_of, load_with, word,
};

#[test]
fn a_load_walks_every_readout_tier_its_set_states() {
    let _device = crate::device_alone();
    if !engine_metal::device::present() {
        eprintln!("skipping: no Metal device");
        return;
    }
    let fixture = fixture_of("qwen3-micro-text", None);
    let mut shell: Shell = load_with(&fixture, 256);
    let steps = shell.step_shapes();
    assert!(!steps.is_empty(), "the load states a step set");
    let most = steps
        .shapes
        .iter()
        .map(|shape| shape.readout_rows.hi)
        .max()
        .expect("a shape");
    shell.warm_pipelines_over(&steps).expect("the walk runs");
    shell.seal_pipelines().expect("the pipelines seal");
    shell.open(0).expect("a slot opens");
    // Every row count to 16 (each few-rows matmul and the bands past it),
    // every row read out.
    let top = most.min(16);
    for rows in 1..=top {
        let tokens: Vec<u32> = (0..rows).map(|at| (11 + at * 37) % 256).collect();
        let every: Vec<u32> = (0..rows).collect();
        shell
            .fire_seated(&[Seated {
                held: Some(0),
                readout: Some(&every),
                ..Seated::of(Lane {
                    slot: 0,
                    word: word(&fixture.trace, rows),
                    tokens: &tokens,
                })
            }])
            .unwrap_or_else(|why| {
                panic!("a prompt of {rows} rows reading out each is served: {why}")
            });
        assert_eq!(
            shell.take_unbuilt_pipelines(),
            0,
            "a prompt of {rows} rows reading out each met a pipeline the walk did not build"
        );
    }
}

#[test]
fn a_load_walks_the_quantized_mpp_row_band() {
    let _device = crate::device_alone();
    let Ok(device) = engine_metal::device::Context::bind() else {
        return;
    };
    if !kernels_metal::tuning::apple10(device.family()) {
        return;
    }
    let fixture = deployed_fixture("qwen35-tiny-u4g64-kv-bf16");
    let mut shell = Load {
        measure: engine::rates::Measuring::Skip,
        ..Load::default()
    }
    .boot(&fixture)
    .and_then(|mut shell| shell.raise_whole().map(|()| shell))
    .expect("the quantized shell loads");
    shell.warm_pipelines().expect("the walk runs");
    shell.seal_pipelines().expect("the pipelines seal");
    shell.open(0).expect("a slot opens");

    let tokens = [11; 20];
    let logits = shell
        .fire_seated(&[Seated {
            held: Some(0),
            ..Seated::of(Lane {
                slot: 0,
                word: word(&fixture.trace, 20),
                tokens: &tokens,
            })
        }])
        .expect("a 20-row quantized prompt is served after sealing");
    assert!(logits[0].iter().all(|value| value.is_finite()));
    assert_eq!(shell.take_unbuilt_pipelines(), 0);
}
