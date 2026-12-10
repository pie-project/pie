#![cfg(target_vendor = "apple")]

//! A quantized deployment's load builds every matmul point a fire of any
//! row count its rungs serve reaches: the walk visits only the rungs' tops
//! and the row bands, and the `kernel.qmm` route keys its points on more row
//! counts than those (the MPP tile's 24-row tier, its pipelined and split
//! forms, the tiled kernel's row tiles), so each projection's route is also
//! covered at every row count below the most the walk fired it at. A prompt
//! of each row count, and a few rows prefilled past a held prefix (a shared
//! prefix's continuation), meets only pipelines built before ready.

use backend_metal::serve::Seated;
use backend_metal::{Lane, Shell};
use poem_ir::{Dtype, Platform};

use super::a_scattered_pool_serves_the_same_logits::{Load, deployed_fixture_of, word};

const CONTEXT: u32 = 256;
/// Past the MPP tile's tiers (8 / 16 / 24 / 32 rows) and its split rows.
const MOST: u32 = 72;

#[test]
fn a_load_walks_every_quantized_row_count_it_serves() {
    let _device = crate::device_alone();
    if !backend_metal::device::present() {
        eprintln!("skipping: no Metal device");
        return;
    }
    // DeepSeek-V4.1-Flash's miniature, its first layer: u4g64 dense
    // projections and MXFP4 experts, as the release serves them.
    let model = "dsv41-flash-mini";
    let deploy = poem::star::Deploy {
        weights: vec![Dtype::U4g64.into(), Dtype::Mxfp4.into()],
        layers: Some(1),
        ..poem_compiler::catalog::one_rank(Dtype::Bf16, Dtype::Bf16)
    };
    let trace = poem_compiler::catalog::package_of(model)
        .expect("the model is listed")
        .trace(model, &deploy, model, Platform::Metal)
        .unwrap_or_else(|why| panic!("`{model}` traces one layer: {why:#}"));
    let fixture = deployed_fixture_of(trace, "dsv41-flash-mini-l1-u4g64-mxfp4");
    // Timing nothing: the route is the device profile's.
    let mut shell: Shell = Load {
        context: CONTEXT,
        measure: engine::rates::Measuring::Skip,
        ..Load::default()
    }
    .boot(&fixture)
    .and_then(|mut shell| shell.raise_whole().map(|()| shell))
    .unwrap_or_else(|why| panic!("the shell loads: {why}"));
    let steps = shell.step_shapes();
    shell.warm_pipelines_over(&steps).expect("the walk runs");
    shell.seal_pipelines().expect("the pipelines seal");
    shell.open(0).expect("a slot opens");

    let mut fire = |held: u32, rows: u32, what: &str| {
        let tokens: Vec<u32> = (0..rows).map(|at| (11 + (held + at) * 37) % 256).collect();
        let served = shell.fire_seated(&[Seated {
            held: Some(held),
            ..Seated::of(Lane {
                slot: 0,
                word: word(&fixture.trace, rows),
                tokens: &tokens,
            })
        }]);
        let unbuilt = shell.take_unbuilt_pipelines();
        if let Err(why) = served {
            panic!("{what} is served: {why}");
        }
        assert_eq!(unbuilt, 0, "{what} met a pipeline the walk did not build");
    };
    // A prompt of every row count.
    for rows in 1..=MOST {
        fire(0, rows, &format!("a prompt of {rows} rows"));
    }
    // A shared prefix's continuations: a few rows past a held prompt.
    for (prefix, rows) in [
        (8, 1),
        (8, 2),
        (9, 3),
        (16, 9),
        (24, 17),
        (40, 20),
        (64, 24),
    ] {
        fire(0, prefix, &format!("a prefix of {prefix} rows"));
        fire(
            prefix,
            rows,
            &format!("{rows} rows past a held prefix of {prefix}"),
        );
    }
}
