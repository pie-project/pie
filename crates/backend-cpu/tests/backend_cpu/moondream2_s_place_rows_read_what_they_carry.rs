//! Moondream 2 writes a place back into its decoder as the release does
//! (`_prefill_prompt`, moondream.py:291-301): a row whose token is the
//! coordinate's (5) is the region model's encoding of its coordinate, and
//! one whose token is the size's (6) that of its width and height, not
//! the table's row; any other row is the table's, whatever it carries.
//! A prompt asking for no place reads out under either reading alike.
//!
//! The tests' miniature runs one step on the host over weights drawn here.

use backend_cpu::Forward;
use backend_cpu::forward::{Output, StreamLane, StreamStep, Values};
use poem::Platform;
use poem::star::Knobs;
use poem_ir::{Request, Trace};

const COORD: u32 = 5;
const SIZE: u32 = 6;

fn plane(salt: u64) -> impl Fn(&str, usize) -> Vec<f32> {
    move |name: &str, count: usize| {
        let table = u64::from(name.starts_with("embed"));
        let mut seed = name.bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| {
            (h ^ u64::from(b)).wrapping_mul(0x100_0000_01b3)
        }) ^ (salt * table);
        (0..count)
            .map(|_| {
                seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                let unit = ((seed >> 33) as f32 / (1u64 << 31) as f32) - 0.5;
                if name.contains("ln.") {
                    1.0 + 0.5 * unit
                } else {
                    0.5 * unit
                }
            })
            .collect()
    }
}

fn trace() -> Trace {
    let source = poem_compiler::testing::sized_source("moondream2.poem")
        .expect("the tests hold a Moondream 2 miniature");
    let knobs = Knobs {
        parts: Some(["region".to_string()].into()),
        ..Knobs::default()
    };
    poem_compiler::catalog::open_spelled(&source, "moondream2(size=mini)")
        .unwrap_or_else(|why| panic!("{}", why.0))
        .trace("moondream2_mini", Platform::Cuda, &knobs)
        .expect("the Moondream 2 miniature traces")
}

/// The last row's outputs of one step over `tokens`, each row carrying
/// `spatial`'s pair, under the reading `places`: its logits and, where it
/// reads them, its coordinate's bins.
fn last(
    trace: &Trace,
    salt: u64,
    places: &str,
    tokens: &[u32],
    spatial: &[[f32; 2]],
) -> (Vec<f32>, Option<Vec<f32>>) {
    let n = tokens.len();
    let mut fwd = Forward::new(trace.clone(), None, &plane(salt)).expect("the forward builds");
    let word = (trace.facts).word(&Request::new(n as u32, false).switched("places", places));
    let mut inputs = Vec::new();
    if places == "spatial" {
        inputs.push(("spatial", spatial.iter().flatten().copied().collect()));
    }
    let positions: Vec<i32> = (0..n as i32).collect();
    let outs = fwd
        .stream_served(
            &StreamStep {
                lanes: vec![StreamLane {
                    word,
                    rows: n,
                    clip: None,
                }],
                inputs,
                tokens: tokens.to_vec(),
            },
            &[n as i32 - 1],
            &positions,
        )
        .unwrap_or_else(|why| panic!("the step runs: {why}"));
    let read = |name: &str| {
        outs.iter().find(|o| o.name == name).map(|o| match o {
            Output {
                values: Values::F32(v),
                ..
            } => v.clone(),
            other => panic!("`{name}` reads out f32: {other:?}"),
        })
    };
    (
        read("logits").expect("the step reads out logits"),
        read("coord"),
    )
}

#[test]
fn moondream2_s_place_rows_read_what_they_carry() {
    let trace = trace();
    let plain = [9u32, 17, 40];
    let none = [[0.0; 2]; 3];
    let (logits, coord) = last(&trace, 0, "spatial", &plain, &none);
    assert!(coord.is_some(), "the spatial reading reads out its bins");
    assert!(
        logits == last(&trace, 0, "none", &plain, &none).0,
        "a prompt of no place reads out alike under either reading"
    );
    let moved = [[0.25, 0.5], [0.75, 0.1], [0.5, 0.9]];
    assert!(
        logits == last(&trace, 0, "spatial", &plain, &moved).0,
        "a row of the table's token reads nothing of what it carries"
    );

    let at = |x: f32| [[0.0; 2], [x, 0.0], [0.0; 2]];
    let placed = [9u32, COORD, 40];
    let (a, _) = last(&trace, 0, "spatial", &placed, &at(0.25));
    assert!(
        a != last(&trace, 0, "spatial", &placed, &at(0.75)).0,
        "a coordinate's row reads its coordinate"
    );
    let alone = |salt, x| last(&trace, salt, "spatial", &[COORD], &[[x, 0.3]]).0;
    assert!(
        alone(0, 0.25) == alone(7, 0.25),
        "a coordinate's row is its encoding, not the table's row"
    );
    assert!(
        alone(0, 0.25) != alone(0, 0.5),
        "and that of its coordinate"
    );

    let sized = |w: f32, h: f32| last(&trace, 3, "spatial", &[SIZE], &[[w, h]]).0;
    assert!(
        sized(0.2, 0.4) == last(&trace, 9, "spatial", &[SIZE], &[[0.2, 0.4]]).0,
        "a size's row is its encoding, not the table's row"
    );
    assert!(
        sized(0.2, 0.4) != sized(0.2, 0.6) && sized(0.2, 0.4) != sized(0.3, 0.4),
        "and that of its width and its height"
    );
}
