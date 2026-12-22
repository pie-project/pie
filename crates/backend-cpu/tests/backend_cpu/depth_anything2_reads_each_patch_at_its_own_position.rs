//! Depth Anything V2 reads each patch at its own position: its backbone's
//! table, learned over one square grid, resized bicubically to the
//! picture's patch grid as the release interpolates it. At the table's own
//! grid each patch reads the table's own row; at another, a non-square one
//! among them, each reads the table resized to that grid at its own row and
//! column, never the table's rows in patch order.
//!
//! The miniature runs its patch reading on the host with every weight zero
//! but the table, so a patch's row is its position alone.

use crate::common::bf16;
use backend_cpu::Forward;
use backend_cpu::forward::{Output, StreamLane, StreamStep, Values};
use poem::star::Knobs;
use poem::{Dtype, Platform};
use poem_ir::{Request, Trace};

/// The miniature's width, patch and table side (its sizes, the tests' own).
const HIDDEN: usize = 64;
const PATCH: usize = 2;
const SIDE: usize = 4;

fn trace() -> Trace {
    let source = poem_compiler::testing::sized_source("depth_anything2.poem")
        .expect("the tests hold a Depth Anything V2 miniature");
    let program = poem_compiler::catalog::open_spelled(&source, "depth_anything2(size=mini)")
        .expect("the miniature's entry opens");
    let knobs = Knobs {
        compute: Some(Dtype::Bf16),
        ..Default::default()
    };
    program
        .trace("depth_anything2_mini", Platform::Cuda, &knobs)
        .expect("the miniature traces")
}

/// The table, `[1 + SIDE², HIDDEN]`, the class token's row first: each
/// value exact in bf16 and its own.
fn table() -> Vec<f32> {
    (0..(1 + SIDE * SIDE) * HIDDEN)
        .map(|k| ((k * 37) % 251) as f32 / 8.0 - 15.0)
        .collect()
}

/// The patch rows the reading makes of a `gh x gw` patch grid's picture.
fn patches(trace: &Trace, gh: usize, gw: usize) -> Vec<f32> {
    let plane = |name: &str, count: usize| -> Vec<f32> {
        if name.ends_with("pos_embed") {
            table()
        } else {
            vec![0.0; count]
        }
    };
    let rows = gh * gw;
    let word = trace
        .facts
        .word(&Request::new(rows as u32, false).switched("reading", "patch"));
    let step = StreamStep {
        lanes: vec![StreamLane {
            word,
            rows,
            clip: Some([1, (gh * PATCH) as u32, (gw * PATCH) as u32]),
        }],
        inputs: vec![("pixels", vec![0.0; rows * PATCH * PATCH * 3])],
        tokens: Vec::new(),
    };
    let mut forward = Forward::new(trace.clone(), None, &plane).expect("the miniature loads");
    let outs = forward.stream(&step).expect("the patch reading runs");
    match outs.iter().find(|o| o.name == "patches") {
        Some(Output {
            values: Values::F32(v),
            rows: got,
            width,
            ..
        }) => {
            assert_eq!((*got, *width), (rows, HIDDEN));
            v.clone()
        }
        _ => panic!("the patch reading reads out no patches"),
    }
}

/// The table's patch rows resized to `gh x gw` as torch's
/// `interpolate(mode="bicubic", align_corners=False)` resizes them, a row
/// a patch, rounded to bf16.
fn release(gh: usize, gw: usize) -> Vec<f32> {
    let t = table();
    let planes: Vec<f32> = (0..HIDDEN)
        .flat_map(|c| (0..SIDE * SIDE).map(move |p| (c, p)))
        .map(|(c, p)| t[(1 + p) * HIDDEN + c])
        .collect();
    let resized = checkpoint::bicubic::resize(&planes, HIDDEN, [SIDE, SIDE], [gh, gw]);
    (0..gh * gw)
        .flat_map(|p| (0..HIDDEN).map(move |c| (p, c)))
        .map(|(p, c)| bf16(resized[c * gh * gw + p]))
        .collect()
}

#[test]
fn depth_anything2_reads_each_patch_at_its_own_position() {
    let trace = trace();
    // the table's own grid: each patch its own row, exactly
    let own: Vec<f32> = table()[HIDDEN..].to_vec();
    assert_eq!(patches(&trace, SIDE, SIDE), own, "the table's own grid");
    // a non-square grid, fewer patches than the table holds, and a wider one
    for (gh, gw) in [(2, 5), (4, 8)] {
        let (got, want) = (patches(&trace, gh, gw), release(gh, gw));
        let worst = (got.iter().zip(&want))
            .map(|(a, b)| (a - b).abs() / b.abs().max(1.0))
            .fold(0f32, f32::max);
        assert!(
            worst <= 1.0 / 128.0,
            "{gh} x {gw}: a patch {worst} from its row and column's resized position"
        );
    }
}
