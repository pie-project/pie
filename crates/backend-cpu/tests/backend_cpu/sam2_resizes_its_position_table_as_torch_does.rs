//! SAM 2.1's position embedding at a frame's cells: its background table
//! resized as torch's bicubic resizes it (`checkpoint::bicubic`, held to
//! torch bit for bit), and its window's table tiled, over the miniature.

use backend_cpu::Forward;
use backend_cpu::forward::{StreamLane, StreamStep, Values};
use poem_ir::{Gather, Operation, Platform, Request};

/// The miniature's frame (a patch of 4), background and window.
const SIDE: usize = 32;
const HELD: usize = 7;
const WINDOW: usize = 8;
const DIM: usize = 64;

/// A value bf16 holds whole.
fn drawn(i: usize) -> f32 {
    ((i * 37 + 5) % 97) as f32 / 16.0 - 3.0
}

#[test]
fn sam2_resizes_its_position_table_as_torch_does() {
    let trace = poem_compiler::catalog::parse("sam2_mini-bf16-kv-bf16")
        .expect("the miniature's entry")
        .trace(Platform::Cerebras);
    let plane = |name: &str, count: usize| -> Vec<f32> {
        (0..count)
            .map(|i| match name {
                "vision.pos_embed" | "vision.pos_window" => drawn(i),
                _ => 0.0,
            })
            .collect()
    };
    let lookup = |weighted: bool| {
        (trace.nodes.iter())
            .position(|n| {
                matches!(&n.op, Operation::Gather(Gather::Embed { weights, vocab, .. })
                    if weights.is_some() == weighted
                        && [HELD * HELD, WINDOW * WINDOW].contains(&(*vocab as usize)))
            })
            .expect("a lookup of a position table")
    };
    let (resized, tiled) = (lookup(true), lookup(false));
    let pixels = 4 * SIDE;
    let step = StreamStep {
        lanes: vec![StreamLane {
            word: trace
                .facts
                .word(&Request::new(1, false).switched("reading", "vision")),
            rows: pixels * pixels,
            clip: Some([1, pixels as u32, pixels as u32]),
        }],
        inputs: vec![("pixels", vec![0.0; 3 * pixels * pixels])],
        tokens: Vec::new(),
    };
    let (_, held) = Forward::new(trace.clone(), None, &plane)
        .expect("the miniature loads")
        .exact()
        .stream_capture(&step, &[resized, tiled])
        .expect("the vision step runs");
    let answered = |node: usize| {
        let held = (held.iter()).find(|c| c.node == node && !c.input);
        match &held.expect("a captured lookup").values {
            Values::F32(v) => v.clone(),
            Values::I32(_) => panic!("a lookup's rows are floats"),
        }
    };
    let (resized, tiled) = (answered(resized), answered(tiled));
    assert_eq!(resized.len(), SIDE * SIDE * DIM);
    assert_eq!(tiled.len(), SIDE * SIDE * DIM);
    for channel in 0..DIM {
        let table: Vec<f32> = (0..HELD * HELD).map(|c| drawn(c * DIM + channel)).collect();
        let want = checkpoint::bicubic::resize(&table, 1, [HELD; 2], [SIDE; 2]);
        for (cell, want) in want.iter().enumerate() {
            let got = resized[cell * DIM + channel];
            assert!(
                (got - want).abs() < 2e-5,
                "cell {cell} channel {channel}: {got} and torch's {want}"
            );
            let at = (cell / SIDE % WINDOW) * WINDOW + cell % SIDE % WINDOW;
            assert_eq!(tiled[cell * DIM + channel], drawn(at * DIM + channel));
        }
    }
}
