//! A row-wise op over more voxel rows than one axis of workgroups launches
//! (65535) fires in runs of them: the load's bind walk, whose lanes each
//! bring the least clip the program takes, launches no more than a fire's
//! runs, and a fire at the ceiling answers every row.

use crate::backend::{self, Clips, Lane, Seated};
use poem::ops::{conv, elemwise, gather};
use poem::{Dtype, ForwardHybrid, Input, InputAxis, Request, StateRows, trace_hybrid};
use poem_compiler::VoxelLadder;

use super::own_rows::{device, load};

/// The lanes the load seats, and the rows of the least clip each brings to
/// the bind walk (1 x 2 x 2).
const LANES: usize = 4;
const LEAST: usize = 4;
/// The square each row grows to: those clips' rows, together, past one axis.
const GROWN: [u32; 3] = [1, 64, 128];
const CELLS: usize = 64 * 128;
const ROWS: usize = LANES * LEAST * CELLS;
const W: usize = 2;

/// Each grown row's double beside it.
struct Doubled;

impl ForwardHybrid for Doubled {
    fn states(&self) -> StateRows {
        StateRows::new()
    }

    fn forward(&self, inputs: Input) {
        let width = (CELLS * W) as u32;
        let x = inputs.input("rows", Dtype::Bf16, InputAxis::Voxel, width, None);
        let (x, grid) = conv::pixel_shuffle(&x, &inputs.grid(), GROWN);
        let y = gather::concat_cols(&[&elemwise::add(&x, &x), &x]);
        poem::output("doubled", &elemwise::cast(&y, Dtype::F32), Some(&grid));
    }
}

#[test]
fn more_rows_than_one_axis_launches_are_bound_and_fired_in_runs() {
    let Some(device) = device() else {
        return;
    };
    let trace = trace_hybrid("doubled-rows", &Doubled, backend::PLATFORM);
    let ladder = VoxelLadder::new(ROWS as u32, LANES as u32);
    let (shell, dir) = load(&trace, ladder, &device);
    let mut shell = shell.expect("the program loads");
    shell.walk_binds().expect("the bind walk");
    shell.open(0).expect("slot 0 opens");
    // One clip of the ceiling's rows, a column of cells.
    let x: Vec<f32> = (0..ROWS * W)
        .map(|at| ((at * 7 + at / 251) % 128) as f32)
        .collect();
    let payload: Vec<u8> = (x.iter())
        .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
        .collect();
    let tokens = [0u32];
    let lanes = [Seated {
        kv_less: true,
        ..Seated::of(Lane {
            slot: 0,
            word: trace.facts.word(&Request::new(2, false)),
            tokens: &tokens,
        })
    }];
    let clips = [Clips {
        lane: 0,
        boxes: &[[1, (ROWS / CELLS) as u32, 1]],
        payload: &payload,
        input: 0,
    }];
    let planes = shell.fire_planes(&lanes, &clips).expect("the fire lands");
    let got = &planes[0].values[planes[0].lanes[0].clone()];
    // (each cell's columns hold its square's rows, a channel after another)
    let want: Vec<f32> = (0..ROWS)
        .flat_map(|row| {
            let (cell, within) = (row / CELLS, row % CELLS);
            let [a, b] = [0, 1].map(|c| x[(cell * W + c) * CELLS + within]);
            [2.0 * a, 2.0 * b, a, b]
        })
        .collect();
    assert!(
        got == want,
        "{} values of {}, {} differ",
        got.len(),
        want.len(),
        got.iter().zip(&want).filter(|(a, b)| a != b).count()
    );
    drop(shell);
    let _ = std::fs::remove_dir_all(&dir);
}
