//! A class of wide values that reads few voxel rows (a diffusion UNet's
//! latents) beside one that grows its own to many (its VAE's pixels): where
//! one ceiling for both lies past a binding, each is carved at the rows its
//! program states, and each serves the largest clip it states.

use crate::backend::{self, Clips, Lane, Seated, Shell};
use poem::ops::{attn, conv, elemwise, gather};
use poem::{Dtype, ForwardHybrid, Input, InputAxis, Request, StateRows, Trace, fact, trace_hybrid};
use poem_compiler::VoxelLadder;
use poem_ir::RowCount;

use super::own_rows::{device, load, load_checked};

/// The latents the wide class is made for: no whole share of the pixels, so
/// its rows are carved at a fraction.
const LATENTS: u32 = 101;
/// The columns its values reach, and what they are copies of.
const WIDE: usize = 4096;
const CHANNELS: usize = 4;
/// The clip the decoder is made for, each row a 4 x 4 square of 3.
const DECODED: [u32; 3] = [1, 25, 40];
const SIDE: u32 = 4;
const PIXELS: usize = 3 * (SIDE * SIDE) as usize;

/// The two, and where it has one a text that keeps its keys and values.
struct WideAndGrown {
    text: bool,
}

const HEAD: u32 = 64;

fn made_for(rows: u32) -> Option<RowCount> {
    Some(RowCount::Sized {
        most: rows,
        of: None,
    })
}

impl ForwardHybrid for WideAndGrown {
    fn states(&self) -> StateRows {
        let mut rows = StateRows::new();
        if self.text {
            rows.kv("kv", Dtype::Bf16, [u64::from(HEAD); 2], HEAD);
        }
        rows
    }

    fn forward(&self, inputs: Input) {
        inputs
            .recorder()
            .declare_switch("reading", &["denoise", "decode", "text"]);
        if self.text {
            let arm = inputs.on(fact::switch_is("reading", "text"));
            let x = arm.input("text", Dtype::Bf16, InputAxis::Row, HEAD, None);
            let (page, offset) = (arm.write_page("kv"), arm.write_offset("kv"));
            attn::kv_append(&x, Some(&x), arm.kv("kv"), &page, &offset);
            let y = attn::attend(
                &x, &arm, "kv", 1, 1, HEAD, 0.125, None, None, None, false, None, None, false,
                false,
            );
            let y = gather::gather_rows(&y, &arm.readout_rows());
            poem::output("logits", &y, None);
        }
        let arm = inputs.on(fact::switch_is("reading", "denoise"));
        let rows = made_for(LATENTS);
        let x = arm.input(
            "latents",
            Dtype::Bf16,
            InputAxis::Voxel,
            CHANNELS as u32,
            rows,
        );
        let mut wide = x;
        while wide.width() < WIDE as u64 {
            wide = gather::concat_cols(&[&wide, &wide]);
        }
        poem::output("wide", &elemwise::add(&wide, &wide), Some(&arm.grid()));
        let arm = inputs.on(fact::switch_is("reading", "decode"));
        let rows = made_for(DECODED.iter().product());
        let x = arm.input("cells", Dtype::Bf16, InputAxis::Voxel, PIXELS as u32, rows);
        let (y, grid) = conv::pixel_shuffle(&x, &arm.grid(), [1, SIDE, SIDE]);
        poem::output("pixels", &elemwise::add(&y, &y), Some(&grid));
    }
}

/// `n` values a bf16 holds whole, and twice them.
fn drawn(seed: usize, n: usize) -> Vec<f32> {
    (0..n).map(|at| ((at * 5 + seed) % 128) as f32).collect()
}

fn wide_of(x: &[f32]) -> Vec<f32> {
    (x.as_chunks::<CHANNELS>().0.iter())
        .flat_map(|row| (0..WIDE).map(|c| 2.0 * row[c % CHANNELS]))
        .collect()
}

fn pixels_of(x: &[f32], [_, h, w]: [u32; 3]) -> Vec<f32> {
    let (h, w, side) = (h as usize, w as usize, SIDE as usize);
    let mut y = Vec::with_capacity(x.len());
    for row in 0..h * side {
        for col in 0..w * side {
            let cell = (row / side) * w + col / side;
            let within = (row % side) * side + col % side;
            y.extend((0..3).map(|c| 2.0 * x[cell * PIXELS + c * side * side + within]));
        }
    }
    y
}

/// One fire of a lane a clip, `(reading, box, values)`: each reads back its
/// own plane's rows.
fn fire(shell: &mut Shell, trace: &Trace, clips: &[(&str, [u32; 3], Vec<f32>)]) {
    let tokens = [0u32];
    let lanes: Vec<Seated<'_>> = (clips.iter().enumerate())
        .map(|(slot, (reading, ..))| Seated {
            kv_less: true,
            ..Seated::of(Lane {
                slot: slot as u32,
                word: (trace.facts).word(&Request::new(2, false).switched("reading", reading)),
                tokens: &tokens,
            })
        })
        .collect();
    let payloads: Vec<Vec<u8>> = (clips.iter())
        .map(|(_, _, values)| {
            (values.iter())
                .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
                .collect()
        })
        .collect();
    let boxes: Vec<[[u32; 3]; 1]> = clips.iter().map(|(_, clip, _)| [*clip]).collect();
    let shots: Vec<Clips<'_>> = (clips.iter().enumerate())
        .map(|(lane, (reading, ..))| Clips {
            lane: lane as u32,
            boxes: &boxes[lane],
            payload: &payloads[lane],
            input: u32::from(*reading == "decode"),
        })
        .collect();
    let planes = shell
        .fire_planes(&lanes, &shots)
        .unwrap_or_else(|why| panic!("a fire of {} lane(s) lands: {why}", lanes.len()));
    for (lane, (reading, clip, values)) in clips.iter().enumerate() {
        let (output, want) = match *reading {
            "denoise" => ("wide", wide_of(values)),
            _ => ("pixels", pixels_of(values, *clip)),
        };
        let plane = (planes.iter().find(|plane| plane.output == output))
            .unwrap_or_else(|| panic!("the `{output}` plane"));
        let got = &plane.values[plane.lanes[lane].clone()];
        assert_eq!(got.len(), want.len(), "`{reading}` of {clip:?}");
        let differ = got.iter().zip(&want).filter(|(a, b)| a != b).count();
        assert_eq!(differ, 0, "`{reading}` of {clip:?} reads back its own rows");
    }
}

#[test]
fn each_class_serves_the_largest_clip_it_states_past_one_binding() {
    let Some(device) = device() else {
        return;
    };
    let trace = trace_hybrid(
        "wide-and-grown",
        &WideAndGrown { text: false },
        backend::PLATFORM,
    );
    // (0 rows: left to the load, which fits them to memory)
    let mut ladder = VoxelLadder::new(1, 2);
    (ladder.max_voxels, ladder.max_clips) = (0, 2);
    let (shell, dir) = load(&trace, ladder, &device);
    let mut shell = shell.expect("each class at its own rows lies in one binding");
    shell.walk_binds().expect("the bind walk");
    shell.open(0).expect("slot 0 opens");
    shell.open(1).expect("slot 1 opens");
    // Every pixel the decoder states, whatever the wide class takes a row.
    let decoded = DECODED.iter().product::<u32>();
    assert_eq!(shell.voxel_limits().1, decoded * SIDE * SIDE);
    let denoise = |seed: usize, clip: [u32; 3]| {
        let rows = clip.iter().product::<u32>() as usize;
        ("denoise", clip, drawn(seed, rows * CHANNELS))
    };
    let decode = |seed: usize, clip: [u32; 3]| {
        let rows = clip.iter().product::<u32>() as usize;
        ("decode", clip, drawn(seed, rows * PIXELS))
    };
    fire(&mut shell, &trace, &[decode(1, DECODED)]);
    fire(&mut shell, &trace, &[denoise(2, [1, 1, LATENTS])]);
    // Two lanes of the wide class to its last row, and one of each class.
    fire(
        &mut shell,
        &trace,
        &[denoise(3, [1, 2, 30]), denoise(4, [1, 1, LATENTS - 60])],
    );
    fire(
        &mut shell,
        &trace,
        &[denoise(5, [1, 3, 7]), decode(6, [1, 4, 5])],
    );
    drop(shell);
    let _ = std::fs::remove_dir_all(&dir);
}

/// A rung past the asked top is judged with each class at its own rows, as
/// the asked ladder is: a program none of whose rungs lies at one ceiling
/// lays the rung its pass states, beside a text whose seats hold fewer rows.
#[test]
fn a_rung_past_the_asked_top_is_laid_with_each_class_at_its_own_rows() {
    let Some(device) = device() else {
        return;
    };
    // (past the four seats of 64 rows together)
    let rung = 1024;
    let mut trace = trace_hybrid(
        "wide-and-grown-pass",
        &WideAndGrown { text: true },
        backend::PLATFORM,
    );
    trace.facts.fire_rows = Some(rung);
    // (0 rows: left to the load, which fits them to memory)
    let mut ladder = VoxelLadder::new(1, 2);
    (ladder.max_voxels, ladder.max_clips) = (0, 2);
    let (shell, dir) = load_checked(&trace, ladder, &device, 4, None);
    let _ = std::fs::remove_dir_all(&dir);
    let mut shell = shell.expect("each class at its own rows lies in one binding");
    shell.walk_binds().expect("every fire shape binds");
    assert!(shell.taken_back.is_empty(), "{:?}", shell.taken_back);
    assert_eq!(shell.budget().max_tokens, rung);
    let decoded = DECODED.iter().product::<u32>();
    assert_eq!(shell.voxel_limits().1, decoded * SIDE * SIDE);
}
