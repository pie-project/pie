//! A one-wide bf16 value's voxel rows laid behind an odd count of other
//! classes' start mid-word, where the casts to it and from it bind by
//! halves: a form of their own, which a load that lays every clip at an
//! even count never picks. A class casting its rows there and back, fired
//! behind each of two others and behind both, reads its own.

use crate::backend::{self, Clips, Lane, Seated};
use poem::ops::elemwise;
use poem::{Dtype, ForwardHybrid, Input, InputAxis, Request, StateRows, fact, trace_hybrid};
use poem_compiler::VoxelLadder;

use super::own_rows::{device, load};

// (in the order a fire lays the classes)
const STREAMS: [&str; 3] = ["one", "two", "cast"];
/// Each stream's rows: odd ahead of the cast's, even, and both odd.
const ROWS: [u32; 3] = [3, 4, 6];

struct Behind;

impl ForwardHybrid for Behind {
    fn states(&self) -> StateRows {
        StateRows::new()
    }

    fn forward(&self, inputs: Input) {
        inputs.recorder().declare_switch("stream", &STREAMS);
        for stream in STREAMS {
            let own = inputs.on(fact::switch_is("stream", stream));
            let x = own.input(stream, Dtype::F32, InputAxis::Voxel, 1, None);
            let y = if stream == "cast" {
                elemwise::cast(&elemwise::cast(&x, Dtype::Bf16), Dtype::F32)
            } else {
                elemwise::add(&x, &x)
            };
            poem::output(stream, &y, Some(&own.grid()));
        }
    }
}

/// Row `r` of stream `s`, no two alike, each held whole by a bf16.
fn value(s: usize, r: u32) -> f32 {
    (1 + 16 * s as u32 + r) as f32
}

#[test]
fn a_one_wide_values_casts_behind_an_odd_count_of_voxel_rows_are_built_at_load() {
    let Some(device) = device() else {
        return;
    };
    let trace = trace_hybrid("late-halves", &Behind, backend::PLATFORM);
    let (shell, dir) = load(&trace, VoxelLadder::new(64, 3), &device);
    let mut shell = shell.expect("the program loads");
    shell.walk_binds().expect("the bind walk");
    for slot in 0..3 {
        shell.open(slot).expect("a slot opens");
    }
    let tokens = [0u32];
    for fired in [&[0usize, 2][..], &[1, 2], &[0, 1, 2]] {
        let lanes: Vec<Seated<'_>> = (fired.iter().enumerate())
            .map(|(slot, &s)| Seated {
                kv_less: true,
                ..Seated::of(Lane {
                    slot: slot as u32,
                    word: (trace.facts)
                        .word(&Request::new(2, false).switched("stream", STREAMS[s])),
                    tokens: &tokens,
                })
            })
            .collect();
        let payloads: Vec<Vec<u8>> = (fired.iter())
            .map(|&s| {
                (0..ROWS[s])
                    .flat_map(|r| value(s, r).to_le_bytes())
                    .collect()
            })
            .collect();
        let boxes: Vec<[[u32; 3]; 1]> = fired.iter().map(|&s| [[1, 1, ROWS[s]]]).collect();
        let clips: Vec<Clips<'_>> = (fired.iter().enumerate())
            .map(|(lane, &s)| Clips {
                lane: lane as u32,
                boxes: &boxes[lane],
                payload: &payloads[lane],
                input: s as u32,
            })
            .collect();
        let named: Vec<&str> = fired.iter().map(|&s| STREAMS[s]).collect();
        let planes = shell
            .fire_planes(&lanes, &clips)
            .unwrap_or_else(|why| panic!("a fire of {named:?} lands: {why}"));
        for (lane, &s) in fired.iter().enumerate() {
            let plane = (planes.iter().find(|plane| plane.output == STREAMS[s]))
                .unwrap_or_else(|| panic!("the `{}` plane", STREAMS[s]));
            let grown = if s == 2 { 1.0 } else { 2.0 };
            let want: Vec<f32> = (0..ROWS[s]).map(|r| grown * value(s, r)).collect();
            assert_eq!(
                plane.values[plane.lanes[lane].clone()],
                want,
                "`{}` in a fire of {named:?}",
                STREAMS[s]
            );
        }
    }
    drop(shell);
    let _ = std::fs::remove_dir_all(&dir);
}
