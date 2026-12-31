//! Two readings of two clips each in one fire, three fires one after another:
//! a causal convolution reads the frames its own clip left in the fire before,
//! and a group norm takes its own clip's moments, each against the host. The
//! lanes come in another order each fire, so that a clip read at another's
//! place in the fire answers other values.

use crate::backend::{self, Boot, Clips, Lane, Seated, Shell};
use engine::fire::RsReset;
use poem::ops::conv::{self, ConvShape};
use poem::ops::{elemwise, gather};
use poem::{
    Dtype, ForwardHybrid, Input, InputAxis, Request, StateRows, Weight, fact, trace_hybrid,
};
use poem_compiler::{Budget, VoxelLadder};
use poem_ir::PadMode;

const READINGS: [&str; 2] = ["left", "right"];
/// The frame of each lane's clip, and the reading it is of.
const LANES: [(usize, [usize; 2]); 4] = [(0, [3, 4]), (1, [5, 2]), (0, [2, 5]), (1, [3, 6])];
/// Each fire's frames of each lane's clip, fewer than are kept and more.
const FIRES: [[usize; 4]; 3] = [[1, 2, 3, 1], [2, 1, 1, 3], [1, 3, 2, 1]];
/// The lanes of each fire, first to last.
const ORDERS: [[usize; 4]; 3] = [[0, 1, 2, 3], [3, 2, 1, 0], [1, 0, 3, 2]];
const C: usize = 16;
const TAPS: usize = 27;
const KEPT: usize = 2;
const GROUPS: usize = 4;
const EPS: f64 = 1e-5;
/// The most voxels a frame holds.
const PLANE: usize = 18;

/// Each reading's convolution, gain and shift.
struct Kept([[Weight; 3]; 2]);

impl Kept {
    fn new() -> Kept {
        Kept(READINGS.map(|name| {
            let of = |tail: &str, shape: &[u64], dtype| {
                Weight::sym(format!("{name}.{tail}"), shape.to_vec(), dtype)
            };
            [
                of("taps", &[C as u64, (TAPS * C) as u64], Dtype::Bf16)
                    .conv_taps_major(C as u32, TAPS as u32),
                of("gain", &[C as u64], Dtype::F32),
                of("shift", &[C as u64], Dtype::F32),
            ]
        }))
    }
}

impl ForwardHybrid for Kept {
    fn states(&self) -> StateRows {
        let mut states = StateRows::new();
        for name in READINGS {
            let kept = [(KEPT * PLANE) as u64, C as u64];
            states.state(format!("{name}.frames"), kept, Dtype::Bf16);
        }
        states
    }

    fn forward(&self, inputs: Input) {
        inputs.recorder().declare_switch("reading", &READINGS);
        for (name, [taps, gain, shift]) in READINGS.iter().zip(&self.0) {
            let on = inputs.on(fact::switch_is("reading", name));
            let x = on.input(
                &format!("{name}.x"),
                Dtype::Bf16,
                InputAxis::Voxel,
                C as u32,
                None,
            );
            let grid = on.grid();
            let shape = ConvShape::conv3d([3; 3], [1; 3], [0, 1, 1]).causal_pad(2, PadMode::Zero);
            let frames = on.state(&format!("{name}.frames"));
            let (y, to) = conv::conv3d(&x, &grid, taps, None, shape, Some(frames));
            let normed = conv::group_norm(&x, &grid, GROUPS as u32, gain, shift, EPS as f32, false);
            let both = [&y, &normed].map(|y| elemwise::cast(y, Dtype::F32));
            poem::output(name, &gather::concat_cols(&[&both[0], &both[1]]), Some(&to));
        }
    }
}

/// `n` values of `[-1, 1]` that a bf16 holds whole, `seed`'s own.
fn drawn(seed: u32, n: usize) -> Vec<f32> {
    (0..n as u32)
        .map(|at| {
            let x = (at + 1).wrapping_mul(0x9e37_79b1) ^ seed.wrapping_mul(0x85eb_ca77);
            let x = (x ^ (x >> 15)).wrapping_mul(0xc2b2_ae3d);
            ((x >> 16) % 129) as f32 / 64.0 - 1.0
        })
        .collect()
}

fn bf16(values: &[f32]) -> Vec<u8> {
    (values.iter())
        .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
        .collect()
}

/// The frames `[first, first + t)` of clip `x`, whole from its first, through
/// `taps`.
fn convolved(x: &[f32], [h, w]: [usize; 2], first: usize, t: usize, taps: &[f32]) -> Vec<f64> {
    let mut y = Vec::with_capacity(t * h * w * C);
    for row in 0..t * h * w {
        let (at, down, across) = (first + row / (h * w), row / w % h, row % w);
        for out in 0..C {
            let mut sum = 0.0;
            for tap in 0..TAPS {
                let (ft, fh, fw) = (at + tap / 9, down + tap / 3 % 3, across + tap % 3);
                if ft < 2 || fh < 1 || fw < 1 || fh > h || fw > w {
                    continue;
                }
                let from = (((ft - 2) * h + fh - 1) * w + fw - 1) * C;
                for c in 0..C {
                    sum += f64::from(x[from + c]) * f64::from(taps[(out * C + c) * TAPS + tap]);
                }
            }
            y.push(sum);
        }
    }
    y
}

/// `x`, a fire's rows of one clip, each group of its columns normed over them.
fn normed(x: &[f32], gain: &[f32], shift: &[f32]) -> Vec<f64> {
    let wide = C / GROUPS;
    let mut y = vec![0.0; x.len()];
    for group in 0..GROUPS {
        let of = |at: &usize| at % C / wide == group;
        let cells: Vec<usize> = (0..x.len()).filter(of).collect();
        let n = cells.len() as f64;
        let mean = cells.iter().map(|&at| f64::from(x[at])).sum::<f64>() / n;
        let apart = cells.iter().map(|&at| (f64::from(x[at]) - mean).powi(2));
        let scale = (apart.sum::<f64>() / n + EPS).sqrt();
        for at in cells {
            let (gain, shift) = (f64::from(gain[at % C]), f64::from(shift[at % C]));
            y[at] = (f64::from(x[at]) - mean) / scale * gain + shift;
        }
    }
    y
}

#[test]
fn two_readings_of_two_clips_keep_their_own_frames_and_moments() {
    let Some(device) = super::own_rows::device() else {
        return;
    };
    let dir = std::env::temp_dir().join(format!(
        "pie-{}-two-readings-{}",
        backend::NAME,
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("a scratch directory");
    let container = dir.join("kept.zt");
    let model = Kept::new();
    // Each reading's planes, no two alike.
    let planes: [[Vec<f32>; 3]; 2] = std::array::from_fn(|at| {
        let seed = 10 * at as u32;
        let near_one = |x: f32| 1.0 + x / 2.0;
        [
            drawn(seed + 1, C * TAPS * C),
            drawn(seed + 2, C).into_iter().map(near_one).collect(),
            drawn(seed + 3, C),
        ]
    });
    let mut writer = ztensor::Writer::create(&container).expect("the container opens");
    let mut held: Vec<(&Weight, &Vec<f32>)> = (model.0.iter().zip(&planes))
        .flat_map(|(weights, planes)| weights.iter().zip(planes))
        .collect();
    // (a container's planes are written in the order of their names)
    held.sort_by(|(a, _), (b, _)| a.name.cmp(&b.name));
    for (w, values) in held {
        let (leaf, bytes) = match w.dtype {
            Dtype::Bf16 => (ztensor::Leaf::BF16, bf16(values)),
            _ => (
                ztensor::Leaf::F32,
                values.iter().flat_map(|v| v.to_le_bytes()).collect(),
            ),
        };
        (writer.add(&w.name, w.shape.clone(), leaf, &bytes)).expect("the plane is written");
    }
    writer.finish().expect("the container closes");
    let contract = {
        let source = ztensor::Source::open(&container).expect("the container opens");
        let mut b = poem::import::Builder::new(&source, 1, backend::PLATFORM);
        for w in model.0.iter().flatten() {
            b.read_own(w).expect("the plane reads");
        }
        b.build().expect("the contract builds")
    };
    let trace = trace_hybrid("kept-frames-and-moments", &model, backend::PLATFORM);
    let most = (FIRES.iter())
        .map(|frames| {
            (frames.iter().zip(LANES))
                .map(|(t, (_, [h, w]))| t * h * w)
                .sum::<usize>()
        })
        .max()
        .expect("a fire");
    let mut shell = Shell::load(Boot {
        trace: trace.clone(),
        contract: &contract,
        checkpoint: &container,
        budget: Budget::new(4, 16),
        patches: None,
        voxels: Some(VoxelLadder::new(most.next_power_of_two() as u32, 4)),
        profile: None,
        page_size: 16,
        context: 64,
        declared: None,
        slots: 4,
        runahead: engine::runahead::Runahead::F1,
        device: &device,
        residency: engine::load::Residency {
            device: crate::gpu::share(),
            ..engine::load::Residency::default()
        },
        handed: None,
        check: Some(backend_gpu::serve::CheckRungs::To(16)),
        places_programs: false,
    })
    .expect("the model loads");
    // (as the engine's load does: a fire of both readings binds the second's
    // rows past the first's)
    shell.walk_binds().expect("the bind walk");
    let clips: [Vec<f32>; 4] = std::array::from_fn(|lane| {
        shell.open(lane as u32).expect("the slot opens");
        let frames: usize = FIRES.iter().map(|fire| fire[lane]).sum();
        let [h, w] = LANES[lane].1;
        drawn(100 + lane as u32, frames * h * w * C)
    });

    let mut done = [0usize; 4];
    let mut wrong = Vec::new();
    for (fire, (frames, order)) in FIRES.iter().zip(ORDERS).enumerate() {
        let lanes: Vec<Seated<'_>> = (order.iter())
            .map(|&lane| {
                let asked = Request::new(1, false).switched("reading", READINGS[LANES[lane].0]);
                Seated {
                    kv_less: true,
                    rs_reset: match fire {
                        0 => RsReset::Fresh,
                        _ => RsReset::Held,
                    },
                    ..Seated::of(Lane {
                        slot: lane as u32,
                        word: trace.facts.word(&asked),
                        tokens: &[0],
                    })
                }
            })
            .collect();
        let rows = |lane: usize| {
            let [h, w] = LANES[lane].1;
            done[lane] * h * w * C..(done[lane] + frames[lane]) * h * w * C
        };
        let boxes = order.map(|lane| {
            let [h, w] = LANES[lane].1;
            [[frames[lane], h, w].map(|n| n as u32)]
        });
        let payloads = order.map(|lane| bf16(&clips[lane][rows(lane)]));
        let brought: Vec<Clips<'_>> = (order.iter().enumerate())
            .map(|(at, &lane)| Clips {
                lane: at as u32,
                boxes: &boxes[at],
                payload: &payloads[at],
                input: LANES[lane].0 as u32,
            })
            .collect();
        let read = shell.fire_planes(&lanes, &brought).expect("the fire runs");
        for (at, lane) in order.into_iter().enumerate() {
            let (reading, plane) = LANES[lane];
            let [taps, gain, shift] = &planes[reading];
            let of = (read.iter().find(|read| read.output == READINGS[reading]))
                .expect("a plane a reading");
            let got = &of.values[of.lanes[at].clone()];
            let want = [
                convolved(&clips[lane], plane, done[lane], frames[lane], taps),
                normed(&clips[lane][rows(lane)], gain, shift),
            ];
            assert_eq!(got.len(), 2 * want[0].len(), "fire {fire}, lane {lane}");
            for (part, (op, want)) in ["conv3d", "group_norm"].iter().zip(&want).enumerate() {
                let most = want.iter().fold(0.0, |most: f64, v| most.max(v.abs()));
                let apart = (want.chunks(C).zip(got.chunks(2 * C)))
                    .enumerate()
                    .filter(|(_, (want, got))| {
                        (want.iter().zip(&got[part * C..])).any(|(want, got)| {
                            let off = (f64::from(*got) - want).abs();
                            off.is_nan() || off > 0.01 * most
                        })
                    })
                    .map(|(row, _)| row)
                    .collect::<Vec<_>>();
                if !apart.is_empty() {
                    wrong.push(format!(
                        "{op}, fire {fire}, `{}`, clip {lane} fired at {at}: rows {apart:?} of {}",
                        READINGS[reading],
                        want.len() / C
                    ));
                }
            }
        }
        for (done, frames) in done.iter_mut().zip(frames) {
            *done += frames;
        }
    }
    drop(shell);
    let _ = std::fs::remove_dir_all(&dir);
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}
