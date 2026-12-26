//! A long narrow voxel input beside a short wide one, each read by a class
//! of its own: the store lays each at its own rows and width, so a load
//! binds them where the widest row at the most rows of each would not lie in
//! one binding, and a fire of both at the ceiling reads each back whole.

use crate::backend::{self, Boot, Clips, Lane, Seated, Shell};
use poem::ops::{conv, elemwise};
use poem::{Dtype, ForwardHybrid, Input, InputAxis, Request, StateRows, Trace, fact, trace_hybrid};
use poem_compiler::{Budget, VoxelLadder};

/// The fire's widest voxel value, in rows.
const MOST: u32 = 16384;
/// The wide input's columns, and the square each of its rows grows to: a
/// fire of it carries `MOST / 16` rows.
const WIDE: usize = 2048;
const SIDE: u32 = 4;
const GROWTH: usize = (SIDE * SIDE) as usize;
/// The most one buffer binds: past what both inputs take at their own rows
/// (64 KiB and 4 MiB), under what the wide row at `MOST` rows takes beside
/// the long input's (64 MiB and its own).
const BINDING: u64 = 64 << 20;

struct LongAndWide;

impl ForwardHybrid for LongAndWide {
    fn states(&self) -> StateRows {
        StateRows::new()
    }

    fn forward(&self, inputs: Input) {
        inputs
            .recorder()
            .declare_switch("stream", &["long", "wide"]);
        let long = inputs.on(fact::switch_is("stream", "long"));
        let x = long.input("long", Dtype::F32, InputAxis::Voxel, 1, None);
        poem::output("long", &elemwise::add(&x, &x), Some(&long.grid()));
        let wide = inputs.on(fact::switch_is("stream", "wide"));
        let x = wide.input("wide", Dtype::Bf16, InputAxis::Voxel, WIDE as u32, None);
        let (y, grid) = conv::pixel_shuffle(&x, &wide.grid(), [1, SIDE, SIDE]);
        poem::output("wide", &elemwise::cast(&y, Dtype::F32), Some(&grid));
    }
}

/// `n` values from `seed` a bf16 holds whole.
fn drawn(seed: usize, n: usize) -> Vec<f32> {
    (0..n)
        .map(|at| ((at * 7 + at / 251 + seed) % 256) as f32)
        .collect()
}

/// The wide clip's plane: each row's columns, a square of `SIDE` a channel.
fn shuffled(x: &[f32], [_, h, w]: [u32; 3]) -> Vec<f32> {
    let (h, w, side) = (h as usize, w as usize, SIDE as usize);
    let channels = WIDE / GROWTH;
    let mut y = vec![0.0; x.len()];
    for row in 0..h * side {
        for col in 0..w * side {
            let cell = (row / side) * w + col / side;
            let within = (row % side) * side + col % side;
            for c in 0..channels {
                y[(row * w * side + col) * channels + c] = x[cell * WIDE + c * GROWTH + within];
            }
        }
    }
    y
}

/// One fire of a lane a stream, each its clip: each stream's plane.
fn fire(shell: &mut Shell, trace: &Trace, streams: &[(&str, [u32; 3], &[f32])]) {
    let tokens = [0u32];
    let lanes: Vec<Seated<'_>> = (streams.iter().enumerate())
        .map(|(slot, (stream, ..))| Seated {
            kv_less: true,
            ..Seated::of(Lane {
                slot: slot as u32,
                word: (trace.facts).word(&Request::new(2, false).switched("stream", stream)),
                tokens: &tokens,
            })
        })
        .collect();
    let payloads: Vec<Vec<u8>> = (streams.iter())
        .map(|(stream, _, values)| match *stream {
            "long" => values.iter().flat_map(|v| v.to_le_bytes()).collect(),
            _ => (values.iter())
                .flat_map(|v| ((v.to_bits() >> 16) as u16).to_le_bytes())
                .collect(),
        })
        .collect();
    let boxes: Vec<[[u32; 3]; 1]> = streams.iter().map(|(_, clip, _)| [*clip]).collect();
    let clips: Vec<Clips<'_>> = (streams.iter().enumerate())
        .map(|(lane, (stream, ..))| Clips {
            lane: lane as u32,
            boxes: &boxes[lane],
            payload: &payloads[lane],
            input: u32::from(*stream == "wide"),
        })
        .collect();
    let planes = shell
        .fire_planes(&lanes, &clips)
        .unwrap_or_else(|why| panic!("a fire of {} lane(s) lands: {why}", lanes.len()));
    assert_eq!(planes.len(), streams.len(), "a plane a stream");
    for (lane, &(stream, clip, values)) in streams.iter().enumerate() {
        let plane = (planes.iter().find(|plane| plane.output == stream))
            .unwrap_or_else(|| panic!("the `{stream}` plane"));
        let got = &plane.values[plane.lanes[lane].clone()];
        let want: Vec<f32> = match stream {
            "long" => values.iter().map(|v| v + v).collect(),
            _ => shuffled(values, clip),
        };
        assert!(
            got == want,
            "`{stream}` of {clip:?} reads back its own rows: {} values of {}, {} differ",
            got.len(),
            want.len(),
            got.iter().zip(&want).filter(|(a, b)| a != b).count()
        );
    }
}

#[test]
fn a_long_narrow_input_and_a_short_wide_one_share_a_fire_at_the_ceiling() {
    let device = backend::DeviceBoot {
        max_buffer: Some(BINDING),
        ..crate::gpu::device_boot()
    };
    if crate::gpu::bound(&device).is_none() {
        eprintln!("not asked: no device");
        return;
    }
    let dir = std::env::temp_dir().join(format!(
        "pie-{}-own-voxel-rows-{}",
        backend::NAME,
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("a scratch directory");
    let container = dir.join("none.zt");
    ztensor::Writer::create(&container)
        .expect("the container opens")
        .finish()
        .expect("the container closes");
    let trace = trace_hybrid("long-and-wide", &LongAndWide, backend::PLATFORM);
    let contract = {
        let source = ztensor::Source::open(&container).expect("the container opens");
        poem::import::Builder::new(&source, 1, backend::PLATFORM)
            .build()
            .expect("the contract builds")
    };
    let mut shell = Shell::load(Boot {
        trace: trace.clone(),
        contract: &contract,
        checkpoint: &container,
        budget: Budget::new(4, 16),
        patches: None,
        voxels: Some(VoxelLadder::new(MOST, 4)),
        profile: None,
        page_size: 16,
        context: 64,
        slots: 4,
        runahead: engine::runahead::Runahead::F1,
        device: &device,
        residency: engine::load::Residency {
            device: crate::gpu::share(),
            ..engine::load::Residency::default()
        },
        handed: None,
        // Two lanes in one fire: a load of no weight lays its fires to the
        // rows its budget states, not the fire top's one row and one lane.
        check: Some(backend_gpu::serve::CheckRungs::To(16)),
        places_programs: false,
    })
    .expect("each input at its own rows lies in one binding");
    // (as the engine's load does: a fire of both streams binds the second's
    // rows past the first's)
    shell.walk_binds().expect("the bind walk");
    shell.open(0).expect("slot 0 opens");
    shell.open(1).expect("slot 1 opens");

    // Both in one fire, as many rows as one that grows the wide input holds:
    // its rectangle is full, the long one's rows ahead of it.
    let half = [1, 16, 32];
    let (long, wide) = (drawn(3, 512), drawn(5, 512 * WIDE));
    fire(
        &mut shell,
        &trace,
        &[("long", half, &long), ("wide", half, &wide)],
    );
    // Each alone at its own class's ceiling, the long one past the rows the
    // wide one's rectangle holds.
    let long = drawn(11, MOST as usize);
    fire(&mut shell, &trace, &[("long", [1, 128, 128], &long)]);
    let wide = drawn(13, MOST as usize / GROWTH * WIDE);
    fire(&mut shell, &trace, &[("wide", [1, 32, 32], &wide)]);
    drop(shell);
    let _ = std::fs::remove_dir_all(&dir);
}
