//! A long narrow voxel input beside a short wide one, each read by a class
//! of its own: the store lays each at its own rows and width, so a load
//! binds them where the widest row at the most rows of each would not lie in
//! one binding, and a fire of both at the ceiling reads each back whole.

use crate::backend::{self, Boot, Clips, Lane, Seated, Shell};
use poem::ops::{attn, conv, elemwise, gather};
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

/// A device binding [`BINDING`] at most, where the suite has one.
pub(super) fn device() -> Option<backend::DeviceBoot> {
    let device = backend::DeviceBoot {
        max_buffer: Some(BINDING),
        ..crate::gpu::device_boot()
    };
    if crate::gpu::bound(&device).is_none() {
        eprintln!("not asked: no device");
        return None;
    }
    Some(device)
}

/// `trace`, a program of no weights, loaded with `voxels` its ladder, and
/// the scratch directory its empty checkpoint lies in.
pub(super) fn load(
    trace: &Trace,
    voxels: VoxelLadder,
    device: &backend::DeviceBoot,
) -> (Result<Shell, backend_gpu::Fault>, std::path::PathBuf) {
    // Two lanes in one fire: a load of no weight lays its fires to the
    // rows its budget states, not the fire top's one row and one lane.
    load_to(trace, voxels, device, 16, 4)
}

/// [`load`], its fires laid to `top` rows, `seats` of them seated.
fn load_to(
    trace: &Trace,
    voxels: VoxelLadder,
    device: &backend::DeviceBoot,
    top: u32,
    seats: u32,
) -> (Result<Shell, backend_gpu::Fault>, std::path::PathBuf) {
    let dir = std::env::temp_dir().join(format!(
        "pie-{}-own-voxel-rows-{}-{}",
        backend::NAME,
        trace.name,
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).expect("a scratch directory");
    let container = dir.join("none.zt");
    ztensor::Writer::create(&container)
        .expect("the container opens")
        .finish()
        .expect("the container closes");
    let contract = {
        let source = ztensor::Source::open(&container).expect("the container opens");
        poem::import::Builder::new(&source, 1, backend::PLATFORM)
            .build()
            .expect("the contract builds")
    };
    let shell = Shell::load(Boot {
        trace: trace.clone(),
        contract: &contract,
        checkpoint: &container,
        budget: Budget::new(4, top),
        patches: None,
        voxels: Some(voxels),
        profile: None,
        page_size: 16,
        context: 64,
        slots: seats,
        runahead: engine::runahead::Runahead::F1,
        device,
        residency: engine::load::Residency {
            device: crate::gpu::share(),
            ..engine::load::Residency::default()
        },
        handed: None,
        check: Some(backend_gpu::serve::CheckRungs::To(top)),
        places_programs: false,
    });
    (shell, dir)
}

#[test]
fn a_long_narrow_input_and_a_short_wide_one_share_a_fire_at_the_ceiling() {
    let Some(device) = device() else {
        return;
    };
    let trace = trace_hybrid("long-and-wide", &LongAndWide, backend::PLATFORM);
    let (shell, dir) = load(&trace, VoxelLadder::new(MOST, 4), &device);
    let mut shell = shell.expect("each input at its own rows lies in one binding");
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

/// A picture of `MOST` rows, no other, each as wide as one binding holds
/// fewer of; beside a text side of its tokens' ids, where it has one.
struct OneSize {
    text: bool,
}

impl ForwardHybrid for OneSize {
    fn states(&self) -> StateRows {
        StateRows::new()
    }

    fn forward(&self, inputs: Input) {
        let rows = Some(poem_ir::RowCount::Exact(MOST));
        inputs
            .recorder()
            .declare_switch("reading", &["picture", "text"]);
        if self.text {
            let text = inputs.on(fact::switch_is("reading", "text"));
            poem::output("ids", &elemwise::cast(&text.tokens(), Dtype::F32), None);
        }
        let inputs = inputs.on(fact::switch_is("reading", "picture"));
        let x = inputs.input("picture", Dtype::Bf16, InputAxis::Voxel, WIDE as u32, rows);
        poem::output("picture", &elemwise::add(&x, &x), Some(&inputs.grid()));
    }
}

/// A ceiling fitted to memory that ends under the one count its program
/// reads refuses the load, naming both: no request of it could ever fit.
#[test]
fn a_ceiling_under_the_one_size_a_program_reads_refuses_the_load() {
    let Some(device) = device() else {
        return;
    };
    let trace = trace_hybrid("one-size", &OneSize { text: false }, backend::PLATFORM);
    // (0 rows: left to the load, which fits them to memory)
    let mut ladder = VoxelLadder::new(1, 1);
    ladder.max_voxels = 0;
    let (shell, dir) = load(&trace, ladder, &device);
    let _ = std::fs::remove_dir_all(&dir);
    let why = match shell {
        Ok(_) => panic!("a load that serves no picture is refused"),
        Err(why) => why.to_string(),
    };
    assert!(
        why.contains("input `picture`") && why.contains(&format!("exactly {MOST} a lane")),
        "{why}"
    );
    let holds: u32 = (why.split("holds ").nth(1))
        .and_then(|rest| rest.split(' ').next()?.parse().ok())
        .unwrap_or_else(|| panic!("the rows it holds: {why}"));
    assert!((1..MOST).contains(&holds), "{why}");
}

/// The same picture beside a text side: the load serves the text it served
/// before, and leaves the picture to the request's refusal.
#[test]
fn a_ceiling_under_the_one_size_a_text_program_reads_leaves_its_text() {
    let Some(device) = device() else {
        return;
    };
    let trace = trace_hybrid(
        "one-size-and-text",
        &OneSize { text: true },
        backend::PLATFORM,
    );
    let mut ladder = VoxelLadder::new(1, 1);
    ladder.max_voxels = 0;
    let (shell, dir) = load(&trace, ladder, &device);
    let mut shell = shell.expect("a load with text to serve comes up");
    assert!(shell.voxel_limits().1 < MOST, "no fire holds its picture");
    shell.open(0).expect("slot 0 opens");
    let tokens = [7u32, 9, 11];
    let lanes = [Seated {
        kv_less: true,
        ..Seated::of(Lane {
            slot: 0,
            word: (trace.facts).word(&Request::new(3, false).switched("reading", "text")),
            tokens: &tokens,
        })
    }];
    shell.fire_voxels(&lanes, &[]).expect("a text lane fires");
    drop(shell);
    let _ = std::fs::remove_dir_all(&dir);
}

/// A picture read a patch of `PATCH` a token: no clip of it is smaller.
struct LargePatches;

const PATCH: [u32; 3] = [1, 16, 16];

impl ForwardHybrid for LargePatches {
    fn states(&self) -> StateRows {
        StateRows::new()
    }

    fn forward(&self, inputs: Input) {
        let x = inputs.input("patches", Dtype::F32, InputAxis::Voxel, 1, None);
        let tokens = inputs.token_grid(PATCH);
        let rows = conv::patchify(&x, &inputs.grid(), PATCH, &tokens);
        poem::output("rows", &rows, Some(&tokens));
    }
}

/// A ceiling of fewer voxels than the lanes of the load's own walk carry
/// between them loads: the walk steps as many lanes as it holds clips of.
#[test]
fn a_ceiling_of_two_clips_loads_where_more_lanes_step() {
    let Some(device) = device() else {
        return;
    };
    let trace = trace_hybrid("large-patches", &LargePatches, backend::PLATFORM);
    let rows = 2 * PATCH.iter().product::<u32>();
    let (shell, dir) = load(&trace, VoxelLadder::new(rows, 4), &device);
    let _ = std::fs::remove_dir_all(&dir);
    let mut shell = shell.expect("the load walks no more clips than its ceiling holds");
    shell.walk_binds().expect("the bind walk");
    assert_eq!(shell.voxel_limits(), (4, rows));
}

/// A text that keeps its keys and values beside a picture's pass, which
/// takes no seat and attends over its rows `side` to one each way: no clip
/// of it is smaller.
struct TextAndPass {
    side: u32,
}

const HEAD: u32 = 64;

impl ForwardHybrid for TextAndPass {
    fn states(&self) -> StateRows {
        let head = u64::from(HEAD);
        let mut rows = StateRows::new();
        rows.kv("kv", Dtype::Bf16, [head, head], HEAD);
        rows
    }

    fn forward(&self, inputs: Input) {
        inputs
            .recorder()
            .declare_switch("reading", &["paint", "text"]);
        let arm = inputs.on(fact::switch_is("reading", "paint"));
        let x = arm.input("patches", Dtype::Bf16, InputAxis::Voxel, HEAD, None);
        let tokens = arm.token_grid([1, 1, 1]);
        let rows = conv::patchify(&x, &arm.grid(), [1, 1, 1], &tokens);
        poem::output("rows", &elemwise::add(&rows, &rows), Some(&tokens));
        let side = [1, self.side, self.side];
        let (x, grid) = conv::pixel_unshuffle(&x, &arm.grid(), side);
        let x = gather::slice(&x, 0, HEAD);
        let y = attn::dense(&x, &x, &x, &arm.group_indptr_at(&grid), HEAD, 0.125);
        poem::output("coarse", &y, Some(&grid));
        let arm = inputs.on(fact::switch_is("reading", "text"));
        let x = arm.input("text", Dtype::Bf16, InputAxis::Row, HEAD, None);
        let (page, offset) = (arm.write_page("kv"), arm.write_offset("kv"));
        attn::kv_append(&x, Some(&x), arm.kv("kv"), &page, &offset);
        let y = attn::attend(
            &x, &arm, "kv", 1, 1, HEAD, 0.125, None, None, None, false, None, None, false, false,
        );
        let y = gather::gather_rows(&y, &arm.readout_rows());
        poem::output("logits", &y, None);
    }
}

/// A load whose fires are longer than its every seat together (four of 64
/// rows) binds them all: a walk's lane of such a fire reads no page of a seat.
#[test]
fn a_fire_longer_than_every_seat_is_walked() {
    let Some(device) = device() else {
        return;
    };
    let trace = trace_hybrid("text-and-pass", &TextAndPass { side: 1 }, backend::PLATFORM);
    let (shell, dir) = load_to(&trace, VoxelLadder::new(1024, 4), &device, 1024, 4);
    let _ = std::fs::remove_dir_all(&dir);
    let mut shell = shell.expect("the load comes up");
    assert_eq!(shell.budget().max_tokens, 1024);
    shell.walk_binds().expect("every fire shape binds");
}

/// A load whose least clip brings more rows than a shape of its walk asks
/// for names and binds them all: four pages of them where lanes past the
/// seats borrow theirs, more than a seat holds, and one lane a whole fire.
#[test]
fn a_clip_of_more_rows_than_its_shape_is_walked() {
    let Some(device) = device() else {
        return;
    };
    for (side, seats, top) in [(8, 2, 1024), (16, 4, 1024), (8, 2, 64)] {
        let trace = trace_hybrid("wide-pass", &TextAndPass { side }, backend::PLATFORM);
        let ladder = VoxelLadder::new(4 * side * side, 4);
        let (shell, dir) = load_to(&trace, ladder, &device, top, seats);
        let _ = std::fs::remove_dir_all(&dir);
        let mut shell = shell.unwrap_or_else(|why| panic!("{side} a side to {top} rows: {why}"));
        (shell.walk_binds())
            .unwrap_or_else(|why| panic!("{side} a side to {top} rows binds: {why}"));
    }
}
