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
    let check = Some(backend_gpu::serve::CheckRungs::To(top));
    load_checked(trace, voxels, device, seats, check)
}

/// [`load`] of `seats` seats, its rungs those `check` lays, or where `None` a
/// served load's of 16 rows asked.
pub(super) fn load_checked(
    trace: &Trace,
    voxels: VoxelLadder,
    device: &backend::DeviceBoot,
    seats: u32,
    check: Option<backend_gpu::serve::CheckRungs>,
) -> (Result<Shell, backend_gpu::Fault>, std::path::PathBuf) {
    load_within(trace, voxels, device, seats, check, crate::gpu::share())
}

/// [`load_checked`], taking what `allowed` says of its device.
fn load_within(
    trace: &Trace,
    voxels: VoxelLadder,
    device: &backend::DeviceBoot,
    seats: u32,
    check: Option<backend_gpu::serve::CheckRungs>,
    allowed: engine::Allowance,
) -> (Result<Shell, backend_gpu::Fault>, std::path::PathBuf) {
    let top = match check {
        Some(backend_gpu::serve::CheckRungs::To(top)) => top,
        _ => 16,
    };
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
        declared: None,
        slots: seats,
        runahead: engine::runahead::Runahead::F1,
        device,
        residency: engine::load::Residency {
            device: allowed,
            ..engine::load::Residency::default()
        },
        handed: None,
        check,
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

/// A picture whose tokens are its patches, each widened to `PATCH_WIDE`
/// columns, beside a decoder that reads clips of one size.
struct PatchesAndClips;

/// The columns a patch's token is widened to: a fire of [`HELD`] of them
/// lies in one [`BINDING`], one of twice as many does not.
const PATCH_WIDE: u64 = 1 << 14;
/// The rows of the picture's fire that one binding holds.
const HELD: u32 = (BINDING / (PATCH_WIDE * 2) / 2) as u32;

impl ForwardHybrid for PatchesAndClips {
    fn states(&self) -> StateRows {
        StateRows::new()
    }

    fn forward(&self, inputs: Input) {
        inputs
            .recorder()
            .declare_switch("reading", &["paint", "decode"]);
        let arm = inputs.on(fact::switch_is("reading", "paint"));
        let x = arm.input("patches", Dtype::Bf16, InputAxis::Voxel, 1, None);
        let tokens = arm.token_grid([1, 1, 1]);
        let mut rows = conv::patchify(&x, &arm.grid(), [1, 1, 1], &tokens);
        while rows.width() < PATCH_WIDE {
            rows = gather::concat_cols(&[&rows, &rows]);
        }
        poem::output("rows", &rows, Some(&tokens));
        let arm = inputs.on(fact::switch_is("reading", "decode"));
        let x = arm.input(
            "cells",
            Dtype::Bf16,
            InputAxis::Voxel,
            4,
            Some(poem_ir::RowCount::Exact(16)),
        );
        poem::output("pixels", &elemwise::add(&x, &x), Some(&arm.grid()));
    }
}

/// What a load of [`PatchesAndClips`] lays on `device` where its widest pass
/// is `fire` rows and its default `default`: its top, its classes' rows, its
/// voxel limits, all its budgets with its paging; and the rungs it took back.
type Laid = ((u32, Vec<u32>, (u32, u32), String), Vec<u32>);

fn laid(
    device: &backend::DeviceBoot,
    name: &str,
    [fire, default]: [u32; 2],
    check: Option<backend_gpu::serve::CheckRungs>,
) -> Laid {
    let mut trace = trace_hybrid(name, &PatchesAndClips, backend::PLATFORM);
    trace.facts.fire_rows = Some(fire);
    trace.facts.default_rows = Some(default);
    // (0 rows: left to the load, which fits them to memory)
    let mut ladder = VoxelLadder::new(1, 256);
    (ladder.max_voxels, ladder.max_clips) = (0, 256);
    let (shell, dir) = load_checked(&trace, ladder, device, 4, check);
    let _ = std::fs::remove_dir_all(&dir);
    let mut shell = shell.unwrap_or_else(|why| panic!("`{name}` comes up: {why}"));
    // (every fire shape up to the top, where the backend binds them at load)
    (shell.walk_binds()).unwrap_or_else(|why| panic!("`{name}` walks its binds: {why}"));
    let rows = shell
        .budgets()
        .voxels
        .clone()
        .map(|ladder| ladder.class_rows);
    let whole = format!("{:?} {:?}", shell.budgets(), shell.paging());
    let top = shell.budget().max_tokens;
    let laid = (top, rows.unwrap_or_default(), shell.voxel_limits(), whole);
    (laid, shell.taken_back.clone())
}

/// A rung past the asked top that the device does not lay leaves nothing
/// behind: the load it falls to is the one that was offered that rung alone,
/// its voxel ceiling, each class's rows, its clips and its slots. Where it
/// lays none of them, the load is the one that was offered none.
#[test]
fn a_rung_no_binding_holds_leaves_the_load_as_the_next_narrower_alone() {
    let Some(device) = device() else {
        return;
    };
    let (two, taken) = laid(&device, "offered-two", [2 * HELD, HELD], None);
    assert_eq!(taken, [2 * HELD], "{two:?}");
    let (one, taken) = laid(&device, "offered-one", [HELD, HELD], None);
    assert!(taken.is_empty(), "{taken:?}");
    // (the picture's class, a voxel a token)
    assert_eq!((one.0, one.1.first()), (HELD, Some(&HELD)), "{one:?}");
    assert_eq!(two, one);
    leaves_the_asked_ladder(&device, "none-bound", [4 * HELD, 2 * HELD]);
}

/// The most workgroups an axis of a dispatch launches on the device of
/// [`a_rung_no_dispatch_launches_is_not_laid`]: a row mover launches one a
/// row.
const GROUPS: u32 = 256;

/// A rung whose fire launches more workgroups on an axis than the device
/// does is not laid, though every binding holds it: the load takes the next
/// narrower that launches, or the asked ladder where none does.
#[test]
fn a_rung_no_dispatch_launches_is_not_laid() {
    let Some(device) = device() else {
        return;
    };
    let device = backend::DeviceBoot {
        max_groups: Some(GROUPS),
        ..device
    };
    let (two, taken) = laid(&device, "launched-two", [2 * GROUPS, GROUPS], None);
    assert_eq!(taken, [2 * GROUPS], "{two:?}");
    let (one, taken) = laid(&device, "launched-one", [GROUPS, GROUPS], None);
    assert!(taken.is_empty(), "{taken:?}");
    assert_eq!(one.0, GROUPS, "{one:?}");
    assert_eq!(two, one);
    leaves_the_asked_ladder(&device, "none-launched", [4 * GROUPS, 2 * GROUPS]);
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
    let takes = |shell: &Shell| backend_gpu::backend::Context::books(shell.device()).takes();
    let taken = takes(&shell);
    shell.walk_binds().expect("every fire shape binds");
    // The text's rows are bound in the pool for every lane of the walk.
    let taken = takes(&shell) - taken;
    assert_eq!(taken, 0, "the walk made reservations");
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

/// A pass that takes no seat is walked as long as its rung is, though every
/// seat of the load together holds fewer rows: the walk reads no page of it.
#[test]
fn a_pass_longer_than_every_seat_lays_its_rung() {
    let Some(device) = device() else {
        return;
    };
    // (four seats of 64 rows)
    let rung = 1024;
    let mut trace = trace_hybrid("longer-pass", &TextAndPass { side: 1 }, backend::PLATFORM);
    trace.facts.fire_rows = Some(rung);
    let mut ladder = VoxelLadder::new(1, 4);
    (ladder.max_voxels, ladder.max_clips) = (0, 4);
    let (shell, dir) = load_checked(&trace, ladder, &device, 4, None);
    let _ = std::fs::remove_dir_all(&dir);
    let mut shell = shell.expect("the load comes up");
    shell.walk_binds().expect("every fire shape binds");
    assert!(shell.taken_back.is_empty(), "{:?}", shell.taken_back);
    assert_eq!(shell.budget().max_tokens, rung);
}

/// [`a_pass_longer_than_every_seat_lays_its_rung`] of loads no device is
/// opened for, at any count of seats, one of a longer context among them: a
/// fire's page tables hold the longest pass the load serves.
#[test]
fn a_pass_longer_than_every_seat_is_named_at_its_rung() {
    let stored = crate::runtime::declared_context::Stored::new(&[]);
    for (seats, context) in [(1, 64), (4, 64), (1, 256)] {
        for rung in [512, 1024, 4096] {
            let mut trace = trace_hybrid("named-pass", &TextAndPass { side: 1 }, backend::PLATFORM);
            trace.facts.fire_rows = Some(rung);
            let mut ladder = VoxelLadder::new(1, 4);
            (ladder.max_voxels, ladder.max_clips) = (0, 4);
            let device = (backend_gpu::named::Facts::roomy(), 0);
            let budget = Budget::new(seats, 16);
            let load = stored.seats_in(seats, trace, budget, Some(ladder), device, context, None);
            let named = load.expect("the load is named");
            assert_eq!(named.top, rung, "{seats} seats of {context}: {named:?}");
        }
    }
}

/// Holds a load that lays neither rung it is offered to the one offered none
/// (a check's, which lays the asked ladder alone).
fn leaves_the_asked_ladder(device: &backend::DeviceBoot, name: &str, passes: [u32; 2]) {
    let (none, taken) = laid(device, name, passes, None);
    assert_eq!(taken, passes, "{none:?}");
    let asked = Some(backend_gpu::serve::CheckRungs::To(16));
    let (plain, taken) = laid(device, &format!("{name}-asked"), passes, asked);
    assert!(taken.is_empty(), "{taken:?}");
    assert_eq!(plain.0, 16, "{plain:?}");
    assert_eq!(none, plain);
}

/// A picture its program reads in tiles past what one fire holds.
struct Tiles;

impl ForwardHybrid for Tiles {
    fn states(&self) -> StateRows {
        StateRows::new()
    }

    fn forward(&self, inputs: Input) {
        let rows = poem_ir::RowCount::Tiled {
            most: MOST,
            tile: 256,
        };
        let x = inputs.input("picture", Dtype::F32, InputAxis::Voxel, 1, Some(rows));
        poem::output("picture", &elemwise::add(&x, &x), Some(&inputs.grid()));
    }
}

/// A guest reads of a voxel input what a fire of this load carries, and so
/// cuts a larger picture: its program's most is what no fire here may hold.
#[test]
fn a_guest_is_told_the_rows_a_fire_here_carries() {
    let Some(device) = device() else {
        return;
    };
    let trace = trace_hybrid("tiles", &Tiles, backend::PLATFORM);
    let (shell, dir) = load(&trace, VoxelLadder::new(1024, 4), &device);
    let _ = std::fs::remove_dir_all(&dir);
    let shell = shell.expect("the load comes up");
    let carried: Vec<_> = (shell.classes().classes.iter())
        .filter_map(|class| class.voxel_rows)
        .collect();
    assert_eq!(carried, [1024]);
    let told = poem_ir::RowCount::Tiled {
        most: 1024,
        tile: 256,
    };
    assert_eq!(shell.inputs()[0].rows, Some(told));
}

/// A sound of at most [`HEARD`] samples a lane, a clip past it refused.
struct Heard;

const HEARD: u32 = 48;

impl ForwardHybrid for Heard {
    fn states(&self) -> StateRows {
        StateRows::new()
    }

    fn forward(&self, inputs: Input) {
        let rows = Some(poem_ir::RowCount::Most(HEARD));
        let x = inputs.input("sound", Dtype::F32, InputAxis::Voxel, 1, rows);
        poem::output("sound", &elemwise::add(&x, &x), Some(&inputs.grid()));
    }
}

/// A program states what one lane of an input reads: a load left to fit its
/// ceiling holds that of every lane it seats, so they share a fire.
#[test]
fn every_lane_a_load_seats_brings_its_most_to_one_fire() {
    let Some(device) = device() else {
        return;
    };
    let trace = trace_hybrid("heard", &Heard, backend::PLATFORM);
    let mut ladder = VoxelLadder::new(1, 4);
    (ladder.max_voxels, ladder.max_clips) = (0, 4);
    let (shell, dir) = load(&trace, ladder, &device);
    let _ = std::fs::remove_dir_all(&dir);
    let mut shell = shell.expect("the load comes up");
    assert_eq!(shell.voxel_limits(), (4, 4 * HEARD));
    shell.walk_binds().expect("every fire shape binds");
}

/// A picture whose tokens are its patches, beside a decoder of clips to
/// `decoded` rows, each [`CELL_WIDE`] columns wide: what lies in a binding is
/// the decoder's.
struct PictureAndDecoder {
    decoded: u32,
    /// The columns a picture's token is widened to.
    token_wide: u64,
    /// Those of them a token reads out, which lie beside a decode's.
    read_out: u32,
}

/// The columns of a decoder's row: [`CELLS`] rows of them and of what is made
/// of them fill one [`BINDING`].
const CELL_WIDE: u64 = 1 << 13;
const CELLS: u32 = (BINDING / (CELL_WIDE * 2) / 2) as u32;

impl ForwardHybrid for PictureAndDecoder {
    fn states(&self) -> StateRows {
        StateRows::new()
    }

    fn forward(&self, inputs: Input) {
        inputs
            .recorder()
            .declare_switch("reading", &["paint", "decode"]);
        let arm = inputs.on(fact::switch_is("reading", "paint"));
        // (as few columns as doubled come to the width stated)
        let mut read = self.token_wide;
        while read > 16 {
            read /= 2;
        }
        let x = arm.input("patches", Dtype::Bf16, InputAxis::Voxel, read as u32, None);
        let tokens = arm.token_grid([1, 1, 1]);
        let mut rows = conv::patchify(&x, &arm.grid(), [1, 1, 1], &tokens);
        while rows.width() < self.token_wide {
            rows = gather::concat_cols(&[&rows, &rows]);
        }
        poem::output("rows", &gather::slice(&rows, 0, self.read_out), None);
        let arm = inputs.on(fact::switch_is("reading", "decode"));
        let rows = Some(poem_ir::RowCount::Most(self.decoded));
        let mut x = arm.input("cells", Dtype::Bf16, InputAxis::Voxel, 4, rows);
        while x.width() < CELL_WIDE {
            x = gather::concat_cols(&[&x, &x]);
        }
        poem::output("pixels", &gather::slice(&x, 0, 4), Some(&arm.grid()));
    }
}

/// The top and the voxel ceiling of a load whose widest rung lies beside no
/// ceiling, its program drawing a default size or stating none.
fn past_the_widest(device: &backend::DeviceBoot, name: &str, drawn: bool) -> (u32, u32) {
    // (a pass of 64 rows takes 66 of the binding's 64 MiB, one of 32 half; what
    // that one reads out takes 5.5 beside a decode, more than a search leaves)
    let token_wide = 11 * BINDING / 128 / 16;
    let program = PictureAndDecoder {
        decoded: 16 * CELLS,
        token_wide,
        read_out: token_wide as u32 / 4,
    };
    let mut trace = trace_hybrid(name, &program, backend::PLATFORM);
    if drawn {
        trace.facts.fire_rows = Some(64);
        trace.facts.default_rows = Some(24);
        let cells = (trace.inputs.iter_mut()).find(|input| input.name == "cells");
        cells.expect("the decoder's input").default = Some(CELLS / 4);
    }
    let mut ladder = VoxelLadder::new(1, 4);
    (ladder.max_voxels, ladder.max_clips) = (0, 4);
    let (shell, dir) = load_to(&trace, ladder, device, 64, 4);
    let _ = std::fs::remove_dir_all(&dir);
    let mut shell = shell.unwrap_or_else(|why| panic!("`{name}` comes up: {why}"));
    shell.walk_binds().expect("every fire shape binds");
    (shell.budget().max_tokens, shell.voxel_limits().1)
}

/// Where the widest rung lies beside no ceiling, a load keeps the widest that
/// holds its program's default pass beside its default decode, at the largest
/// ceiling that rung lies at: not any rung, the decoder taking the binding.
#[test]
fn a_ceiling_leaves_the_default_pass_its_rung() {
    let Some(device) = device() else {
        return;
    };
    let (top, ceiling) = past_the_widest(&device, "default-held", true);
    assert_eq!(top, 32, "beside {ceiling} rows");
    assert!(ceiling >= CELLS / 4, "{ceiling} rows");
}

/// A program that states no default size keeps the largest ceiling any rung
/// lies beside: what it reads so, a voice to copy, is not cut for a rung.
#[test]
fn a_program_of_no_default_keeps_its_ceiling() {
    let Some(device) = device() else {
        return;
    };
    let (rung, cut) = past_the_widest(&device, "default-stated", true);
    let (top, ceiling) = past_the_widest(&device, "default-unstated", false);
    assert!(top < rung, "{top} rows, {rung} for a default size");
    assert!(ceiling > cut, "{ceiling} rows, {cut} beside {rung}");
}

/// A default between two rungs whose wider lies in no binding has a rung of
/// its own rows; one whose wider rung lies keeps its ladder, as if it stated
/// no default.
#[test]
fn a_default_between_two_rungs_is_laid_its_own() {
    let Some(device) = device() else {
        return;
    };
    let laid = |name: &str, token_wide: u64, drawn: bool| {
        let program = PictureAndDecoder {
            decoded: CELLS / 4,
            token_wide,
            read_out: 4,
        };
        let mut trace = trace_hybrid(name, &program, backend::PLATFORM);
        trace.facts.fire_rows = Some(1024);
        trace.facts.default_rows = Some(300);
        trace.facts.default_fire = drawn.then_some(poem_ir::DefaultFire {
            lanes: 1,
            patches: 256,
            voxels: 256,
            text: 44,
            streams: 0,
            decode: Some(poem_ir::Decode {
                frame: 256,
                latent: 2048,
                beside: 0,
                frames: [1, 0],
            }),
        });
        let mut ladder = VoxelLadder::new(1, 4);
        (ladder.max_voxels, ladder.max_clips) = (0, 4);
        let (shell, dir) = load_to(&trace, ladder, &device, 512, 4);
        let _ = std::fs::remove_dir_all(&dir);
        let mut shell = shell.unwrap_or_else(|why| panic!("`{name}` comes up: {why}"));
        shell.walk_binds().expect("every fire shape binds");
        // (its lanes, its ceiling, and each rung with the chunks it takes)
        let rungs = shell.pool_chunk_facts().act_chunks;
        (shell.budget().clone(), shell.voxel_limits(), rungs)
    };
    // (512 rows take 66 of the binding's 64 MiB, 384 three quarters of that)
    let wide = 11 * BINDING / 128 / 16 / 8;
    assert_eq!(laid("own-rung", wide, true).0.max_tokens, 384);
    assert_eq!(laid("own-rung-unstated", wide, false).0.max_tokens, 256);
    let held = laid("own-rung-wider", wide / 2, true);
    assert_eq!(held.0.max_tokens, 512);
    assert_eq!(held, laid("own-rung-plain", wide / 2, false));
}

/// A default between two rungs whose wider lies only where the decoder holds
/// less than the default's decode is laid its own, beside that decode.
#[test]
fn a_defaults_own_rung_comes_before_a_wider_that_draws_nothing() {
    let Some(device) = device() else {
        return;
    };
    // (47 of the binding's 64 MiB, at 28 KiB a row, beside what a pass reads
    // out: 26 of 512 rows, 19.5 of 384. Half way between what lies beside each)
    let decode = 27 * CELLS / 32;
    let program = PictureAndDecoder {
        decoded: 16 * CELLS,
        token_wide: 13 << 11,
        read_out: 13 << 11,
    };
    let mut trace = trace_hybrid("own-rung-first", &program, backend::PLATFORM);
    trace.facts.fire_rows = Some(1024);
    trace.facts.default_rows = Some(300);
    trace.facts.default_fire = Some(poem_ir::DefaultFire {
        lanes: 1,
        patches: 256,
        voxels: 256,
        text: 44,
        streams: 0,
        decode: Some(poem_ir::Decode {
            frame: 256,
            latent: 2048,
            beside: 0,
            frames: [1, 0],
        }),
    });
    let cells = (trace.inputs.iter_mut()).find(|input| input.name == "cells");
    cells.expect("the decoder's input").default = Some(decode);
    let mut ladder = VoxelLadder::new(1, 4);
    (ladder.max_voxels, ladder.max_clips) = (0, 4);
    let (shell, dir) = load_to(&trace, ladder, &device, 512, 4);
    let _ = std::fs::remove_dir_all(&dir);
    let mut shell = shell.expect("the load comes up");
    shell.walk_binds().expect("every fire shape binds");
    let (top, ceiling) = (shell.budget().max_tokens, shell.voxel_limits().1);
    assert_eq!(top, 384, "beside {ceiling} rows");
    assert!(ceiling >= decode, "{ceiling} rows of {decode}");
}

/// A picture's pass of 64 rows past one binding beside the decoder of its
/// clips, drawn at 24 rows and a quarter of what one binding decodes.
fn wide_picture() -> Trace {
    let token_wide = 11 * BINDING / 128 / 16;
    let program = PictureAndDecoder {
        decoded: 16 * CELLS,
        token_wide,
        read_out: token_wide as u32 / 4,
    };
    let mut trace = trace_hybrid("wide-picture", &program, backend::PLATFORM);
    (trace.facts.fire_rows, trace.facts.default_rows) = (Some(64), Some(24));
    let cells = (trace.inputs.iter_mut()).find(|input| input.name == "cells");
    cells.expect("the decoder's input").default = Some(CELLS / 4);
    trace
}

/// A device that serves a program is not refused it for having more memory:
/// a pool that takes all the rest leaves room for what is laid beside it.
#[test]
fn a_larger_device_is_refused_nothing_a_smaller_serves() {
    let small = PictureAndDecoder {
        decoded: CELLS / 4,
        token_wide: 11 << 12,
        read_out: 4,
    };
    let mut small = trace_hybrid("small-picture", &small, backend::PLATFORM);
    (small.facts.fire_rows, small.facts.default_rows) = (Some(1024), Some(300));
    let stored = crate::runtime::declared_context::Stored::new(&[]);
    for (trace, asked, bindings, sizes) in [
        (wide_picture(), 64, [32, 48, 64u64], (24..128).step_by(4)),
        (small, 512, [64, 96, 128], (104..224).step_by(4)),
    ] {
        for binding in bindings {
            let mut served = false;
            for mib in sizes.clone() {
                let mut ladder = VoxelLadder::new(1, 4);
                (ladder.max_voxels, ladder.max_clips) = (0, 4);
                let device = (backend_gpu::named::Facts::roomy().of_capacity(mib << 20))
                    .of_binding(binding << 20);
                let budget = Budget::new(4, asked);
                let load =
                    stored.seats_of(trace.clone(), budget, Some(ladder), (device, 0), 64, None);
                match load {
                    Ok(_) => served = true,
                    Err(why) => assert!(!served, "{binding} of {mib} MiB: {why}"),
                }
            }
            assert!(served, "{binding} MiB a binding");
        }
    }
}

/// The top and the voxel ceiling of a load of [`PictureAndDecoder`] asked
/// `asked` rows, its program's widest pass `fire` where it states one.
fn kept(
    device: &backend::DeviceBoot,
    name: &str,
    program: &PictureAndDecoder,
    asked: u32,
    fire: Option<u32>,
) -> (u32, u32) {
    let mut trace = trace_hybrid(name, program, backend::PLATFORM);
    trace.facts.fire_rows = fire;
    trace.facts.default_rows = fire.map(|_| asked / 2);
    let mut ladder = VoxelLadder::new(1, 4);
    (ladder.max_voxels, ladder.max_clips) = (0, 4);
    let check = (fire.is_none()).then_some(backend_gpu::serve::CheckRungs::To(asked));
    let (shell, dir) = load_checked(&trace, ladder, device, 4, check);
    let _ = std::fs::remove_dir_all(&dir);
    let mut shell = shell.unwrap_or_else(|why| panic!("`{name}` comes up: {why}"));
    shell.walk_binds().expect("every fire shape binds");
    (shell.budget().max_tokens, shell.voxel_limits().1)
}

/// Where the clips of four lanes in one fire leave the widest rung no room,
/// they give way to it down to one lane's; they do not where the rung lies
/// beside them, or beside one lane's no more.
#[test]
fn the_widest_rung_comes_before_the_clips_of_more_lanes() {
    let Some(device) = device() else {
        return;
    };
    // (four lanes' take 49 of the binding's 64 MiB, at 28 KiB a row: as many
    // of them share a fire as a device's own kernels leave room for)
    let clip = 7 * CELLS / 32;
    let top = |name: &str, token_wide: u64, read_out: u32| {
        let program = PictureAndDecoder {
            decoded: clip,
            token_wide,
            read_out,
        };
        kept(&device, name, &program, 64, None)
    };
    // (what 64 rows read out takes 20: the 44 left hold three lanes' clips of
    // 448 rows, and not four)
    let (rung, rows) = top("clips-give-way", 10 << 14, 10 << 14);
    assert!(
        rung == 64 && rows >= clip && rows < 4 * clip,
        "{rows} rows beside {rung}"
    );
    let (rung, rows) = top("clips-beside", 1 << 14, 4);
    assert!(rung == 64 && rows > clip, "{rows} rows beside {rung}");
    // (64 rows take 66 themselves)
    let (rung, rows) = top("clips-in-vain", 11 * BINDING / 128 / 16, 4);
    assert!(rung == 32 && rows > clip, "{rows} rows beside {rung}");
}

/// A rung past the asked top that does not lie at the ceiling fitted to
/// memory is kept at a little lower one; one that would take more of it than
/// it is worth is given back, and the ceiling is as if it were never offered.
#[test]
fn a_ceiling_is_lowered_a_little_for_a_rung_past_the_asked_top() {
    let Some(device) = device() else {
        return;
    };
    let laid = |name: &str, read_out: u32, fire: Option<u32>| {
        let program = PictureAndDecoder {
            decoded: 16 * CELLS,
            token_wide: 10 << 13,
            read_out,
        };
        kept(&device, name, &program, 16, fire)
    };
    // (what 128 rows read out: 4 MiB of the binding's 64, or 20)
    let (cheap, dear) = (1 << 14, 10 << 13);
    let (top, whole) = laid("past-unoffered", cheap, None);
    assert_eq!(top, 16);
    let (top, lowered) = laid("past-cheap", cheap, Some(128));
    assert_eq!(top, 128, "{lowered} rows of {whole}");
    assert!(
        lowered < whole && lowered >= whole - whole / 4,
        "{lowered} rows of {whole}"
    );
    let whole = laid("past-dear-unoffered", dear, None);
    assert_eq!(laid("past-dear", dear, Some(128)), whole);
}

/// The same where memory is what is short, whatever one binding holds, fitted
/// to stated devices with none open: on some the rung is kept at a lower
/// ceiling, on none at less than three quarters of the one it is offered
/// beside, and where it is given back the load is as if never offered it.
#[test]
fn a_ceiling_is_lowered_a_little_where_a_rung_leaves_it_less_memory() {
    let program = PictureAndDecoder {
        decoded: 16 * CELLS,
        token_wide: 10 << 13,
        read_out: 1 << 14,
    };
    let stored = crate::runtime::declared_context::Stored::new(&[]);
    let mut lowered = 0;
    for mib in (32..512).step_by(16) {
        let load = |fire: Option<u32>| {
            let mut trace = trace_hybrid("past-memory", &program, backend::PLATFORM);
            // (a pass of the asked top offers no rung past it)
            trace.facts.fire_rows = Some(fire.unwrap_or(16));
            trace.facts.default_rows = Some(8);
            let mut ladder = VoxelLadder::new(1, 4);
            (ladder.max_voxels, ladder.max_clips) = (0, 4);
            let device = backend_gpu::named::Facts::roomy().of_capacity(mib << 20);
            stored.seats_of(
                trace,
                Budget::new(4, 16),
                Some(ladder),
                (device, 0),
                64,
                None,
            )
        };
        let Ok(alone) = load(None) else { continue };
        let beside = load(Some(128)).unwrap_or_else(|why| panic!("{mib} MiB: {why}"));
        if beside.top == 128 {
            let (kept, whole) = (u64::from(beside.voxels), u64::from(alone.voxels));
            assert!(kept * 4 >= whole * 3, "{mib} MiB: {kept} rows of {whole}");
            lowered += u32::from(kept < whole);
        } else {
            assert_eq!(
                (beside.top, beside.voxels),
                (alone.top, alone.voxels),
                "{mib} MiB"
            );
        }
    }
    // (books that hold no host buffer count nothing of what the rung reads
    // out: the half of the room no ceiling takes is enough for it)
    if <backend::Api as backend_gpu::backend::GpuApi>::BOOKS_HOST {
        assert!(lowered > 0, "some device keeps the rung at a lower ceiling");
    }
}

/// An encoder of pictures of one size, [`SEEN`] a side, `wide` columns a
/// pixel, whose tokens are their patches, beside a reading of a memory of
/// many more rows than a picture has patches.
struct PictureAndMemory {
    wide: u64,
}

const SEEN: u32 = 64;
/// The rows of the memory's pass, past the asked top.
const REMEMBERED: u32 = 1024;

impl ForwardHybrid for PictureAndMemory {
    fn states(&self) -> StateRows {
        StateRows::new()
    }

    fn forward(&self, inputs: Input) {
        inputs
            .recorder()
            .declare_switch("reading", &["see", "remember"]);
        let widened = |mut x: poem::Value, wide: u64| {
            while x.width() < wide {
                x = gather::concat_cols(&[&x, &x]);
            }
            gather::slice(&x, 0, 1)
        };
        let arm = inputs.on(fact::switch_is("reading", "see"));
        let x = arm.input("pixels", Dtype::Bf16, InputAxis::Voxel, 4, None);
        let tokens = arm.token_grid(PATCH);
        let rows = conv::patchify(&widened(x, self.wide), &arm.grid(), PATCH, &tokens);
        poem::output("rows", &gather::slice(&rows, 0, 1), Some(&tokens));
        let arm = inputs.on(fact::switch_is("reading", "remember"));
        let x = arm.input("memory", Dtype::Bf16, InputAxis::Row, 4, None);
        poem::output("read", &widened(x, 1 << 13), None);
    }
}

/// A rung that lies in no binding beside as many pictures as its tokens are
/// the patches of carries fewer of them, as many as leave it room, where the
/// encoder reads one size; one with room for all keeps them, and a program
/// that states no such size has its ceiling lowered to what leaves it room.
#[test]
fn a_rung_carries_fewer_pictures_of_one_size() {
    let Some(device) = device() else {
        return;
    };
    let picture = SEEN * SEEN;
    let laid = |name: &str, wide: u64, one_size: bool| {
        let mut trace = trace_hybrid(name, &PictureAndMemory { wide }, backend::PLATFORM);
        trace.facts.fire_rows = Some(REMEMBERED);
        let pixels = (trace.inputs.iter_mut()).find(|input| input.name == "pixels");
        pixels.expect("the picture").grid = one_size.then_some([SEEN, SEEN]);
        let mut ladder = VoxelLadder::new(1, 256);
        (ladder.max_voxels, ladder.max_clips) = (0, 256);
        let (shell, dir) = load_checked(&trace, ladder, &device, 4, None);
        let _ = std::fs::remove_dir_all(&dir);
        let mut shell = shell.unwrap_or_else(|why| panic!("`{name}` comes up: {why}"));
        shell.walk_binds().expect("every fire shape binds");
        (shell.budget().max_tokens, shell.voxel_limits().1)
    };
    // (64 pictures, the patches of 1,024 tokens: 2 MiB each and what they are
    // made of, past the binding's 64; or an eighth of that)
    let every = REMEMBERED * PATCH.iter().product::<u32>();
    let (top, seen) = laid("seen-wide", 256, true);
    assert_eq!(top, REMEMBERED, "{seen} voxels");
    assert_eq!(seen % picture, 0);
    assert!(
        seen > picture && seen < every,
        "{} pictures",
        seen / picture
    );
    assert_eq!(laid("seen-narrow", 32, true), (REMEMBERED, every));
    let (top, seen) = laid("seen-any-size", 256, false);
    assert_eq!(top, REMEMBERED, "{seen} voxels");
    assert!(seen >= picture && seen < every, "{seen} voxels");
}

/// A picture's pass beside a decoder that may be read in tiles, whose rows
/// fill the binding, and an encoder of whole references of few columns.
struct DrawnAndRead {
    /// The least a pass of the encoder reads.
    whole: u32,
}

impl ForwardHybrid for DrawnAndRead {
    fn states(&self) -> StateRows {
        StateRows::new()
    }

    fn forward(&self, inputs: Input) {
        inputs
            .recorder()
            .declare_switch("reading", &["paint", "decode", "encode"]);
        let arm = inputs.on(fact::switch_is("reading", "paint"));
        let x = arm.input("patches", Dtype::Bf16, InputAxis::Voxel, 4, None);
        let tokens = arm.token_grid([1, 1, 1]);
        let rows = conv::patchify(&x, &arm.grid(), [1, 1, 1], &tokens);
        poem::output("rows", &elemwise::add(&rows, &rows), Some(&tokens));
        let tiled = |tile| {
            let most = 16 * CELLS;
            Some(poem_ir::RowCount::Tiled { most, tile })
        };
        let arm = inputs.on(fact::switch_is("reading", "decode"));
        let mut x = arm.input("cells", Dtype::Bf16, InputAxis::Voxel, 4, tiled(64));
        while x.width() < CELL_WIDE {
            x = gather::concat_cols(&[&x, &x]);
        }
        poem::output("pixels", &gather::slice(&x, 0, 4), Some(&arm.grid()));
        let arm = inputs.on(fact::switch_is("reading", "encode"));
        let x = arm.input(
            "picture",
            Dtype::Bf16,
            InputAxis::Voxel,
            4,
            tiled(self.whole),
        );
        poem::output("latents", &elemwise::add(&x, &x), Some(&arm.grid()));
    }
}

/// The top, and the rows of the decoder and of the encoder, of a load of
/// [`DrawnAndRead`] on `device`, taking what `allowed` says of it.
fn drawn_and_read(
    device: &backend::DeviceBoot,
    name: &str,
    whole: u32,
    allowed: engine::Allowance,
) -> (u32, u64, u64) {
    let mut trace = trace_hybrid(name, &DrawnAndRead { whole }, backend::PLATFORM);
    trace.facts.fire_rows = Some(64);
    trace.facts.default_rows = Some(24);
    let mut ladder = VoxelLadder::new(1, 4);
    (ladder.max_voxels, ladder.max_clips) = (0, 4);
    let check = Some(backend_gpu::serve::CheckRungs::To(64));
    let (shell, dir) = load_within(&trace, ladder, device, 4, check, allowed);
    let _ = std::fs::remove_dir_all(&dir);
    let mut shell = shell.unwrap_or_else(|why| panic!("`{name}` comes up: {why}"));
    shell.walk_binds().expect("every fire shape binds");
    let rows = |output: &str| {
        let classes = shell.classes().classes;
        let class =
            (classes.iter()).find(|class| class.outputs.iter().any(|out| out.name == output));
        class.and_then(|class| class.voxel_rows).expect("the class")
    };
    (shell.budget().max_tokens, rows("pixels"), rows("latents"))
}

/// An encoder keeps the whole reference a pass of it must read, past the
/// ceiling the decoder beside it leaves, and takes neither the rung nor the
/// decoder's own rows for it: where that decoder fills one binding, and where
/// memory alone bounds it and the ceiling fitted to it lies at once.
#[test]
fn a_reference_is_read_whole_beside_a_decoder_that_leaves_it_less() {
    use backend_gpu::serve::Serve;
    let Some(bound) = device() else {
        return;
    };
    let share = crate::gpu::share();
    // (what the device holds once open is gone of any budget; of the rest half
    // is a fire's, 3,072 of the decoder's rows, under the binding of any)
    let roomy = crate::gpu::device_boot();
    let (open, _) = backend::Api::open(&roomy, share, None).expect("the device opens");
    let taken = open.capacity() - open.left();
    drop(open);
    let tight = engine::Allowance {
        budget: Some(taken + (192 << 20)),
    };
    for (how, device, allowed) in [("binding", &bound, share), ("memory", &roomy, tight)] {
        let laid = |whole| drawn_and_read(device, &format!("{how}-{whole}"), whole, allowed);
        let (top, decodes, reads) = laid(64);
        assert!(reads < u64::from(4 * CELLS), "{how}: {reads} rows already");
        let read = (top, decodes, u64::from(4 * CELLS));
        assert_eq!(laid(4 * CELLS), read, "{how}");
    }
}
