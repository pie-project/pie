use poem_compiler::{Budget, Budgets, CompiledModel, DeviceProfile, VoxelLadder, compile_axes};
use poem_exec::feeds::{Feeds, guest_passes, least_seat, voxel_seats};

const MIB: u64 = 1 << 20;
const CHUNK: u64 = 15_466_496;
/// A lane's tables hold a row's address.
const ROW: u64 = 8;

/// What one guest over `frames` holds of the pool in a pass that binds `read`
/// values a frame and takes `made` of them in `rows`: each of 4 bytes, a ring it
/// binds of two cells, an answer's cell, its scratch, and its rows' addresses.
fn pass(frames: u64, (read, made, rows): (u64, u64, u64)) -> u64 {
    frames * (4 * (2 * read + 2 * made) + ROW * rows)
}

/// Whatever a load of a program that speaks seats, from a budget near the
/// least one speaks at up, the pool beside its fires holds one guest that uses the longest
/// clip seated, as the speech driver binds and takes each part's: kokoro's seat
/// took all of 4 GiB, and every request waited for room no other held.
#[test]
fn a_seat_leaves_its_guest_room() {
    // (prosody, source and vocoder, by the frame; a latent's sound)
    let kokoro = [
        (512 + 128, 2 + 2, 4),
        (600 * 9, 600, 600),
        (512 + 2 + 2 + 128 + 120 * 22, 2 * 120 * 11, 240),
    ];
    let budgets = [900, 2048, 4096, 7168];
    leaves("kokoro-bf16-kv-bf16", 186, "aligned", &kokoro, &budgets);
    leaves(
        "omnivoice-audio-clip-bf16-kv-bf16",
        1229,
        "latents",
        &[(256, 960, 960)],
        &[16_384, 24_576],
    );
}

/// [`a_seat_leaves_its_guest_room`] of program `name`, `weights` MiB, its frames
/// those of input `clip`.
fn leaves(name: &str, weights: u64, clip: &str, passes: &[(u64, u64, u64)], budgets: &[u64]) {
    let trace = poem_compiler::testing::deployment(name).trace(poem_ir::Platform::Cuda);
    let ladder = VoxelLadder::of(&trace, None, None, 1).expect("it reads clips");
    let plan_at = |ladder: VoxelLadder| {
        let budgets = Budgets::of(Budget::new(64, 512)).with_voxels(ladder);
        compile_axes(&trace, &budgets, &DeviceProfile::default()).expect("compiles")
    };
    let first = plan_at(ladder.clone().at(512));
    let needs = poem_exec::feeds::voxel_needs(&trace, &first);
    // Every class at one share, of 1024, of what its program states of it.
    let seated = |share: u64| -> CompiledModel {
        let rows = (0..first.classes.classes.len()).map(|class| {
            let need = needs.iter().find(|need| need.class == class);
            let Some(most) = need.and_then(|need| Some(need.need?.voxels(512, 1))) else {
                return 0;
            };
            let (n, d) = first.voxel_growth.get(class).copied().unwrap_or((1, 1));
            let voxels = if most <= 512 {
                most
            } else {
                most * share / 1024
            };
            u32::try_from((voxels.max(1) * u64::from(n)).div_ceil(u64::from(d))).unwrap()
        });
        plan_at(ladder.clone().at(1).with_class_rows(rows.collect()))
    };
    let guest = |plan: &CompiledModel| {
        let passes = guest_passes(&trace, plan, 512, 16).expect("its outputs have widths");
        (passes.iter().map(|pass| pass.chunks(CHUNK, ROW)).max()).unwrap_or(0) * CHUNK
    };
    for budget in budgets {
        // (the process's own, the weights and one working set, a chunk of each
        // guest shape in it)
        let room = (budget * MIB).saturating_sub((288 + 64 + weights) * MIB);
        let fits = |plan: &CompiledModel| 3 * CHUNK + plan.arena_bytes() + guest(plan) <= room;
        let (mut held, mut past) = (0, 1025);
        while past - held > 1 {
            let mid = u64::midpoint(held, past);
            if fits(&seated(mid)) {
                held = mid;
            } else {
                past = mid;
            }
        }
        let plan = seated(held.max(1));
        let seats = voxel_seats(&trace, &plan, &Feeds::of(&trace, &plan));
        let (id, frames) = (seats.iter().copied())
            .filter(|&(id, _)| trace.inputs[id as usize].name == clip)
            .min_by_key(|&(_, seat)| seat)
            .expect("its frames");
        let least = least_seat(&trace.facts, id, u32::MAX);
        let pool = room.saturating_sub(plan.arena_bytes());
        println!(
            "{name} at {budget} MiB: {frames} frames, a pool of {} MiB",
            pool / MIB
        );
        assert!(
            held > 0 && frames >= least,
            "{name} at {budget} MiB: {frames} frames"
        );
        let asks = passes.iter().map(|&of| pass(frames, of)).max().unwrap_or(0);
        assert!(
            asks + CHUNK <= pool,
            "{name} at {budget} MiB: {frames} frames ask {} MiB of a pool of {}",
            asks / MIB,
            pool / MIB
        );
    }
}
