//! A voxel load's rows: each voxel class carries the rows of its own fit, and the token top is
//! split from them by the voxels its patchified tokens need, not taken first.

use poem_compiler::arena::{carve_growth, voxel_ceilings, voxels_for_patches};
use poem_compiler::{
    SCALE_PROBES, VoxelLadder, scale_within, split_tokens_and_voxels, voxels_within,
};
use poem_ir::ClassSet;

// Wan's denoiser reads its latent at growth 1; its VAE decode grows each latent voxel 256-fold
// (4 frames of 8x8 pixels); its text encoder reads no voxels. Held to one rung, the decode carries
// 1/256 of the denoiser's rows. Fitted each to its own cost, the decode's rows are its own: the
// cheap class (growth 1) still carries more voxels in than the expensive one (growth 256), each
// as many as its own rows leave, and the text class none.
#[test]
fn a_cheap_class_carries_more_voxel_rows_than_an_expensive_one() {
    let growth = [(1, 1), (256, 1), (1, 1)];
    let reads = ClassSet::of(vec![0, 1]);
    let one_rung = carve_growth(&growth, Some(&VoxelLadder::new(1 << 20, 4)));
    assert_eq!(
        voxel_ceilings(&one_rung, &reads, 1 << 20),
        [Some(1 << 20), Some(1 << 12), None]
    );
    // The denoiser fitted 2^17 rows, the decode 2^22 (its pixels): the fire's widest is the
    // decode's, and the denoiser's values carve at its own rows, not the decode's.
    let ladder = VoxelLadder::new(0, 4).with_class_rows(vec![1 << 17, 1 << 22, 0]);
    assert_eq!(ladder.max_voxels, 1 << 22);
    let carved = carve_growth(&growth, Some(&ladder));
    assert_eq!(
        carved[0],
        (32, 1),
        "the denoiser grows its input to its own rows"
    );
    assert_eq!(carved[1], (256, 1));
    let ceilings = voxel_ceilings(&carved, &reads, ladder.max_voxels);
    assert_eq!(ceilings, [Some(1 << 17), Some(1 << 14), None]);
    assert!(ceilings[0] > ceilings[1]);
    // A rung under the growth still seats a voxel.
    assert_eq!(voxel_ceilings(&growth, &reads, 16)[1], Some(1));
}

// wan2 on the L40S took its token top first (65536 rows, 23 GiB of the 15 GiB share) and left the
// voxel rung its floor, 512 rows: no clip's denoise fit. Split jointly, the top is the widest
// whose fire leaves its patchified class the voxels its patches need, and both stay nonzero; a
// text-only token class asks nothing of the voxels.
#[test]
fn a_token_and_voxel_load_splits_its_room_between_them() {
    let rungs: Vec<u32> = (9..=16).map(|p| 1u32 << p).collect();
    // One patchified class (patches of 1x2x2 voxels at growth 1) and one text-only class.
    let classes: [(Option<u32>, (u32, u32)); 2] = [(Some(4), (1, 1)), (None, (1, 1))];
    assert_eq!(voxels_for_patches(1024, 4, (1, 1)), 4096);
    // A room of 1 GiB: a token row takes 64 KiB, a voxel row 16 KiB.
    let room: u64 = 1 << 30;
    let fit = |tokens: u32| {
        u32::try_from(room.saturating_sub(u64::from(tokens) << 16) >> 14).unwrap_or(u32::MAX)
    };
    let holds = |tokens: u32| {
        classes.iter().all(|(patch, growth)| {
            patch.is_none_or(|volume| {
                u64::from(fit(tokens)) >= voxels_for_patches(tokens, volume, *growth)
            })
        })
    };
    let tokens = split_tokens_and_voxels(&rungs, holds).expect("a rung");
    let voxels = fit(tokens);
    assert!(tokens > 0 && voxels > 0, "{tokens} tokens, {voxels} voxels");
    assert!(u64::from(voxels) >= voxels_for_patches(tokens, 4, (1, 1)));
    assert!(!holds(tokens * 2), "the top is the widest that holds");
    // Tokens first took the widest rung the room holds and left the voxels nothing.
    assert_eq!(fit(1 << 14), 0);
    // A load of text-only token classes holds at every rung: its widest, as before.
    let text_only = |_| classes[1].0.is_none();
    assert_eq!(split_tokens_and_voxels(&rungs, text_only), Some(1 << 16));
}

// A room the tokens exhausted holds not even the floor (a clip a lane): the rung is its floor, the
// least a load seats, and a split whose every rung leaves no room falls to the narrowest rung.
#[test]
fn a_room_exhausted_before_the_floor_leaves_the_floor() {
    let bytes = |rows: u32| (1u64 << 30) + (u64::from(rows) << 14);
    assert_eq!(voxels_within(1 << 29, 512, bytes), 512);
    let fitted = voxels_within(1 << 31, 512, bytes);
    assert!(
        bytes(fitted) <= 1 << 31 && bytes(fitted + fitted / 8) > 1 << 31,
        "{fitted}"
    );
    assert_eq!(
        split_tokens_and_voxels(&[512, 1024, 2048], |_| false),
        Some(512)
    );
    assert_eq!(split_tokens_and_voxels(&[], |_| true), None);
    // Classes fitted apart that pass the room together take one scale: the widest that fits,
    // short of it by no more than a probe, never a fixed step's undershoot.
    let classes = [(1u64 << 18, 1u64 << 13), (1 << 12, 1 << 20)];
    let together = |s: f64| {
        (1u64 << 30)
            + classes
                .iter()
                .map(|&(rows, cost)| (rows as f64 * s) as u64 * cost)
                .sum::<u64>()
    };
    let room = 3u64 << 30;
    let s = scale_within(room, together);
    let probe = 1.0 / f64::from(1u32 << SCALE_PROBES);
    assert!(together(s) <= room, "{s} fits");
    assert!(
        together(s + probe) > room,
        "{s} is within a probe of the widest that fits"
    );
    assert_eq!(
        scale_within(1 << 40, together),
        1.0,
        "classes that fit together keep their rows"
    );
    assert_eq!(
        scale_within(1 << 29, together),
        0.0,
        "an exhausted room leaves each its floor"
    );
}

// A class growing its input 256-fold, fitted 16,800,001 rows beside a widest class of
// 33,554,431: its carve growth is 256 * 33,554,431 / 16,800,001, past u32 in both terms with no
// common factor. Clamped to u32::MAX it admitted 131,250 input voxels where its rows hold 65,625,
// and a fire of them wrote 33.6M rows into values carved for 33.55M.
#[test]
fn a_carve_growth_past_u32_admits_no_more_than_its_rows_hold() {
    let growth = [(1, 1), (256, 1)];
    let reads = ClassSet::of(vec![0, 1]);
    let ladder = VoxelLadder::new(0, 4).with_class_rows(vec![33_554_431, 16_800_001]);
    let carved = carve_growth(&growth, Some(&ladder));
    let ceilings = voxel_ceilings(&carved, &reads, ladder.max_voxels);
    assert_eq!(ceilings[1], Some(16_800_001 / 256), "{carved:?}");
    assert!(ceilings[1].unwrap_or(0) * 256 <= 16_800_001);
    // A denominator under the scale (a class of 1 row growing 8192-fold beside 600,000): held at 1,
    // not 0, and the class is ceiled as exactly: under one voxel, the one a rung seats.
    let ladder = VoxelLadder::new(0, 4).with_class_rows(vec![600_000, 1]);
    let carved = carve_growth(&[(1, 1), (8192, 1)], Some(&ladder));
    assert_eq!(
        voxel_ceilings(&carved, &reads, ladder.max_voxels)[1],
        Some(1),
        "{carved:?}"
    );
}
