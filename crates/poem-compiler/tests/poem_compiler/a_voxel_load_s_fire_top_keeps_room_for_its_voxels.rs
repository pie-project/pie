use poem_compiler::{voxel_fire_top, voxels_within};

/// A voxel load laid at a fire top whose working set alone passes its room
/// serves a narrower top, never below its floor, and fits its voxel rows
/// beside that one: the ceiling is not left at its floor.
#[test]
fn a_voxel_load_s_fire_top_keeps_room_for_its_voxels() {
    const MIB: u64 = 1 << 20;
    let room = 5_500 * MIB;
    let (rows_floor, tokens_floor) = (512, 4096);
    // A fire's arena grows with its tokens and hides the voxel rows below
    // its width; each row's store is paid apart.
    let bytes_at = |tokens: u32, rows: u32| {
        (u64::from(tokens) * 600 * 1024).max(u64::from(rows) * 6 * 1024)
            + u64::from(rows) * 16 * 1024
    };
    assert!(
        bytes_at(16_384, rows_floor) > room,
        "the widest top alone passes the room"
    );

    let top = voxel_fire_top(16_384, tokens_floor, room, |t| bytes_at(t, rows_floor));
    assert_eq!(top, 8_192);
    let fitted = voxels_within(room, rows_floor, |rows| bytes_at(top, rows));
    assert!(
        fitted >= 9_216,
        "a 768-square image's latent rows fit: {fitted}"
    );
    assert!(bytes_at(top, fitted) <= room);

    // Never below the floor, however short the room.
    assert_eq!(
        voxel_fire_top(16_384, tokens_floor, MIB, |t| bytes_at(t, rows_floor)),
        tokens_floor
    );
}
