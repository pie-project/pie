use runtime::scheduler::{
    ReconfigureRefused, channel_capacity, configured_dispatch_depth, configured_frame_size,
    configured_submit_depth, host_cover, reconfigure, set_frame_ceiling, set_host_cover,
    set_ring_cells,
};

#[test]
fn scheduler_reconfigure_every_case() {
    the_frame_size_reconfigures_up_to_its_ceiling();
    a_cover_is_held_to_the_engines_rings();
}

/// A cover of 35 (one busy turnaround's) at two frames in flight of two
/// rows asks a channel of 75; held to a 64-cell ring it takes 63, and a
/// frame size whose frames alone are past the ring is refused. An engine
/// stating no bound takes the cover as set.
fn a_cover_is_held_to_the_engines_rings() {
    reconfigure(2).expect("back to two rows a frame");
    set_host_cover(35);
    set_ring_cells(None);
    assert_eq!(channel_capacity(), 75, "no bound: the cover as set");
    set_ring_cells(Some(64));
    assert_eq!(host_cover(), 29);
    assert_eq!(channel_capacity(), 63, "a ring of 64 cells, all of them");
    reconfigure(4).expect("four rows a frame fit");
    assert_eq!(channel_capacity(), 61);
    set_frame_ceiling(64);
    assert_eq!(
        reconfigure(32),
        Err(ReconfigureRefused::PastRing {
            asked: 32,
            cells: 64
        }),
        "two frames of 32 rows take 65 cells"
    );
    reconfigure(31).expect("two frames of 31 rows take 64");
    assert_eq!(host_cover(), 0);
    assert_eq!(channel_capacity(), 63);
    set_ring_cells(None);
    reconfigure(1).expect("back to one row a frame");
}

fn the_frame_size_reconfigures_up_to_its_ceiling() {
    // the cover the load measures; three frames here
    set_host_cover(3);
    assert_eq!(configured_frame_size(), 2, "default k");
    assert_eq!(configured_dispatch_depth(), 2, "default horizon");
    assert_eq!(configured_submit_depth(), 5, "default window");
    assert_eq!(channel_capacity(), 11, "5 frames x k=2, plus the margin");

    set_frame_ceiling(4);
    assert_eq!(
        reconfigure(5),
        Err(ReconfigureRefused::PastCeiling {
            asked: 5,
            ceiling: 4
        }),
        "a frame size past the load's is refused by name"
    );
    reconfigure(4).expect("idle runtime accepts a new frame size");
    assert_eq!(configured_frame_size(), 4);
    assert_eq!(
        configured_dispatch_depth(),
        2,
        "the depth is the engines', unchanged"
    );
    assert_eq!(configured_submit_depth(), 5);
    assert_eq!(channel_capacity(), 21);

    reconfigure(1).expect("second round");
    assert_eq!(configured_frame_size(), 1);
    assert_eq!(configured_dispatch_depth(), 2);
}
