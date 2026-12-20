use runtime::scheduler::{
    ReconfigureRefused, channel_capacity, configured_dispatch_depth, configured_frame_size,
    configured_submit_depth, reconfigure, set_frame_ceiling, set_host_cover,
};

#[test]
fn scheduler_reconfigure_every_case() {
    the_frame_size_reconfigures_up_to_its_ceiling();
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
