#![cfg(feature = "device")]

use crate::common_dit;

use backend_cuda::record::{BodyKey, forks, walked_schedules};
use poem_compiler::{Budget, DeviceProfile, compile};

/// A fire of a bucket forks onto the side streams or runs in order by its
/// islands, which the walk's composition of the bucket need not share: the
/// walk walks both schedules wherever some fire of its bucket forks, so a
/// forked fire finds its side streams laid where the walk's composition ran
/// in order, and an in-order fire its main stream where the walk's forked.
#[test]
fn a_walk_lays_the_side_streams_a_fire_of_its_bucket_forks_onto() {
    let plan = |profile: DeviceProfile| {
        compile(&common_dit::trace(), &Budget::new(4, 64), &profile).expect("the plan bakes")
    };
    let forked = plan(DeviceProfile {
        dag_streams: true,
        ..DeviceProfile::default()
    });
    assert!(
        forked.template().iter().any(|region| region.stream != 0),
        "the plan forks a region onto a side stream"
    );
    let every = vec![0xff_u8; forked.template().len().div_ceil(8)];
    let fire = BodyKey {
        bucket: 64,
        ..BodyKey::default()
    };
    let islanded = BodyKey {
        islands: every.into(),
        ..fire.clone()
    };
    assert!(forks(&forked, &fire), "a fire of no island forks");
    assert!(
        !forks(&forked, &islanded),
        "an island in a fork group keeps a fire of the same bucket in order"
    );
    assert_eq!(
        walked_schedules(&forked, &fire),
        &[false, true],
        "the walk lays the main stream and the side streams both"
    );

    let serial = plan(DeviceProfile {
        side_streams: 0,
        dag_streams: true,
        ..DeviceProfile::default()
    });
    assert!(serial.template().iter().all(|region| region.stream == 0));
    assert_eq!(
        walked_schedules(&serial, &fire),
        &[false],
        "no side stream, one walk"
    );
}
