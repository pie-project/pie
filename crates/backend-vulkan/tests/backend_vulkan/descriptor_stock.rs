//! The descriptor pools a load stocks before it serves hold the sets its
//! fires take, on a device whose pools hold a few: a small program's fire
//! then takes many of them, as a large one's does of the device's own.

use backend_gpu::serve::Serve as _;

use crate::backend::{Api, DeviceBoot};
use crate::fills_verified::answer_alike;
use crate::model_logits::{CONTEXT, DENSE, PAGE, fixture, load_on};

#[test]
fn a_load_stocks_the_pools_a_fire_of_more_sets_than_one_holds_takes() {
    let fixture = fixture(DENSE, None);
    let whole = crate::gpu::fires_stated(DeviceBoot {
        measure: engine::rates::Measuring::Skip,
        ..crate::gpu::device_boot()
    });
    let few = DeviceBoot {
        sets_per_pool: Some(8),
        ..whole.clone()
    };
    let residency = engine::load::Residency::default();
    let runahead = engine::runahead::Runahead::F1;
    let (Some(mut own), Some(mut stocked)) = (
        load_on(&fixture, PAGE, CONTEXT, &whole, residency.clone(), runahead),
        load_on(&fixture, PAGE, CONTEXT, &few, residency, runahead),
    ) else {
        return;
    };
    Api::serving(&mut stocked).expect("the pools are stocked");
    let (stock, lent, _) = stocked.device().descriptor_pools();
    assert_eq!(lent, 0);
    // (rows a software device's fire top holds)
    for rows in [3, 1, 4, 3, 1] {
        answer_alike(&fixture, "stocked", rows, [&mut stocked, &mut own]);
    }
    let most = stocked.device().most_descriptor_pools();
    assert!(most > 1, "a fire took one pool: nothing was asked");
    let (free, lent, kept) = stocked.device().descriptor_pools();
    assert_eq!(
        free + lent - kept,
        stock,
        "a frame made a pool while serving"
    );
}
