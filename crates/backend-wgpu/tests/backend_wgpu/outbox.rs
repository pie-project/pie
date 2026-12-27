//! The readback buffers guest passes land through: a stage that reads back
//! more than the load's hold has one made for it, and a frame takes the
//! least that holds what it reads back.

use backend_wgpu::api::DeviceBoot;
use backend_wgpu::device::{Buffer, Context, Memory};
use backend_wgpu::guest::outbox::Pool;

#[test]
fn a_stage_that_reads_back_more_than_the_loads_buffers_has_one_made() {
    let bound = Context::bind(&DeviceBoot::default(), engine::Allowance::WHOLE);
    let Ok(device) = bound else {
        eprintln!("not asked: {:?}", bound.err());
        return;
    };
    let owner = backend_gpu::books::owners::GUEST;
    let base = Buffer::with(&device, 4096, Memory::Readback, owner).expect("a buffer");
    let pool = Pool::new(vec![base]);
    assert!(pool.take(10_000).is_err(), "refused, never waited for");
    for bytes in [10_000, 5_000, 20_000] {
        pool.make_room(&device, bytes).expect("a wider buffer");
    }
    let wide = pool.take(20_000).expect("the wide one");
    assert_eq!(wide.reserve(20_000).expect("its bytes"), 0);
    let least = pool.take(4).expect("the load's own");
    assert_eq!(least.left(), 4096);
    drop(wide);
    assert_eq!(
        pool.take(5_000).expect("the one wide buffer").left(),
        20_000
    );
}
