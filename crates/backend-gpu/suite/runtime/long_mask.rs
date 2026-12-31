//! The plane of a mask past the store's room is the arm's one: a larger takes
//! the place of a smaller, and one refused leaves the next that fits its own.
//! No device is opened.

use backend_gpu::backend::{Context, GpuApi};
use backend_gpu::books::owners;
use backend_gpu::error::Fault;
use backend_gpu::inputs::{Inputs, Laid};
use backend_gpu::named::{Facts, Named};
use poem_compiler::Budget;
use poem_exec::store::kv::Paging;

use crate::backend::Api;

const MIB: usize = 1 << 20;

#[test]
fn a_long_mask_refused_leaves_the_next_its_room() {
    let laid = Laid::lay(
        &Budget::new(4, 64),
        Paging {
            page_size: 16,
            pages_per_slot: 4,
            slots: 4,
            pages: 16,
            window: None,
        },
        1,
        (4, 0),
        1,
        0,
        None,
        false,
        &[],
        0,
        None,
        &[],
        1,
        false,
        None,
        None,
        1 << 30,
        None,
    )
    .expect("a store");
    // (room for the 8 MiB of the larger, not beside the 4 of the smaller)
    let store = laid.bytes();
    let device = Facts::roomy()
        .of_capacity(store + 10 * MIB as u64)
        .withholding(owners::INPUTS, 9 * MIB as u64);
    let held = || <Facts as Context<Named<Api>>>::books(&device).device();
    let mut inputs = Inputs::<Named<Api>>::reserve(&device, laid).expect("the store lies");
    let before = held();
    let mut seat = |mib: usize| inputs.seat_long_mask(&device, Some(&vec![1; mib * MIB]));
    assert!(seat(3).expect("a mask of 3 MiB"));
    assert!(seat(7).expect("a mask of 7 MiB, with the first gone"));
    // (16 MiB is what its size is rounded to, and what the device withholds)
    assert!(seat(9).expect("a mask of 9 MiB, at its own size"));
    for _ in 0..2 {
        seat(12).expect_err("no room for 12 MiB");
        assert_eq!(held(), before, "a refused one holds nothing");
        assert!(seat(3).expect("a mask of 3 MiB again"));
        let plane = if Api::BOOKS_HOST { 4 * MIB as u64 } else { 0 };
        assert_eq!(held(), before + plane);
    }
    // (whether one refused beside others has room by itself)
    seat(12).expect_err("no room for 12 MiB");
    let alone = [1, 9, 12].map(|mib| inputs.holds_mask(&device, mib << 20));
    assert_eq!(alone, [true, true, false]);
}

/// Refused for want of room it has not even alone, a mask is its request's to
/// shorten; with room alone, it reads as a pool short of room does, which a
/// client tries again.
#[test]
fn a_refused_mask_says_whether_it_may_land_when_sent_again() {
    for alone in [true, false] {
        let refused = Fault::LongMask {
            lane: 1,
            bytes: 12 << 20,
            alone,
            why: String::new(),
        };
        assert_eq!(refused.requests_own(), alone);
        assert_eq!(refused.to_string().contains(" exhausted: "), !alone);
    }
}
