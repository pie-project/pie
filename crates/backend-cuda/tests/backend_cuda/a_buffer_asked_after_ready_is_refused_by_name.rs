#![cfg(feature = "device")]
//! Nothing on the serving path allocates: once a thread's load serves, a
//! device buffer asked on it is refused by its caller's name, never made,
//! and the same thread laying a load again makes its own.

use backend_cuda::device::{Buffer, Context, alloc};

#[test]
fn a_buffer_asked_after_ready_is_refused_by_name() {
    if !crate::common::require_device() {
        return;
    }
    let _context = Context::bind(0, None).expect("a device context");
    // More than the card holds: asked of the driver it would answer out of
    // memory, never the refusal by name. The card's free bytes, which the
    // tests running beside this one move, are read for no answer.
    let (_, total) = backend_cuda::device::card::memory().expect("the card's memory");
    alloc::serving_from_here();
    let refused = Buffer::zeroed(usize::try_from(total).expect("a card's bytes fit") + (1 << 30))
        .expect_err("a buffer made while serving");
    let why = refused.to_string();
    assert!(
        why.contains("after the load was ready"),
        "the driver was asked: {why}"
    );
    assert!(why.contains(file!()), "the refusal names its caller: {why}");
    alloc::loading_from_here();
    assert!(Buffer::zeroed(1 << 20).is_ok(), "a load lays its own");
}
