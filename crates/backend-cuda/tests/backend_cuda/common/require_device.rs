//! The gate every device test passes first.

use std::sync::{Condvar, Mutex};

/// The device tests of one process that run on the card at once. Each sizes
/// its loads from the room the card has left, so the tests beside it are
/// what it reads; past a few the card runs out between a test's reading
/// and its load, whatever the harness's thread count.
/// Seats are a process's own: they hold under `cargo test`, which runs the
/// tests as one process's threads, and not under a runner that gives each
/// test a process.
pub(super) const SEATS: usize = 4;

pub(super) static TAKEN: Mutex<usize> = Mutex::new(0);
pub(super) static FREED: Condvar = Condvar::new();

/// A test's seat on the card, given back as its thread ends.
struct Seat;

impl Drop for Seat {
    fn drop(&mut self) {
        *TAKEN.lock().expect("the seats poisoned") -= 1;
        FREED.notify_all();
    }
}

thread_local! {
    static SEAT: std::cell::OnceCell<Seat> = const { std::cell::OnceCell::new() };
}

/// Whether a device answers for the test to run on. Without one the test
/// is skipped (it returns `false` after saying so), unless
/// `PIE_REQUIRE_GATES=1`, under which a missing device fails the test.
/// With one, the test waits for a seat on the card ([`SEATS`]) and holds
/// it until its thread ends.
pub fn require_device() -> bool {
    if backend_cuda::device::present() {
        SEAT.with(|seat| {
            seat.get_or_init(|| {
                let mut taken = TAKEN.lock().expect("the seats poisoned");
                while *taken >= SEATS {
                    taken = FREED.wait(taken).expect("the seats poisoned");
                }
                *taken += 1;
                Seat
            });
        });
        return true;
    }
    assert!(
        std::env::var("PIE_REQUIRE_GATES").as_deref() != Ok("1"),
        "PIE_REQUIRE_GATES=1 and no device answers"
    );
    eprintln!("skipping: no device answers (PIE_REQUIRE_GATES=1 fails the test instead)");
    false
}
