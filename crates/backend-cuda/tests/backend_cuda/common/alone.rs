//! A test's turn at the card alone.

use super::require_device::{FREED, SEATS, TAKEN};

/// The card to this test alone, until the guard drops: for a load whose
/// budget counts every byte the process holds there, which the tests beside
/// it would spend. Waits for the tests on the card to end, then takes every
/// seat, past [`super::require_device`]'s own.
#[must_use]
pub fn card_alone() -> Alone {
    let mut taken = TAKEN.lock().expect("the seats poisoned");
    while *taken > 1 {
        taken = FREED.wait(taken).expect("the seats poisoned");
    }
    *taken = SEATS;
    Alone
}

/// The seats [`card_alone`] took past the test's own.
pub struct Alone;

impl Drop for Alone {
    fn drop(&mut self) {
        *TAKEN.lock().expect("the seats poisoned") = 1;
        FREED.notify_all();
    }
}
