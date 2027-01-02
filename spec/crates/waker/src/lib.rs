//! Completion notifications with isolated concurrency tests.

#![cfg_attr(feature = "draft", allow(dead_code, unused_variables))]

use spec_macros::{sketch, spec};

use std::task::{Context, Poll, Waker};

#[derive(Clone, Copy, PartialEq, Eq)]
pub struct Epoch(pub u64);

#[spec(
    "A completion belongs to exactly one registration generation. A stale wake cannot settle a new task."
)]
pub struct Notification {
    state: std::sync::Mutex<(Epoch, bool, Option<Waker>)>,
}

impl Notification {
    pub fn new(epoch: Epoch) -> Self {
        Self {
            state: std::sync::Mutex::new((epoch, false, None)),
        }
    }

    #[spec("A completion racing with registration cannot be lost.")]
    pub fn poll(&self, epoch: Epoch, cx: &mut Context<'_>) -> Poll<()> {
        sketch!("Check completion, register the current waiter and recheck before sleeping.")
    }

    #[spec("Publish the outcome before waking and call the waiter outside any lock.")]
    pub fn signal(&self, epoch: Epoch) {
        sketch!(
            "Ignore duplicates and stale generations. Wake only the task for this registration."
        )
    }
}
