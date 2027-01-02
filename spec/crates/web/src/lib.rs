//! Browser tasks, timers, channels, and file access.

#![cfg_attr(feature = "draft", allow(dead_code, unused_variables))]

use spec_macros::{sketch, spec};

use std::time::Duration;

pub struct File(pub u64);
pub struct Closed;

#[spec(
    "Browser facilities belong to the embedding application. Waiting must yield the browser thread."
)]
pub trait Platform {
    fn spawn(&self, task: std::pin::Pin<Box<dyn Future<Output = ()>>>);
    fn sleep(&self, delay: Duration) -> impl Future<Output = ()>;
    fn read(
        &self,
        file: File,
        range: std::ops::Range<u64>,
    ) -> impl Future<Output = Result<Vec<u8>, Closed>>;
}

struct Queue<T> {
    messages: std::collections::VecDeque<T>,
    closed: bool,
    waiter: Option<std::task::Waker>,
}
pub struct Sender<T>(std::rc::Rc<std::cell::RefCell<Queue<T>>>);
pub struct Receiver<T>(std::rc::Rc<std::cell::RefCell<Queue<T>>>);

#[spec("Each browser channel has one receiver. The sender can run while receive is pending.")]
pub fn channel<T>() -> (Sender<T>, Receiver<T>) {
    sketch!("Create two endpoints sharing an empty queue in this browser instance.")
}

impl<T> Sender<T> {
    #[spec("Enqueue before waking. Return undelivered messages to the caller on closure.")]
    pub fn send(&self, message: T) -> Result<(), T> {
        sketch!("Release any queue borrow before invoking a waker.")
    }

    #[spec("Dropping the sender also closes the channel.")]
    pub fn close(&self) {
        sketch!("Mark the queue closed and wake any pending receiver.")
    }
}
impl<T> Receiver<T> {
    #[spec("Return messages in send order. Closing the channel wakes every waiting task.")]
    pub async fn receive(&mut self) -> Result<T, Closed> {
        sketch!(
            "Yield to the browser between attempts. Drain accepted messages before reporting closure."
        )
    }
}
