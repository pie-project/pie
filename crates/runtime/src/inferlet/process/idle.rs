//! When every task of a guest waits: the fires it waits on, told to their
//! schedulers as it reads them ([`GuestWaits::tell`]), and the poll of its
//! call that sees none of its tasks runnable ([`idling`]).
//!
//! A guest runs only inside a poll of its call's future: wasmtime runs its
//! tasks (a fiber resumed, a callback called) from that poll, and when none
//! is runnable and only host futures are pending, the poll returns
//! `Pending` unwoken. A task that yields (`thread.yield`, a callback's
//! `YIELD`) is runnable still: wasmtime wakes the poll before it returns
//! `Pending`. So a `Pending` the poll did not wake is a guest of which every
//! task waits, until its next poll.

use std::future::Future;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll, Wake, Waker};

use super::ProcessId;
use crate::engine::WorkItemCompletion;

/// A fire whose output the guest waits on, as its scheduler is told it.
struct Told {
    engine: usize,
    lane: ProcessId,
    completion: WorkItemCompletion,
}

/// The fires a guest waits on, kept while not settled.
#[derive(Clone, Default)]
pub(crate) struct GuestWaits(Arc<Mutex<Vec<Told>>>);

impl GuestWaits {
    /// Tells `engine`'s scheduler that `lane`'s guest waits on the fire
    /// `completion` settles, its whole guest (`suspended`) or a task of it
    /// ([`crate::scheduler::frame::FramePolicy::on_lane_waits`]), and keeps
    /// it for when every task of the guest waits.
    pub(crate) fn tell(
        &self,
        engine: usize,
        lane: ProcessId,
        completion: &WorkItemCompletion,
        suspended: bool,
    ) {
        if completion.is_settled() {
            return;
        }
        crate::scheduler::worker::notify_lane_waits(engine, lane, completion.clone(), suspended);
        let mut told = self.0.lock().unwrap();
        told.retain(|told| !told.completion.is_settled());
        if !told
            .iter()
            .any(|told| told.lane == lane && told.completion.same_request(completion))
        {
            told.push(Told {
                engine,
                lane,
                completion: completion.clone(),
            });
        }
    }

    /// Every task of the guest waits: each fire it waits on, not settled,
    /// told again as its whole guest's wait. Whether any was.
    fn all_wait(&self) -> bool {
        let mut told = self.0.lock().unwrap();
        told.retain(|told| !told.completion.is_settled());
        for told in told.iter() {
            crate::scheduler::worker::notify_lane_waits(
                told.engine,
                told.lane,
                told.completion.clone(),
                true,
            );
        }
        !told.is_empty()
    }
}

/// Whether the waker a poll was handed was woken.
struct Woke {
    woke: AtomicBool,
    waker: Waker,
}

impl Wake for Woke {
    fn wake(self: Arc<Self>) {
        self.wake_by_ref();
    }

    fn wake_by_ref(self: &Arc<Self>) {
        self.woke.store(true, Ordering::Release);
        self.waker.wake_by_ref();
    }
}

/// `call`, the future of `pid`'s guest call, polled so that each poll
/// leaving every task of the guest waiting tells the fires it waits on as
/// its whole guest's ([`GuestWaits::tell`]), and the next poll, before any
/// guest code runs, tells its schedulers it runs again.
pub(crate) async fn idling<F: Future>(pid: ProcessId, waits: GuestWaits, call: F) -> F::Output {
    watched(
        call,
        || waits.all_wait(),
        || crate::scheduler::worker::notify_guest_runs(pid),
    )
    .await
}

/// `call` polled under a waker of its own: a poll it left `Pending`
/// without waking calls `waits` (whether that left anything waited on),
/// and the next poll after one that did calls `runs` before `call` is.
async fn watched<F: Future>(
    call: F,
    mut waits: impl FnMut() -> bool,
    mut runs: impl FnMut(),
) -> F::Output {
    let mut call = std::pin::pin!(call);
    let mut idle = false;
    std::future::poll_fn(|cx| {
        if std::mem::take(&mut idle) {
            runs();
        }
        let woke = Arc::new(Woke {
            woke: AtomicBool::new(false),
            waker: cx.waker().clone(),
        });
        let waker = Waker::from(woke.clone());
        match call.as_mut().poll(&mut Context::from_waker(&waker)) {
            Poll::Ready(out) => Poll::Ready(out),
            Poll::Pending => {
                idle = !woke.woke.load(Ordering::Acquire) && waits();
                Poll::Pending
            }
        }
    })
    .await
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use super::*;

    /// A guest call polled twice, its first poll leaving it `Pending`: woken
    /// by itself (`wakes`, a task still runnable) or not (every task
    /// waits). How often it was seen idle, and run again.
    fn seen(wakes: bool) -> (u32, u32) {
        let (idle, ran) = (Cell::new(0), Cell::new(0));
        let mut polled = 0;
        let call = std::future::poll_fn(|cx| {
            polled += 1;
            if polled > 1 {
                return Poll::Ready(());
            }
            if wakes {
                cx.waker().wake_by_ref();
            }
            Poll::Pending
        });
        let mut call = std::pin::pin!(watched(
            call,
            || {
                idle.set(idle.get() + 1);
                true
            },
            || ran.set(ran.get() + 1),
        ));
        let mut cx = Context::from_waker(Waker::noop());
        assert!(call.as_mut().poll(&mut cx).is_pending());
        assert!(call.as_mut().poll(&mut cx).is_ready());
        (idle.get(), ran.get())
    }

    #[test]
    fn a_guest_every_task_of_which_waits_is_idle_until_it_runs_again() {
        assert_eq!(
            seen(false),
            (1, 1),
            "unwoken, it waits; polled again, it runs"
        );
        assert_eq!(seen(true), (0, 0), "a task that woke its call is runnable");
    }
}
