//! When every task of a guest waits: the fires it waits on, told to their
//! schedulers as it reads them ([`GuestWaits::tell`]), its waits on input
//! from outside the runtime ([`GuestWaits::outside`]), and the poll of its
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

/// What a guest waits on: fires, kept while not settled, and how many of
/// its tasks wait on the outside.
#[derive(Clone, Default)]
pub(crate) struct GuestWaits(Arc<Mutex<Waits>>);

#[derive(Default)]
struct Waits {
    fires: Vec<Told>,
    outside: usize,
}

/// What a guest whose every task waits waits on.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Idle {
    /// A fire of its own.
    Fires,
    /// Input from outside the runtime, and no fire.
    Outside,
}

impl GuestWaits {
    /// Awaits `wait`, input from outside the runtime (its client's stream,
    /// a timer, an HTTP response). Another task of the guest may compute or
    /// wait on a pass meanwhile, so the wait alone tells its schedulers
    /// nothing: the poll that leaves every task waiting does ([`idling`]),
    /// each time one does. A guest that keeps a read of its client open
    /// while it submits passes is away again after each.
    pub(crate) async fn outside<F: Future>(&self, wait: F) -> F::Output {
        struct Waiting<'a>(&'a GuestWaits);
        impl Drop for Waiting<'_> {
            fn drop(&mut self) {
                self.0.0.lock().unwrap().outside -= 1;
            }
        }
        self.0.lock().unwrap().outside += 1;
        let _waiting = Waiting(self);
        wait.await
    }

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
        let told = &mut self.0.lock().unwrap().fires;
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

    /// Every task of the guest waits: on what, where that is a fire not
    /// settled or the outside. Each such fire is told again as its whole
    /// guest's wait.
    fn all_wait(&self) -> Option<Idle> {
        let waits = &mut *self.0.lock().unwrap();
        waits.fires.retain(|told| !told.completion.is_settled());
        for told in &waits.fires {
            crate::scheduler::worker::notify_lane_waits(
                told.engine,
                told.lane,
                told.completion.clone(),
                true,
            );
        }
        match (waits.fires.is_empty(), waits.outside) {
            (false, _) => Some(Idle::Fires),
            (true, 0) => None,
            (true, _) => Some(Idle::Outside),
        }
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
/// its whole guest's ([`GuestWaits::tell`]), or, where it waits on none but
/// on the outside, that it is away; and the next poll, before any guest
/// code runs, tells its schedulers it runs again.
pub(crate) async fn idling<F: Future>(pid: ProcessId, waits: GuestWaits, call: F) -> F::Output {
    watched(
        call,
        || {
            let idle = waits.all_wait();
            if idle == Some(Idle::Outside) {
                crate::scheduler::worker::notify_owner_away(pid);
            }
            idle.is_some()
        },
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

    /// A guest that keeps a read of its client open while its other tasks
    /// submit passes and wait on them: away whenever no pass is left to
    /// wait on, not only as the read begins.
    #[test]
    fn a_guest_reading_its_client_is_away_whenever_it_waits_on_no_fire() {
        let waits = GuestWaits::default();
        assert_eq!(waits.all_wait(), None, "it waits on nothing told");
        let mut read = Box::pin(waits.outside(std::future::pending::<()>()));
        let mut cx = Context::from_waker(Waker::noop());
        assert!(read.as_mut().poll(&mut cx).is_pending());
        for pass in 1..3 {
            assert_eq!(waits.all_wait(), Some(Idle::Outside), "before pass {pass}");
            let fire = WorkItemCompletion::new(pass, 0);
            waits.tell(usize::MAX, ProcessId::new_v4(), &fire, false);
            assert_eq!(waits.all_wait(), Some(Idle::Fires), "pass {pass} in flight");
            fire.reject("landed");
        }
        assert_eq!(waits.all_wait(), Some(Idle::Outside), "its passes landed");
        drop(read);
        assert_eq!(waits.all_wait(), None, "it gave the read up");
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
