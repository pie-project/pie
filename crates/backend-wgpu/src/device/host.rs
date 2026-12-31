use std::future::Future;
use std::pin::pin;
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll, Waker};

use backend_gpu::error::{Fault, Result};

#[cfg(not(target_arch = "wasm32"))]
pub(crate) type Instant = std::time::Instant;
#[cfg(target_arch = "wasm32")]
pub(crate) type Instant = web_std::time::Instant;

#[cfg(not(target_arch = "wasm32"))]
pub(crate) fn can_block() -> bool {
    true
}

#[cfg(target_arch = "wasm32")]
pub(crate) fn can_block() -> bool {
    web_std::thread::in_green_thread()
}

static PARKED: Mutex<Vec<&'static str>> = Mutex::new(Vec::new());

/// Held by every callback the page resolves for the engine (a submission's
/// work done, a buffer mapped): its drop asks the page for a tick
/// (`web_std::executor::poke`), so a waiter reading what the callback
/// changed polls again after it, woken or not.
#[cfg(target_arch = "wasm32")]
struct Poke;

#[cfg(target_arch = "wasm32")]
impl Drop for Poke {
    fn drop(&mut self) {
        web_std::executor::poke();
    }
}

pub fn parked() -> Vec<&'static str> {
    PARKED.lock().expect("parked lock poisoned").clone()
}

struct Parking(&'static str);

impl Drop for Parking {
    fn drop(&mut self) {
        let mut parked = PARKED.lock().expect("parked lock poisoned");
        if let Some(at) = parked.iter().rposition(|name| *name == self.0) {
            parked.remove(at);
        }
    }
}

pub(crate) fn block_on_poll<T>(
    call: &'static str,
    f: impl FnMut(&mut Context<'_>) -> Poll<T>,
) -> Result<T> {
    if !can_block() {
        return Err(Fault::Blocking { call });
    }
    PARKED.lock().expect("parked lock poisoned").push(call);
    let _parking = Parking(call);
    Ok(block_on_poll_here(f))
}

#[cfg(target_arch = "wasm32")]
fn block_on_poll_here<T>(f: impl FnMut(&mut Context<'_>) -> Poll<T>) -> T {
    web_std::block_on_poll(f)
}

#[cfg(not(target_arch = "wasm32"))]
fn block_on_poll_here<T>(mut f: impl FnMut(&mut Context<'_>) -> Poll<T>) -> T {
    struct Unpark(std::thread::Thread);
    impl std::task::Wake for Unpark {
        fn wake(self: Arc<Self>) {
            self.0.unpark();
        }
        fn wake_by_ref(self: &Arc<Self>) {
            self.0.unpark();
        }
    }
    let waker = Waker::from(Arc::new(Unpark(std::thread::current())));
    let mut cx = Context::from_waker(&waker);
    loop {
        if let Poll::Ready(value) = f(&mut cx) {
            return value;
        }
        std::thread::park();
    }
}

pub(crate) fn block_on<F: Future>(call: &'static str, future: F) -> Result<F::Output> {
    let mut future = pin!(future);
    block_on_poll(call, |cx| future.as_mut().poll(cx))
}

pub(crate) struct Signal<T> {
    inner: Arc<Mutex<(Option<T>, Option<Waker>)>>,
}

impl<T> Clone for Signal<T> {
    fn clone(&self) -> Self {
        Signal {
            inner: Arc::clone(&self.inner),
        }
    }
}

impl<T> Signal<T> {
    pub(crate) fn new() -> Self {
        Signal {
            inner: Arc::new(Mutex::new((None, None))),
        }
    }

    pub(crate) fn notify(&self, value: T) {
        let waker = {
            let mut slot = self.inner.lock().expect("lock poisoned");
            slot.0 = Some(value);
            slot.1.take()
        };
        if let Some(waker) = waker {
            waker.wake();
        }
    }

    pub(crate) fn park(&self, call: &'static str) -> Result<T> {
        let inner = Arc::clone(&self.inner);
        block_on_poll(call, |cx| {
            let mut slot = inner.lock().expect("lock poisoned");
            match slot.0.take() {
                Some(value) => Poll::Ready(value),
                None => {
                    slot.1 = Some(cx.waker().clone());
                    Poll::Pending
                }
            }
        })
    }
}

pub(crate) mod thread {
    #[cfg(not(target_arch = "wasm32"))]
    pub(crate) fn spawn(name: String, f: impl FnOnce() + Send + 'static) -> std::io::Result<()> {
        std::thread::Builder::new().name(name).spawn(f).map(|_| ())
    }

    #[cfg(target_arch = "wasm32")]
    pub(crate) fn spawn(name: String, f: impl FnOnce() + Send + 'static) -> std::io::Result<()> {
        web_std::thread::Builder::new()
            .name(name)
            .spawn(f)
            .map(|_| ())
    }
}

#[cfg(not(target_arch = "wasm32"))]
pub(crate) mod channel {
    pub(crate) use std::sync::mpsc::{Receiver, SendError, Sender, channel as unbounded};
}

#[cfg(target_arch = "wasm32")]
pub(crate) mod channel {
    pub(crate) use web_std::channel::{Receiver, SendError, Sender, unbounded};
}

/// `f`'s value, or what it panicked with: a thread others wait on outlives
/// the panic, and ends their waits by it.
pub(crate) fn caught<T>(f: impl FnOnce() -> T) -> std::result::Result<T, String> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).map_err(|panic| {
        (panic.downcast_ref::<String>().cloned())
            .or_else(|| panic.downcast_ref::<&str>().map(ToString::to_string))
            .unwrap_or_else(|| "a panic".to_string())
    })
}

/// [`caught`], its panic's words told by the caller alone: wgpu's poll
/// panics where a driver loses the device, which [`super::ctx::Lost`] says.
#[cfg(all(feature = "wgpu", not(target_arch = "wasm32")))]
fn caught_unsaid<T>(f: impl FnOnce() -> T) -> std::result::Result<T, String> {
    std::thread_local! {
        static UNSAID: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }
    static HOOK: std::sync::Once = std::sync::Once::new();
    HOOK.call_once(|| {
        let says = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            if !UNSAID.get() {
                says(info);
            }
        }));
    });
    UNSAID.set(true);
    let ran = caught(f);
    UNSAID.set(false);
    ran
}

/// A callback the queue owes, told whether it landed or why not.
#[cfg(all(feature = "wgpu", not(target_arch = "wasm32")))]
type Call = Box<dyn FnOnce(std::result::Result<(), String>) + Send>;

/// The callbacks the queue owes, held here rather than by wgpu, which runs
/// none of them once the device is lost: the poll thread then ends each.
/// Every wait on the device is on one, so each ends.
#[cfg(all(feature = "wgpu", not(target_arch = "wasm32")))]
#[derive(Clone, Default)]
pub(crate) struct Calls(Arc<Mutex<Owed>>);

#[cfg(all(feature = "wgpu", not(target_arch = "wasm32")))]
#[derive(Default)]
struct Owed {
    next: u64,
    held: std::collections::BTreeMap<u64, Call>,
    /// Those of them wgpu was asked for by now.
    asked: std::collections::BTreeSet<u64>,
    /// When one last landed, or the first of those held was.
    since: Option<Instant>,
    /// Those that landed inside the poll, run once it returns: the poll may
    /// yet find the device lost.
    landed: Vec<(Call, std::result::Result<(), String>)>,
    poll_thread: Option<std::thread::ThreadId>,
}

#[cfg(all(feature = "wgpu", not(target_arch = "wasm32")))]
impl Calls {
    fn owed(&self) -> std::sync::MutexGuard<'_, Owed> {
        self.0.lock().expect("calls lock poisoned")
    }

    fn hold(&self, call: Call) -> u64 {
        let mut owed = self.owed();
        if owed.held.is_empty() {
            owed.since = Some(Instant::now());
        }
        let at = owed.next;
        owed.next += 1;
        owed.held.insert(at, call);
        at
    }

    /// wgpu resolved call `at`; one already ended by the loss is gone.
    fn land(&self, at: u64, how: std::result::Result<(), String>) {
        let call = {
            let mut owed = self.owed();
            owed.since = Some(Instant::now());
            owed.asked.remove(&at);
            let Some(call) = owed.held.remove(&at) else {
                return;
            };
            if owed.poll_thread == Some(std::thread::current().id()) {
                owed.landed.push((call, how));
                return;
            }
            call
        };
        call(how);
    }

    /// wgpu was asked for call `at`: from here a poll may land it.
    fn asked(&self, at: u64) {
        let mut owed = self.owed();
        if owed.held.contains_key(&at) {
            owed.asked.insert(at);
        }
    }

    /// The oldest call a poll starting now lands, if the queue is empty.
    fn oldest(&self) -> Option<u64> {
        self.owed().asked.first().copied()
    }

    /// How long the queue has landed nothing, owing a callback.
    fn quiet(&self) -> Option<std::time::Duration> {
        let owed = self.owed();
        (owed.since.filter(|_| !owed.held.is_empty())).map(|since| since.elapsed())
    }

    fn any(&self) -> bool {
        !self.owed().held.is_empty()
    }

    /// Runs those the poll landed. A callback that panics loses the device:
    /// what waited on it waits on nothing now.
    fn run_landed(&self, lost: &super::ctx::Lost) {
        let landed = std::mem::take(&mut self.owed().landed);
        for (call, how) in landed {
            if let Err(why) = caught(|| call(how)) {
                lost.mark("a landing's callback", why);
            }
        }
    }

    /// Ends every call held, for `why`: none lands any more.
    fn end(&self, why: &str) {
        let held = {
            let mut owed = self.owed();
            owed.asked.clear();
            std::mem::take(&mut owed.held)
        };
        for call in held.into_values() {
            if let Err(why) = caught(|| call(Err(why.to_string()))) {
                tracing::error!(%why, "wgpu: a callback panicked as the lost device ended it");
            }
        }
    }
}

/// The one thread that polls the device. It waits for the oldest submission
/// not yet landed, so no landing is told late, and with no time limit: a
/// wait that ran out asserts in wgpu (30.0.1, `Device::maintain`) where
/// another thread's submit found the queue done just then. It outlives the
/// device: where the poll panics, as wgpu's does on a driver's loss, the
/// device is lost, and it polls no more and ends each callback held.
#[cfg(all(feature = "wgpu", not(target_arch = "wasm32")))]
pub(crate) struct Poller {
    state: Arc<(Mutex<PollerState>, std::sync::Condvar)>,
    calls: Calls,
    lost: super::ctx::Lost,
    /// Where the device's end is told, what it owed ended first.
    ended: backend_gpu::ended::Ended,
    thread: Option<std::thread::JoinHandle<()>>,
    /// The thread that watches the poll thread, whose wait nothing can end
    /// from outside ([`Watching`]).
    _watch: engine::silence::Watch,
}

#[cfg(all(feature = "wgpu", not(target_arch = "wasm32")))]
#[derive(Default)]
struct PollerState {
    kicked: bool,
    stop: bool,
    /// The submissions not yet waited for, oldest first.
    owed: std::collections::VecDeque<wgpu::SubmissionIndex>,
    /// The thread is at a wait that ends only with a submission.
    waiting: bool,
    /// The buffers dropped during that wait ([`Poller::destroy`]).
    doomed: Vec<wgpu::Buffer>,
    /// The buffers being destroyed now: no wait begins meanwhile.
    destroying: usize,
    /// When the last poll began, where it left the queue empty and a call
    /// asked for before it still held.
    empty: Option<Instant>,
}

/// The poll thread as the watch asks it ([`engine::silence`]).
#[cfg(all(feature = "wgpu", not(target_arch = "wasm32")))]
struct Watching {
    state: Arc<(Mutex<PollerState>, std::sync::Condvar)>,
    calls: Calls,
    lost: super::ctx::Lost,
    ended: backend_gpu::ended::Ended,
}

#[cfg(all(feature = "wgpu", not(target_arch = "wasm32")))]
impl engine::silence::Watched for Watching {
    fn quiet(&self) -> Option<std::time::Duration> {
        self.calls.quiet()
    }

    fn work(&self) -> engine::silence::Work {
        use engine::silence::Work;
        let state = self.state.0.lock().expect("lock poisoned");
        match state.empty {
            _ if state.waiting => Work::Working,
            Some(asked) => Work::Empty { asked },
            None => Work::Unsaid,
        }
    }

    fn give_up(&self, why: engine::silence::GivenUp) {
        self.lost.given_up(why);
        self.calls.end(&why.to_string());
        self.ended.tell(&why.to_string());
    }
}

/// How soon an idle thread polls again while a callback is still held.
#[cfg(all(feature = "wgpu", not(target_arch = "wasm32")))]
const AGAIN: std::time::Duration = std::time::Duration::from_millis(500);

#[cfg(all(feature = "wgpu", not(target_arch = "wasm32")))]
impl Poller {
    /// Starts the thread over `poll`, the device's, and the one that watches
    /// it by `rule`.
    pub(crate) fn start(
        mut poll: impl FnMut(wgpu::PollType) -> std::result::Result<wgpu::PollStatus, wgpu::PollError>
        + Send
        + 'static,
        lost: super::ctx::Lost,
        rule: engine::silence::Rule,
    ) -> Result<Poller> {
        let state: Arc<(Mutex<PollerState>, std::sync::Condvar)> = Arc::default();
        let calls = Calls::default();
        let ended = backend_gpu::ended::Ended::default();
        let woken = Arc::downgrade(&state);
        lost.wakes(Box::new(move || {
            if let Some(state) = woken.upgrade() {
                state.0.lock().expect("lock poisoned").kicked = true;
                state.1.notify_all();
            }
        }));
        let unstarted = |e: std::io::Error| Fault::NoDevice {
            detail: format!("the wgpu poll thread did not start: {e}"),
        };
        let watching = Watching {
            state: Arc::clone(&state),
            calls: calls.clone(),
            lost: lost.clone(),
            ended: ended.clone(),
        };
        let _watch = engine::silence::Watch::start("wgpu", watching, rule).map_err(unstarted)?;
        let (shared, held, lost_too) = (Arc::clone(&state), calls.clone(), lost.clone());
        let ends = ended.clone();
        let thread = std::thread::Builder::new()
            .name("wgpu poll".into())
            .spawn(move || {
                let lost = lost_too;
                held.owed().poll_thread = Some(std::thread::current().id());
                let (lock, cv) = &*shared;
                loop {
                    let ask = {
                        let mut state = lock.lock().expect("lock poisoned");
                        while !state.kicked && !state.stop && state.owed.is_empty() {
                            if held.any() {
                                // (a loss another thread saw ends them too)
                                state = cv.wait_timeout(state, AGAIN).expect("cv lock poisoned").0;
                                break;
                            }
                            state = cv.wait(state).expect("cv lock poisoned");
                        }
                        if state.stop {
                            return;
                        }
                        while state.destroying > 0 {
                            state = cv.wait(state).expect("cv lock poisoned");
                        }
                        // A map asked for from a landing is ready now: landed
                        // ahead of the wait, not with the submission it waits for.
                        if std::mem::take(&mut state.kicked) && !state.owed.is_empty() {
                            wgpu::PollType::Poll
                        } else {
                            state.waiting = lost.alive().is_ok();
                            // (none owed: a callback asked for since the last landing)
                            wgpu::PollType::Wait {
                                submission_index: state.owed.pop_front(),
                                timeout: None,
                            }
                        }
                    };
                    if lost.alive().is_ok() {
                        // (asked for before the poll: one asked for during
                        // it lands with the next)
                        let (oldest, began) = (held.oldest(), Instant::now());
                        let polled = caught_unsaid(|| poll(ask));
                        let doomed = {
                            let mut state = lock.lock().expect("lock poisoned");
                            state.waiting = false;
                            let doomed = std::mem::take(&mut state.doomed);
                            state.destroying += doomed.len();
                            doomed
                        };
                        for buffer in doomed {
                            destroyed(&shared, &buffer);
                        }
                        let empty = matches!(polled, Ok(Ok(wgpu::PollStatus::QueueEmpty)));
                        if let Err(why) = polled {
                            lost.mark("Device::poll", why);
                        }
                        held.run_landed(&lost);
                        let owed = oldest.is_some_and(|at| held.oldest() == Some(at));
                        lock.lock().expect("lock poisoned").empty =
                            (empty && owed).then_some(began);
                    }
                    if let Some(fault) = lost.fault() {
                        held.end(&fault.to_string());
                    }
                    if let Some(why) = lost.words() {
                        ends.tell(&why);
                    }
                }
            })
            .map_err(unstarted)?;
        Ok(Poller {
            state,
            calls,
            lost,
            ended,
            thread: Some(thread),
            _watch,
        })
    }

    /// Where the device's end is told.
    pub(crate) fn ended(&self) -> backend_gpu::ended::Ended {
        self.ended.clone()
    }

    /// `index` went to the queue: its landing is waited for.
    pub(crate) fn submitted(&self, index: wgpu::SubmissionIndex) {
        let (lock, cv) = &*self.state;
        lock.lock().expect("lock poisoned").owed.push_back(index);
        cv.notify_all();
    }

    /// Destroys `buffer`, or has the thread do it as its wait ends: wgpu
    /// holds through that wait the lock a destroy needs, and a caller stuck
    /// there on a silent device could be told nothing.
    pub(crate) fn destroy(&self, buffer: &wgpu::Buffer) {
        {
            let mut state = self.state.0.lock().expect("lock poisoned");
            if state.waiting {
                state.doomed.push(buffer.clone());
                return;
            }
            state.destroying += 1;
        }
        destroyed(&self.state, buffer);
    }

    #[cfg(test)]
    pub(crate) fn is_waiting(&self) -> bool {
        self.state.0.lock().expect("lock poisoned").waiting
    }

    /// The buffers handed to the thread and not yet destroyed.
    #[cfg(test)]
    pub(crate) fn doomed(&self) -> usize {
        let state = self.state.0.lock().expect("lock poisoned");
        state.doomed.len() + state.destroying
    }

    /// Waits until every buffer handed to the thread is destroyed: its bytes
    /// were given back to the books as it was dropped, and what is reserved
    /// next may need them. Ends with the device's loss.
    pub(crate) fn destroys_done(&self) -> Result<()> {
        let (lock, cv) = &*self.state;
        let mut state = lock.lock().expect("lock poisoned");
        while !state.doomed.is_empty() || state.destroying > 0 {
            self.lost.alive()?;
            state = cv.wait_timeout(state, AGAIN).expect("cv lock poisoned").0;
        }
        Ok(())
    }

    /// Runs `then` once the work submitted so far is done, or the device
    /// lost.
    pub(crate) fn work_done(&self, queue: &wgpu::Queue, then: impl FnOnce() + Send + 'static) {
        let (calls, at) = (self.calls.clone(), self.calls.hold(Box::new(|_| then())));
        queue.on_submitted_work_done(move || calls.land(at, Ok(())));
        self.calls.asked(at);
        self.kick();
    }

    /// Maps `slice` to read, then runs `then`: with why, where it was
    /// refused or the device lost.
    pub(crate) fn map(
        &self,
        slice: wgpu::BufferSlice<'_>,
        then: impl FnOnce(std::result::Result<(), String>) + Send + 'static,
    ) {
        let (calls, at) = (self.calls.clone(), self.calls.hold(Box::new(then)));
        slice.map_async(wgpu::MapMode::Read, move |mapped| {
            calls.land(at, mapped.map_err(|e| e.to_string()));
        });
        self.calls.asked(at);
        self.kick();
    }

    /// A callback was asked for: the device is polled for it.
    fn kick(&self) {
        let (lock, cv) = &*self.state;
        lock.lock().expect("lock poisoned").kicked = true;
        cv.notify_all();
    }
}

/// Destroys `buffer`, counted among those being destroyed. Not under the
/// state's lock: wgpu ends a map still open on it from here, and that
/// callback may take the lock.
#[cfg(all(feature = "wgpu", not(target_arch = "wasm32")))]
fn destroyed(state: &(Mutex<PollerState>, std::sync::Condvar), buffer: &wgpu::Buffer) {
    buffer.destroy();
    state.0.lock().expect("lock poisoned").destroying -= 1;
    state.1.notify_all();
}

#[cfg(all(feature = "wgpu", not(target_arch = "wasm32")))]
impl Drop for Poller {
    fn drop(&mut self) {
        let (lock, cv) = &*self.state;
        lock.lock().expect("lock poisoned").stop = true;
        cv.notify_all();
        // The last callback it ran may hold the device's last handle: it
        // does not wait for itself.
        if let Some(thread) = self.thread.take()
            && thread.thread().id() != std::thread::current().id()
        {
            // At a silent device's wait it ends with the process alone.
            while !thread.is_finished() {
                if self.lost.is_given_up() {
                    return;
                }
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            let _ = thread.join();
        }
    }
}

/// In the tab the page polls the device, and resolves what a lost one owed.
#[cfg(all(feature = "wgpu", target_arch = "wasm32"))]
pub(crate) struct Poller {
    ended: backend_gpu::ended::Ended,
}

#[cfg(all(feature = "wgpu", target_arch = "wasm32"))]
impl Poller {
    pub(crate) fn start(
        _poll: impl FnMut(wgpu::PollType) -> std::result::Result<wgpu::PollStatus, wgpu::PollError>,
        lost: super::ctx::Lost,
        _rule: engine::silence::Rule,
    ) -> Result<Poller> {
        let ended = backend_gpu::ended::Ended::default();
        let (said, ends) = (lost.clone(), ended.clone());
        lost.wakes(Box::new(move || {
            if let Some(Fault::DeviceLost { why, .. }) = said.fault() {
                ends.tell(&why);
            }
        }));
        Ok(Poller { ended })
    }

    /// Where the device's end is told.
    pub(crate) fn ended(&self) -> backend_gpu::ended::Ended {
        self.ended.clone()
    }

    pub(crate) fn submitted(&self, _index: wgpu::SubmissionIndex) {}

    pub(crate) fn destroy(&self, buffer: &wgpu::Buffer) {
        buffer.destroy();
    }

    pub(crate) fn destroys_done(&self) -> Result<()> {
        Ok(())
    }

    pub(crate) fn work_done(&self, queue: &wgpu::Queue, then: impl FnOnce() + Send + 'static) {
        queue.on_submitted_work_done(move || {
            let _poke = Poke;
            then();
        });
    }

    pub(crate) fn map(
        &self,
        slice: wgpu::BufferSlice<'_>,
        then: impl FnOnce(std::result::Result<(), String>) + Send + 'static,
    ) {
        slice.map_async(wgpu::MapMode::Read, move |mapped| {
            let _poke = Poke;
            let Err(why) = mapped else {
                return then(Ok(()));
            };
            // A lost device's mappings fail before the browser says it is
            // lost: that word comes in the page's next turn.
            web_std::spawn(async move {
                let mut waited = false;
                std::future::poll_fn(|cx| {
                    if std::mem::replace(&mut waited, true) {
                        return Poll::Ready(());
                    }
                    web_std::executor::wake_next_tick(cx.waker().clone());
                    Poll::Pending
                })
                .await;
                then(Err(why.to_string()));
            });
        });
    }
}

#[cfg(all(test, feature = "wgpu", not(target_arch = "wasm32")))]
mod tests {
    use std::time::{Duration, Instant};

    use engine::silence::{RULE, Rule};

    use super::{Poller, Signal};
    use crate::device::ctx::Lost;

    /// A wait on a callback the queue owes and never lands, and what ended it.
    fn wait(poller: &Poller) -> String {
        let done = Signal::new();
        let deliver = done.clone();
        let at = (poller.calls).hold(Box::new(move |how: Result<(), String>| deliver.notify(how)));
        poller.calls.asked(at);
        poller.kick();
        let ended = done.park("a test's wait").expect("the test may block");
        ended.expect_err("nothing lands")
    }

    /// A poll that panics, as wgpu's does on a lost device, ends the wait
    /// it ran for by the loss's name, and the next one, polling no more.
    #[test]
    fn a_poll_that_panics_ends_every_wait_by_the_loss() {
        let mut polls = 0;
        let poll = move |_| {
            polls += 1;
            assert_eq!(polls, 1, "polled once more, lost");
            panic!("Error in Device::poll: the driver faulted")
        };
        let lost = Lost::default();
        let poller = Poller::start(poll, lost.clone(), RULE).unwrap();
        let began = Instant::now();
        for _ in 0..2 {
            let why = wait(&poller);
            assert!(why.starts_with("DeviceLost: "), "{why}");
            assert!(why.contains("the driver faulted"), "{why}");
        }
        assert!(lost.alive().is_err(), "every later call is refused");
        assert!(began.elapsed() < Duration::from_secs(1));
    }

    /// A poll that panics is told as the device's loss, not as a panic of
    /// this program's: another process runs one and is heard.
    #[test]
    fn a_poll_that_panics_prints_no_panic() {
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["a_poll_panics_apart", "--ignored", "--nocapture"])
            .output()
            .expect("it runs itself");
        let log = String::from_utf8_lossy(&out.stderr);
        assert!(out.status.success(), "{log}");
        assert!(!log.contains("panicked"), "{log}");
        let ran = String::from_utf8_lossy(&out.stdout);
        assert!(ran.contains("1 passed"), "{ran}");
    }

    #[test]
    #[ignore = "`a_poll_that_panics_prints_no_panic` runs it, in a process of its own"]
    fn a_poll_panics_apart() {
        let poller = Poller::start(|_| panic!("the driver faulted"), Lost::default(), RULE);
        assert!(wait(&poller.unwrap()).contains("the driver faulted"));
    }

    /// A callback that panics on the poll thread ends the waits beside it.
    #[test]
    fn a_callback_that_panics_ends_the_waits_beside_it() {
        let calls = std::sync::Arc::new(std::sync::OnceLock::<super::Calls>::new());
        let theirs = std::sync::Arc::clone(&calls);
        let poll = move |_| {
            theirs.wait().land(0, Ok(()));
            Ok(wgpu::PollStatus::QueueEmpty)
        };
        let poller = Poller::start(poll, Lost::default(), RULE).unwrap();
        poller.calls.hold(Box::new(|_| panic!("a landing's own")));
        calls.set(poller.calls.clone()).ok().expect("set once");
        let why = wait(&poller);
        assert!(why.contains("a landing's own"), "{why}");
    }

    /// A device at work that lands nothing, its wait never returning: past
    /// `ends` that wait's callback and the next are ended by its silence's
    /// name, and the poller drops without it.
    #[test]
    fn a_silent_device_ends_every_wait_by_its_silence() {
        let rule = Rule {
            says: Duration::from_millis(40),
            ends: Duration::from_millis(300),
            ..RULE
        };
        let poll = |_| loop {
            std::thread::park();
        };
        let lost = Lost::default();
        let poller = Poller::start(poll, lost.clone(), rule).unwrap();
        let began = Instant::now();
        for _ in 0..2 {
            let why = wait(&poller);
            assert!(why.starts_with("DeviceSilent: "), "{why}");
            assert!(why.contains("silent for 0.3 s"), "{why}");
        }
        assert!(began.elapsed() >= rule.ends, "ended before its time");
        assert!(lost.alive().is_err(), "every later call is refused");
        drop(poller);
        assert!(began.elapsed() < Duration::from_secs(5));
    }

    /// A queue empty with a landing owed is a lost landing, said by a poll
    /// begun after its time; one landing late, within it, is none.
    #[test]
    fn an_empty_queue_with_a_landing_owed_is_a_lost_landing() {
        let rule = Rule {
            empty: Duration::from_millis(700),
            ..RULE
        };
        let calls = std::sync::Arc::new(std::sync::OnceLock::<super::Calls>::new());
        let (theirs, mut polls) = (std::sync::Arc::clone(&calls), 0);
        // (the first call lands with the second poll, the second never)
        let poll = move |_| {
            polls += 1;
            if polls == 2 {
                theirs.wait().land(0, Ok(()));
            }
            Ok(wgpu::PollStatus::QueueEmpty)
        };
        let poller = Poller::start(poll, Lost::default(), rule).unwrap();
        calls.set(poller.calls.clone()).ok().expect("set once");
        let late = Signal::new();
        let deliver = late.clone();
        let at = (poller.calls).hold(Box::new(move |how: Result<(), String>| deliver.notify(how)));
        poller.calls.asked(at);
        poller.kick();
        assert_eq!(late.park("a late landing").unwrap(), Ok(()));
        let began = Instant::now();
        let why = wait(&poller);
        assert!(why.starts_with("LandingLost: "), "{why}");
        assert!(began.elapsed() >= rule.empty, "said before its time");
    }
}
