use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::task::Poll;

use crate::rt::SegQueue;
use anyhow::{Result, anyhow};
use waker::{FIRST_COMPLETION_EPOCH, WakerSlotId, WakerTable};

pub type TerminalOutcomeCode = u32;

pub const TERMINAL_OUTCOME_PENDING: TerminalOutcomeCode = 0;
pub const TERMINAL_OUTCOME_SUCCESS: TerminalOutcomeCode = 1;
pub const TERMINAL_OUTCOME_FAILED: TerminalOutcomeCode = 2;
pub const TERMINAL_OUTCOME_RETRY: TerminalOutcomeCode = 3;

#[derive(Debug, Default)]
pub struct TerminalCell {
    pub outcome: AtomicU32,
}

impl TerminalCell {
    #[must_use]
    pub const fn pending() -> Self {
        Self {
            outcome: AtomicU32::new(TERMINAL_OUTCOME_PENDING),
        }
    }

    pub fn load(&self) -> TerminalOutcomeCode {
        self.outcome.load(Ordering::Acquire)
    }

    pub fn publish(&self, outcome: TerminalOutcomeCode) {
        self.outcome.store(outcome, Ordering::Release);
    }

    pub fn reset(&self) {
        self.outcome
            .store(TERMINAL_OUTCOME_PENDING, Ordering::Release);
    }
}

/// A terminal cell, alive for as long as any holder of it is.
#[derive(Debug, Clone)]
#[repr(transparent)]
pub struct CellPtr(pub Arc<TerminalCell>);

pub trait CompletionLease: Send + Sync {
    fn is_closed(&self) -> bool;
}

fn valid_target_epoch(target_epoch: u64) -> bool {
    target_epoch == 0 || (FIRST_COMPLETION_EPOCH..u64::MAX).contains(&target_epoch)
}

fn assert_valid_target_epoch(target_epoch: u64) {
    assert!(
        valid_target_epoch(target_epoch),
        "completion target epoch must be 0 or in {FIRST_COMPLETION_EPOCH}..u64::MAX, got {target_epoch}"
    );
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TerminalOutcome {
    Pending,
    Success,
    Failed,
    Retry,
    Invalid(u32),
}

#[derive(Debug)]
struct OwnedTerminalCell {
    raw: Option<Arc<TerminalCell>>,
    recyclable: bool,
}

fn terminal_cell_pool() -> &'static SegQueue<Arc<TerminalCell>> {
    static POOL: OnceLock<SegQueue<Arc<TerminalCell>>> = OnceLock::new();
    POOL.get_or_init(SegQueue::new)
}

fn terminal_cell_quarantine() -> &'static SegQueue<Arc<TerminalCell>> {
    static QUARANTINE: OnceLock<SegQueue<Arc<TerminalCell>>> = OnceLock::new();
    QUARANTINE.get_or_init(SegQueue::new)
}

impl OwnedTerminalCell {
    fn new() -> Self {
        let raw = terminal_cell_pool()
            .pop()
            .unwrap_or_else(|| Arc::new(TerminalCell::pending()));
        let cell = Self {
            raw: Some(raw),
            recyclable: false,
        };
        cell.reset();
        cell
    }

    fn cell(&self) -> &Arc<TerminalCell> {
        self.raw.as_ref().expect("owned terminal cell is present")
    }

    fn as_mut_ptr(&self) -> CellPtr {
        CellPtr(Arc::clone(self.cell()))
    }

    fn load(&self) -> TerminalOutcome {
        classify_terminal_outcome(self.cell().load())
    }

    fn reset(&self) {
        self.cell().reset();
    }

    fn mark_recyclable(&mut self) {
        self.recyclable = true;
    }
}

impl Drop for OwnedTerminalCell {
    fn drop(&mut self) {
        if let Some(raw) = self.raw.take() {
            if self.recyclable {
                terminal_cell_pool().push(raw);
            } else {
                terminal_cell_quarantine().push(raw);
            }
        }
    }
}

fn classify_terminal_outcome(value: u32) -> TerminalOutcome {
    match value {
        TERMINAL_OUTCOME_PENDING => TerminalOutcome::Pending,
        TERMINAL_OUTCOME_SUCCESS => TerminalOutcome::Success,
        TERMINAL_OUTCOME_FAILED => TerminalOutcome::Failed,
        TERMINAL_OUTCOME_RETRY => TerminalOutcome::Retry,
        other => TerminalOutcome::Invalid(other),
    }
}

#[derive(Debug)]
struct SubmissionCompletionState {
    slot: WakerSlotId,
    target_epoch: u64,
    cell: OwnedTerminalCell,
    closed: AtomicBool,
    close_message: Mutex<Option<String>>,
}

impl SubmissionCompletionState {
    fn new(slot: WakerSlotId, target_epoch: u64) -> Self {
        Self {
            slot,
            target_epoch,
            cell: OwnedTerminalCell::new(),
            closed: AtomicBool::new(false),
            close_message: Mutex::new(None),
        }
    }

    fn close(&self, table: &WakerTable, message: impl Into<String>) {
        if !self.closed.swap(true, Ordering::AcqRel) {
            *self.close_message.lock().unwrap() = Some(message.into());
            table.free(self.slot);
        }
    }

    fn close_error(&self) -> Result<()> {
        Err(anyhow!(
            self.close_message
                .lock()
                .unwrap()
                .clone()
                .unwrap_or_else(|| "engine submission completion closed".to_string())
        ))
    }

    fn terminal_result(&self) -> Option<Result<()>> {
        match self.cell.load() {
            TerminalOutcome::Pending => None,
            TerminalOutcome::Success => Some(Ok(())),
            TerminalOutcome::Failed => Some(Err(anyhow!(
                "engine operation published Failed terminal outcome"
            ))),
            TerminalOutcome::Retry => Some(Err(anyhow!(
                "engine control operation published unexpected Retry terminal outcome"
            ))),
            TerminalOutcome::Invalid(value) => Some(Err(anyhow!(
                "engine operation published invalid terminal outcome {value}"
            ))),
        }
    }
}

struct BrokerInner {
    table: &'static WakerTable,
}

#[derive(Clone)]
pub struct CompletionBroker {
    inner: Arc<BrokerInner>,
}

impl Default for CompletionBroker {
    fn default() -> Self {
        Self::new()
    }
}

impl CompletionBroker {
    pub fn new() -> Self {
        let inner = Arc::new(BrokerInner {
            table: WakerTable::global(),
        });
        Self { inner }
    }

    pub fn submission_completion(&self, target_epoch: u64) -> SubmissionCompletion {
        assert_valid_target_epoch(target_epoch);
        let slot = self.inner.table.alloc();
        let state = Arc::new(SubmissionCompletionState::new(slot, target_epoch));
        SubmissionCompletion::pending(Arc::clone(&self.inner), state)
    }

    pub fn notify(&self, wait_id: u64, epoch: u64) {
        let _ = self.inner.table.publish(wait_id, epoch);
    }
}

#[derive(Clone)]
struct PendingSubmissionCompletion {
    broker: Arc<BrokerInner>,
    state: Arc<SubmissionCompletionState>,
}

#[derive(Clone)]
enum SubmissionCompletionKind {
    ReadyOk,
    Pending(Arc<PendingSubmissionCompletion>),
}

#[derive(Clone)]
pub struct SubmissionCompletion {
    kind: SubmissionCompletionKind,
}

impl SubmissionCompletion {
    fn pending(broker: Arc<BrokerInner>, state: Arc<SubmissionCompletionState>) -> Self {
        Self {
            kind: SubmissionCompletionKind::Pending(Arc::new(PendingSubmissionCompletion {
                broker,
                state,
            })),
        }
    }

    pub fn ready() -> Self {
        Self {
            kind: SubmissionCompletionKind::ReadyOk,
        }
    }

    pub fn wait_id(&self) -> u64 {
        match &self.kind {
            SubmissionCompletionKind::Pending(pending) => pending.state.slot,
            SubmissionCompletionKind::ReadyOk => {
                panic!("only pending submission completions expose a wait id")
            }
        }
    }

    pub fn target_epoch(&self) -> u64 {
        match &self.kind {
            SubmissionCompletionKind::Pending(pending) => pending.state.target_epoch,
            SubmissionCompletionKind::ReadyOk => {
                panic!("only pending submission completions expose a target epoch")
            }
        }
    }

    pub fn terminal_cell_ptr(&self) -> Option<CellPtr> {
        match &self.kind {
            SubmissionCompletionKind::Pending(pending) => Some(pending.state.cell.as_mut_ptr()),
            SubmissionCompletionKind::ReadyOk => None,
        }
    }

    pub fn close(&self, message: impl Into<String>) {
        match &self.kind {
            SubmissionCompletionKind::Pending(pending) => {
                pending.state.close(pending.broker.table, message);
            }
            SubmissionCompletionKind::ReadyOk => {}
        }
    }

    pub fn is_settled(&self) -> bool {
        self.check().is_some()
    }

    pub fn check(&self) -> Option<Result<()>> {
        match &self.kind {
            SubmissionCompletionKind::ReadyOk => Some(Ok(())),
            SubmissionCompletionKind::Pending(pending) => {
                if pending.state.closed.load(Ordering::Acquire) {
                    return Some(pending.state.close_error());
                }
                let slot = pending.state.slot;
                let target = pending.state.target_epoch;
                match pending.broker.table.published(slot) {
                    Some(epoch) if epoch >= target => {
                        pending.state.terminal_result().or_else(|| {
                            Some(Err(anyhow!(
                                "engine callback published before terminal outcome settled"
                            )))
                        })
                    }
                    Some(_) => None,
                    None => Some(pending.state.close_error()),
                }
            }
        }
    }
}

fn poll_wait_slot<T>(
    table: &WakerTable,
    slot: WakerSlotId,
    cx: &mut std::task::Context<'_>,
    mut check: impl FnMut() -> Option<T>,
) -> Poll<T> {
    if let Some(result) = check() {
        return Poll::Ready(result);
    }
    let observed_epoch = table.published(slot).unwrap_or_default();
    if !table.register(slot, cx.waker(), observed_epoch) {
        cx.waker().wake_by_ref();
        return Poll::Pending;
    }
    match check() {
        Some(result) => {
            // The slot keeps one entry a task: another future of this task
            // may wait on the same completion, so the task polls again.
            if table.deregister_waker(slot, cx.waker()) {
                cx.waker().wake_by_ref();
            }
            Poll::Ready(result)
        }
        None => Poll::Pending,
    }
}

impl std::future::Future for SubmissionCompletion {
    type Output = Result<()>;

    fn poll(self: std::pin::Pin<&mut Self>, cx: &mut std::task::Context<'_>) -> Poll<Self::Output> {
        let this = self.get_mut();
        match &this.kind {
            SubmissionCompletionKind::ReadyOk => Poll::Ready(Ok(())),
            SubmissionCompletionKind::Pending(pending) => {
                let slot = pending.state.slot;
                let table = pending.broker.table;
                poll_wait_slot(table, slot, cx, || this.check())
            }
        }
    }
}

impl Drop for SubmissionCompletion {
    fn drop(&mut self) {
        let SubmissionCompletionKind::Pending(pending) = &self.kind else {
            return;
        };
        if Arc::strong_count(pending) != 1 {
            return;
        }
        if !pending.state.closed.load(Ordering::Acquire) {
            pending.broker.table.free(pending.state.slot);
        }
    }
}

const WORK_ITEM_RESOLUTION_PENDING: u32 = 0;
const WORK_ITEM_RESOLUTION_SUCCESS: u32 = 1;
const WORK_ITEM_RESOLUTION_FAILED: u32 = 2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WorkItemAttemptOutcome {
    Committed,
    Retry,
    Failed,
}

struct WorkItemCompletionState {
    slot: WakerSlotId,
    target_epoch: AtomicU64,
    terminal: OwnedTerminalCell,
    resolution: AtomicU32,
    native_retired: AtomicBool,
    /// Why it failed, and when.
    message: Mutex<Option<(String, crate::rt::Instant)>>,
    guard: Option<Arc<dyn CompletionLease>>,
    /// Run once the completion resolves (or, never resolved, as the last
    /// handle on it goes): see [`WorkItemCompletion::on_settled`].
    on_settled: Mutex<Vec<LandedHook>>,
}

type SettledHook = Box<dyn FnOnce() + Send>;

/// A hook told whether its completion landed, as it resolved.
type LandedHook = Box<dyn FnOnce(bool) + Send>;

/// `hooks`, each told `landed` now: they may run once no handle on the
/// completion is left, past where it could still be asked.
fn told(hooks: Vec<LandedHook>, landed: bool) -> Vec<SettledHook> {
    hooks
        .into_iter()
        .map(|hook| Box::new(move || hook(landed)) as SettledHook)
        .collect()
}

std::thread_local! {
    /// Hooks gathered by [`settle_batched`] on this thread, run together
    /// once it ends.
    static BATCHED: std::cell::RefCell<Option<Vec<SettledHook>>> =
        const { std::cell::RefCell::new(None) };
}

/// Runs `body`, the hooks of every completion it resolves going off the
/// caller's stack together once it ends, as one task: a landing resolves a
/// fire a lane, and a task each (spawned from the lane's own thread) cost
/// that thread ~150 us a step at 64 lanes.
pub(crate) fn settle_batched<T>(body: impl FnOnce() -> T) -> T {
    let outer = BATCHED.with(|batch| batch.borrow().is_some());
    if outer {
        return body();
    }
    BATCHED.with(|batch| *batch.borrow_mut() = Some(Vec::new()));
    struct Flush;
    impl Drop for Flush {
        fn drop(&mut self) {
            let hooks = BATCHED.with(|batch| batch.borrow_mut().take().unwrap_or_default());
            run_settled(hooks);
        }
    }
    let _flush = Flush;
    body()
}

/// Runs `hooks` off the caller's stack where a runtime is up: a resolution
/// may come under a store's lock its hooks take. Within [`settle_batched`]
/// they wait for its end.
fn run_settled(mut hooks: Vec<SettledHook>) {
    if hooks.is_empty() {
        return;
    }
    let deferred = BATCHED.with(|batch| match batch.borrow_mut().as_mut() {
        Some(batch) => {
            batch.append(&mut hooks);
            true
        }
        None => false,
    });
    if deferred {
        return;
    }
    if crate::rt::has_runtime() {
        crate::rt::spawn(async move {
            for hook in hooks {
                hook();
            }
        });
    } else {
        for hook in hooks {
            hook();
        }
    }
}

impl WorkItemCompletionState {
    fn new(slot: WakerSlotId, target_epoch: u64, guard: Option<Arc<dyn CompletionLease>>) -> Self {
        assert_valid_target_epoch(target_epoch);
        Self {
            slot,
            target_epoch: AtomicU64::new(target_epoch),
            terminal: OwnedTerminalCell::new(),
            resolution: AtomicU32::new(WORK_ITEM_RESOLUTION_PENDING),

            native_retired: AtomicBool::new(false),
            message: Mutex::new(None),
            guard,
            on_settled: Mutex::new(Vec::new()),
        }
    }

    fn settled(&self) {
        let hooks = std::mem::take(&mut *self.on_settled.lock().unwrap());
        run_settled(told(hooks, matches!(self.result(), Some(Ok(())))));
    }

    fn target_epoch(&self) -> u64 {
        self.target_epoch.load(Ordering::Acquire)
    }

    fn terminal_cell_ptr(&self) -> CellPtr {
        self.terminal.as_mut_ptr()
    }

    fn commit_target_epoch(&self, target_epoch: u64) {
        assert!(target_epoch >= FIRST_COMPLETION_EPOCH);
        self.native_retired.store(false, Ordering::Release);
        let previous = self.target_epoch.swap(target_epoch, Ordering::AcqRel);
        assert!(
            previous == 0 || target_epoch > previous,
            "work item completion attempt epoch must advance (previous {previous}, next {target_epoch})"
        );
    }

    fn resolve_success(&self) {
        self.resolution
            .store(WORK_ITEM_RESOLUTION_SUCCESS, Ordering::Release);

        let outcome = WakerTable::global().wake(self.slot);
        let _ = outcome;
        self.settled();
    }

    fn resolve_failure(&self, message: impl Into<String>) {
        *self.message.lock().unwrap() = Some((message.into(), crate::rt::Instant::now()));
        self.resolution
            .store(WORK_ITEM_RESOLUTION_FAILED, Ordering::Release);

        let _ = WakerTable::global().wake(self.slot);
        self.settled();
    }

    fn mark_native_retired(&self) {
        self.native_retired.store(true, Ordering::Release);
    }

    fn result(&self) -> Option<Result<()>> {
        match self.resolution.load(Ordering::Acquire) {
            WORK_ITEM_RESOLUTION_PENDING => {
                if self.guard.as_ref().is_some_and(|guard| guard.is_closed()) {
                    return Some(Err(anyhow!("work item completion closed")));
                }
                None
            }
            WORK_ITEM_RESOLUTION_SUCCESS => Some(Ok(())),
            WORK_ITEM_RESOLUTION_FAILED => Some(Err(anyhow!(
                self.message
                    .lock()
                    .unwrap()
                    .as_ref()
                    .map_or("work item completion failed", |(why, _)| why)
                    .to_string()
            ))),
            other => Some(Err(anyhow!("invalid work item resolution state {other}"))),
        }
    }

    fn resolve_from_terminal(&self) -> Result<WorkItemAttemptOutcome> {
        match self.terminal.load() {
            TerminalOutcome::Pending => {
                self.resolve_failure("work item completion terminal outcome is still Pending");
                Err(anyhow!(
                    "work item completion terminal outcome is still Pending"
                ))
            }
            TerminalOutcome::Success => {
                self.resolve_success();
                Ok(WorkItemAttemptOutcome::Committed)
            }
            TerminalOutcome::Failed => {
                self.resolve_failure("work item completion published Failed terminal outcome");
                Ok(WorkItemAttemptOutcome::Failed)
            }
            TerminalOutcome::Retry => {
                self.terminal.reset();
                Ok(WorkItemAttemptOutcome::Retry)
            }
            TerminalOutcome::Invalid(value) => {
                self.resolve_failure(format!(
                    "work item completion published invalid terminal outcome {value}"
                ));
                Err(anyhow!(
                    "work item completion published invalid terminal outcome {value}"
                ))
            }
        }
    }
}

impl Drop for WorkItemCompletionState {
    fn drop(&mut self) {
        if self.native_retired.load(Ordering::Acquire) {
            self.terminal.mark_recyclable();
        }
        // No one holds the work item any more: nothing runs it now.
        run_settled(told(
            std::mem::take(self.on_settled.get_mut().unwrap()),
            false,
        ));
    }
}

#[derive(Clone)]
pub struct WorkItemCompletion {
    state: Arc<WorkItemCompletionState>,
}

impl std::fmt::Debug for WorkItemCompletion {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("WorkItemCompletion")
            .field("wait_id", &self.wait_id())
            .field("target_epoch", &self.target_epoch())
            .finish_non_exhaustive()
    }
}

impl WorkItemCompletion {
    pub fn new(wait_id: u64, target_epoch: u64) -> Self {
        Self {
            state: Arc::new(WorkItemCompletionState::new(wait_id, target_epoch, None)),
        }
    }

    pub fn with_guard(
        wait_id: u64,
        target_epoch: u64,
        guard: impl Into<Option<Arc<dyn CompletionLease>>>,
    ) -> Self {
        Self {
            state: Arc::new(WorkItemCompletionState::new(
                wait_id,
                target_epoch,
                guard.into(),
            )),
        }
    }

    pub fn deferred_with_guard(guard: impl Into<Option<Arc<dyn CompletionLease>>>) -> Self {
        let slot = WakerTable::global().alloc();
        Self::with_guard(slot, 0, guard)
    }

    pub fn wait_id(&self) -> u64 {
        self.state.slot
    }

    pub fn target_epoch(&self) -> u64 {
        self.state.target_epoch()
    }

    pub fn terminal_cell_ptr(&self) -> CellPtr {
        self.state.terminal_cell_ptr()
    }

    pub fn commit_target_epoch(&self, target_epoch: u64) {
        self.state.commit_target_epoch(target_epoch);
    }

    pub fn reject(&self, message: impl Into<String>) {
        self.state.resolve_failure(message);
    }

    pub fn reject_unsubmitted(&self, message: impl Into<String>) {
        self.state.mark_native_retired();
        self.state.resolve_failure(message);
    }

    pub fn mark_native_retired(&self) {
        self.state.mark_native_retired();
    }

    pub fn resolve_from_terminal(&self) -> Result<WorkItemAttemptOutcome> {
        self.state.resolve_from_terminal()
    }

    /// Resolves a fire its engine settled from its terminal cell, `at` (a
    /// step or a frame) naming where.
    pub fn resolve_landed(&self, at: &str) {
        self.mark_native_retired();
        match self.resolve_from_terminal() {
            Ok(WorkItemAttemptOutcome::Retry) => self.reject(format!(
                "engine published RETRY at {at}; retry is not a v14 outcome (frame admission \
                 bounds every in-frame gate)"
            )),
            Ok(_) => {}
            Err(err) => tracing::warn!(?err, at, "terminal settlement failed"),
        }
    }

    pub fn is_settled(&self) -> bool {
        self.state.result().is_some()
    }

    /// Runs `hook` once this resolves: now if it has, else as it does (or,
    /// never resolved, once the last handle on it goes). Unlike awaiting it,
    /// this takes no waker and no task: a hook runs where the completion
    /// resolves, with nothing left to poll.
    pub fn on_settled(&self, hook: impl FnOnce() + Send + 'static) {
        self.on_settled_landed(move |_| hook());
    }

    /// [`Self::on_settled`], told whether it landed, as it resolved: never
    /// where it resolved otherwise, or no handle on it was left unresolved.
    /// Its hooks run off the resolving stack, often once the last handle
    /// is gone, so what it is told is fixed where it resolves.
    pub fn on_settled_landed(&self, hook: impl FnOnce(bool) + Send + 'static) {
        let mut hooks = self.state.on_settled.lock().unwrap();
        let Some(result) = self.state.result() else {
            hooks.push(Box::new(hook));
            return;
        };
        drop(hooks);
        hook(result.is_ok());
    }

    /// Whether it had failed already as step `step` of `frame` lands: its
    /// pages, records and slots went back while the device still used them,
    /// which no road does. Told as an error, always. Only a booked step is
    /// seen ([`FrameSettlements::expect`]): not one of a launch that failed at
    /// its submit, nor a step its engine tells landed too soon.
    fn landed_late(&self, engine: usize, frame: engine::FrameId, step: usize) -> bool {
        let Some(Err(why)) = self.state.result() else {
            return false;
        };
        let since = self
            .state
            .message
            .lock()
            .unwrap()
            .as_ref()
            .map(|(_, at)| at.elapsed());
        tracing::error!(engine, frame = frame.0, step, fire = self.wait_id(), %why, ?since,
            "a step landed of a fire that had failed: what it uses went back too soon (a runtime bug)");
        true
    }

    pub fn same_request(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.state, &other.state)
    }
}

impl std::future::Future for WorkItemCompletion {
    type Output = Result<()>;

    fn poll(self: std::pin::Pin<&mut Self>, cx: &mut std::task::Context<'_>) -> Poll<Self::Output> {
        let slot = self.state.slot;
        poll_wait_slot(WakerTable::global(), slot, cx, || self.state.result())
    }
}

impl Drop for WorkItemCompletion {
    fn drop(&mut self) {
        if Arc::strong_count(&self.state) != 1 {
            return;
        }
        WakerTable::global().free(self.state.slot);
    }
}

pub fn settle(cells: &[CellPtr], outcome: TerminalOutcomeCode) {
    for CellPtr(cell) in cells {
        cell.publish(outcome);
    }
}

struct PendingFrame {
    /// Each step: its fires' terminal cells, the completions they are of,
    /// and the waiters on what it puts; `None` once the step has settled
    /// and published them.
    steps: Vec<Option<LandingStep>>,
    /// The submission's cell, its waiter and epoch, settled once every
    /// step is in: `None` on an engine frame of a submission that took
    /// more than one, all but its last (a refusal of lanes stopped the
    /// one before short, `engine::FrameTicket::refused`).
    frame: Option<(CellPtr, u64, u64)>,
    /// The launch this frame is one of, and its place in it, where the
    /// launch took more than one engine frame.
    split: Option<(Arc<SplitLaunch>, usize)>,
    /// The steps that landed before the launch's earlier frames were in, and
    /// the lanes of each that faulted.
    waiting: Vec<(usize, Vec<engine::LaneFault>)>,
}

/// A launch the runtime submitted as several engine frames (a refusal of
/// lanes stopped one short and the rest went again,
/// `engine::FrameTicket::refused`): its frames are in by the order they were
/// submitted, whatever order the engine tells them in. What lands of one
/// waits for the frames before it, so the submission, settled with its last
/// frame, never is while an earlier one runs.
#[derive(Default)]
pub struct SplitLaunch {
    /// The frame whose steps land next; every one before it is in.
    next: std::sync::atomic::AtomicUsize,
}

/// How a step landed, as far as its fires are concerned: the lanes that
/// faulted, or the whole frame lost (the lane went down under it).
enum Landing {
    Lanes(Vec<engine::LaneFault>),
    Lost,
}

impl PendingFrame {
    /// Takes out what step `step` settles: that step as `landing` says,
    /// or, the frame lost, every step not yet published; and the frame
    /// once none is left. Published with [`Landed::publish`], off the
    /// book's lock.
    fn land(&mut self, step: usize, landing: Landing) -> Landed {
        let (range, faults, lost) = match landing {
            Landing::Lost => (0..self.steps.len(), Vec::new(), true),
            Landing::Lanes(faults) => (
                step.min(self.steps.len())..(step + 1).min(self.steps.len()),
                faults,
                false,
            ),
        };
        let steps = self.steps[range]
            .iter_mut()
            .filter_map(Option::take)
            .collect();
        let done = lost || self.steps.iter().all(Option::is_none);
        let frame = self.frame.clone().filter(|_| done);
        Landed {
            steps,
            faults,
            lost,
            done,
            frame,
        }
    }
}

/// What a landing settles: its steps' fires and waiters, and the frame's
/// cell and waiter once its last step is in.
struct Landed {
    steps: Vec<LandingStep>,
    /// The lanes of its one step that faulted.
    faults: Vec<engine::LaneFault>,
    lost: bool,
    /// Every step of the frame is in.
    done: bool,
    frame: Option<(CellPtr, u64, u64)>,
}

impl Landed {
    fn publish(self, broker: &CompletionBroker) {
        let code = if self.lost {
            TERMINAL_OUTCOME_FAILED
        } else {
            TERMINAL_OUTCOME_SUCCESS
        };
        let faults = &self.faults;
        settle_batched(|| {
            for step in self.steps {
                if faults.is_empty() {
                    settle(&step.cells, code);
                    // Each fire resolves as its step lands, so what waits
                    // on it goes on a step later rather than once the frame
                    // retires.
                    for completion in &step.completions {
                        completion.resolve_landed("step settle");
                    }
                } else {
                    step.settle_lanes(faults);
                }
                for wait_id in &step.wakes {
                    let outcome = waker::WakerTable::global().wake(*wait_id);
                    tracing::debug!(wait_id, ?outcome, "published to a waiter");
                }
            }
        });
        if let Some((cell, wait_id, epoch)) = self.frame {
            settle(&[cell], code);
            broker.notify(wait_id, epoch);
        }
    }
}

/// A step still landing: its fires' terminal cells and completions, and the
/// waiters on what it puts.
#[derive(Default)]
pub struct LandingStep {
    pub cells: Vec<CellPtr>,
    pub completions: Vec<WorkItemCompletion>,
    /// Which of the step's lanes are each fire's: fire `i` (its cell and
    /// its completion) has lanes `member_lanes[i]..member_lanes[i + 1]`.
    pub member_lanes: Vec<u32>,
    pub wakes: Vec<u64>,
}

impl LandingStep {
    /// Settles the step's fires, some of its lanes faulted: a fire with a
    /// faulted lane fails by that lane's reason, and every other fire
    /// commits.
    fn settle_lanes(&self, faults: &[engine::LaneFault]) {
        settle_fires(
            &self.cells,
            &self.completions,
            &self.member_lanes,
            faults,
            "step settle",
        );
    }
}

/// Settles fires `cells` (each the terminal cell of the completion at its
/// index), whose lanes `member_lanes` says, as their lanes landed: a fire
/// with a lane in `faults` fails by the first such lane's reason, which
/// fails that fire's pipeline and nothing else; every other fire commits.
pub(crate) fn settle_fires(
    cells: &[CellPtr],
    completions: &[WorkItemCompletion],
    member_lanes: &[u32],
    faults: &[engine::LaneFault],
    at: &str,
) {
    for (member, cell) in cells.iter().enumerate() {
        let lanes = match (member_lanes.get(member), member_lanes.get(member + 1)) {
            (Some(&start), Some(&end)) => start..end,
            _ => 0..0,
        };
        let fault = faults.iter().find(|fault| lanes.contains(&fault.lane));
        match fault {
            None => {
                settle(std::slice::from_ref(cell), TERMINAL_OUTCOME_SUCCESS);
                if let Some(completion) = completions.get(member) {
                    completion.resolve_landed(at);
                }
            }
            Some(fault) => {
                settle(std::slice::from_ref(cell), TERMINAL_OUTCOME_FAILED);
                let why = match fault.instance {
                    Some(instance) => format!(
                        "engine: lane {} (instance {instance}) faulted: {}",
                        fault.lane, fault.reason
                    ),
                    None => format!("engine: lane {} faulted: {}", fault.lane, fault.reason),
                };
                tracing::warn!(lane = fault.lane, %why, "a lane faulted; its fire fails alone");
                if let Some(completion) = completions.get(member) {
                    completion.mark_native_retired();
                    completion.reject(why);
                }
            }
        }
    }
}

/// The frames on a lane whose steps are still landing: each step publishes
/// what it settled as it lands, so a lane reads its step's values a step
/// later, not a frame.
#[derive(Default)]
pub struct FrameSettlements {
    inner: Mutex<Book>,
}

#[derive(Default)]
struct Book {
    engine: usize,
    frames: std::collections::HashMap<engine::FrameId, PendingFrame>,
    /// Steps that landed before their frame was booked, and the lanes of
    /// each that faulted.
    early: std::collections::HashMap<engine::FrameId, Vec<(usize, Vec<engine::LaneFault>)>>,
}

impl Book {
    /// Step `step` of booked frame `frame` landed: what that settles, in the
    /// order to publish it. A step of a launch whose earlier frame still
    /// runs settles once that frame is in, with it.
    fn land(
        &mut self,
        frame: engine::FrameId,
        step: usize,
        faults: Vec<engine::LaneFault>,
    ) -> Vec<Landed> {
        let mut landed = Vec::new();
        let mut due = vec![(frame, step, faults)];
        while let Some((frame, step, faults)) = due.pop() {
            let Some(pending) = self.frames.get_mut(&frame) else {
                continue;
            };
            if let Some((split, index)) = &pending.split
                && split.next.load(Ordering::Acquire) != *index
            {
                pending.waiting.push((step, faults));
                continue;
            }
            let landing = pending.land(step, Landing::Lanes(faults));
            for fire in landing.steps.iter().flat_map(|step| &step.completions) {
                fire.landed_late(self.engine, frame, step);
            }
            let done = landing.done;
            landed.push(landing);
            if !done {
                continue;
            }
            tracing::debug!(frame = frame.0, "frame settled");
            let split = (self.frames.remove(&frame)).and_then(|pending| pending.split);
            let Some((split, index)) = split else {
                continue;
            };
            split.next.store(index + 1, Ordering::Release);
            // (taken off the end: the first that landed goes first)
            for (&next, pending) in &mut self.frames {
                if (pending.split.as_ref())
                    .is_some_and(|(of, at)| Arc::ptr_eq(of, &split) && *at == index + 1)
                {
                    let waiting = pending.waiting.drain(..).rev();
                    due.extend(waiting.map(|(step, faults)| (next, step, faults)));
                }
            }
        }
        landed
    }
}

impl FrameSettlements {
    #[must_use]
    pub fn new(engine: usize) -> Arc<FrameSettlements> {
        let inner = Mutex::new(Book {
            engine,
            ..Book::default()
        });
        Arc::new(FrameSettlements { inner })
    }

    /// Books frame `frame`: each step's fires and the waiters on its puts,
    /// step by step, and `completion`'s cell once they are in, where the
    /// frame is its submission's last (`None` on one before it).
    pub fn expect(
        &self,
        frame: engine::FrameId,
        steps: Vec<LandingStep>,
        completion: Option<&SubmissionCompletion>,
        split: Option<(Arc<SplitLaunch>, usize)>,
        broker: &CompletionBroker,
    ) {
        let frame_completion = match completion {
            Some(completion) => {
                let Some(cell) = completion.terminal_cell_ptr() else {
                    return;
                };
                Some((cell, completion.wait_id(), completion.target_epoch()))
            }
            None => None,
        };
        let mut steps: Vec<_> = steps.into_iter().map(Some).collect();
        if steps.is_empty() {
            steps.push(Some(LandingStep::default()));
        }
        let pending = PendingFrame {
            steps,
            frame: frame_completion,
            split,
            waiting: Vec::new(),
        };
        let mut landed = Vec::new();
        {
            let mut book = self.inner.lock().unwrap();
            let early = book.early.remove(&frame).unwrap_or_default();
            book.frames.insert(frame, pending);
            for (step, faults) in early {
                landed.extend(book.land(frame, step, faults));
            }
        }
        for landing in landed {
            landing.publish(broker);
        }
    }

    /// Step `step` of frame `frame` landed, as `outcome` says: the fires
    /// of its faulted lanes fail, each by its lane's reason, and the rest
    /// commit.
    pub fn settled(
        &self,
        frame: engine::FrameId,
        step: usize,
        outcome: &engine::StepOutcome,
        broker: &CompletionBroker,
    ) {
        let mut faults = outcome.faulted.clone();
        if matches!(
            outcome.lost,
            Some(engine::LostBy::Device | engine::LostBy::Peer)
        ) {
            for fault in &mut faults {
                fault.reason = engine::device_lost(&fault.reason);
            }
        }
        let landed = {
            let mut book = self.inner.lock().unwrap();
            if !book.frames.contains_key(&frame) {
                tracing::debug!(
                    frame = frame.0,
                    step,
                    faulted = faults.len(),
                    "settled before its frame was booked"
                );
                book.early.entry(frame).or_default().push((step, faults));
                return;
            }
            book.land(frame, step, faults)
        };
        for landing in landed {
            landing.publish(broker);
        }
    }

    pub fn close_all(&self, broker: &CompletionBroker) {
        let frames: Vec<PendingFrame> = {
            let mut book = self.inner.lock().unwrap();
            book.early.clear();
            book.frames.drain().map(|(_, f)| f).collect()
        };
        for mut pending in frames {
            pending.land(0, Landing::Lost).publish(broker);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A fire is told late only where it had failed as its step landed.
    #[test]
    fn a_fire_that_failed_before_its_step_landed_is_told() {
        let fire = WorkItemCompletion::new(5, 0);
        let lands = || fire.landed_late(0, engine::FrameId(1), 0);
        assert!(!lands(), "it runs");
        fire.reject("its room went back");
        assert!(lands(), "it had failed");
    }

    /// A launch that went as two engine frames, the second landing first (an
    /// engine tells a narrow step ahead of the wide one before it): nothing
    /// of it settles while the first runs, and then every fire commits.
    #[test]
    fn a_split_launch_told_out_of_order_settles_whole_and_in_order() {
        let (book, broker) = (FrameSettlements::new(0), CompletionBroker::new());
        let whole = broker.submission_completion(FIRST_COMPLETION_EPOCH);
        let split = Arc::new(SplitLaunch::default());
        let fires: Vec<_> = (1..=4).map(|id| WorkItemCompletion::new(id, 0)).collect();
        for (index, (frame, of)) in [(5, 0..2), (6, 2..4)].into_iter().enumerate() {
            let steps = (fires[of].iter())
                .map(|fire| LandingStep {
                    cells: vec![fire.terminal_cell_ptr()],
                    completions: vec![fire.clone()],
                    member_lanes: vec![0, 1],
                    wakes: Vec::new(),
                })
                .collect();
            book.expect(
                engine::FrameId(frame),
                steps,
                (index == 1).then_some(&whole),
                Some((Arc::clone(&split), index)),
                &broker,
            );
        }
        let lands = |frame, step| {
            let outcome = engine::StepOutcome::default();
            book.settled(engine::FrameId(frame), step, &outcome, &broker);
            let settled = fires.iter().filter(|fire| fire.is_settled()).count();
            (settled, whole.is_settled())
        };
        assert_eq!(lands(6, 0), (0, false), "the first frame still runs");
        assert_eq!(lands(6, 1), (0, false), "the first frame still runs");
        assert_eq!(lands(5, 0), (1, false), "its second step still runs");
        assert_eq!(lands(5, 1), (4, true), "every frame is in");
        for fire in &fires {
            crate::rt::block_on(fire.clone()).expect("a fire that ran commits");
        }
        whole.check().expect("settled").expect("the launch landed");
    }
}
