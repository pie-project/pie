mod ctx;
pub(crate) mod gate;
mod idle;
pub(crate) mod ordered;
#[cfg(not(target_arch = "wasm32"))]
mod outbound;
mod output;
pub(crate) mod residency;
pub(crate) mod teardown;

pub(crate) use ctx::Keying;
pub(crate) use ctx::OutputMode;
pub use ctx::ProcessCtx;
pub(crate) use idle::GuestWaits;
pub(crate) use residency::ProcessResidency;

use crate::rt::Instant;
use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering::Relaxed};
use std::sync::{Arc, LazyLock, Mutex, RwLock};
use std::time::Duration;

use crate::rt::JoinHandle;
use anyhow::{Result, anyhow};
use tokio::sync::oneshot;
use uuid::Uuid;

type SharedResultTx = Arc<Mutex<Option<oneshot::Sender<Result<String, String>>>>>;

use crate::policy::{Arrival, By, Outcome};
use crate::server::{self, ClientId};
use crate::service::{ServiceHandler, ServiceMap};
use crate::slot::Slot;

use self::ordered::{OrderedPermit, OrderedSemaphore};
use super::linker;
use super::program::Program;

const RUN_INTERFACE: &str = "pie:inferlet/run@0.3.0";
const HANDLER_INTERFACE: &str = "pie:inferlet/handler@0.3.0";

/// The failure `call_err` is, as a process's result says it: a planner
/// error in its chain leads the text with its code, found by type.
fn trap_text(call_err: &wasmtime::Error, stderr: Option<String>) -> String {
    let text = trapped(call_err, stderr);
    match call_err
        .chain()
        .find_map(|cause| cause.downcast_ref::<crate::planner::PlannerError>())
    {
        Some(error) => error.lead(text),
        None => text,
    }
}

/// `instance`'s `run` on `input`: a `world inferlet` program's launch.
async fn call_run(
    store: &mut wasmtime::Store<ProcessCtx>,
    instance: &wasmtime::component::Instance,
    input: String,
) -> Result<String, String> {
    let Some((_, run_export)) = instance.get_export(&mut *store, None, RUN_INTERFACE) else {
        return Err(
            match instance.get_export(&mut *store, None, HANDLER_INTERFACE) {
                Some(_) => "this program is a driver (`world driver`, it exports `handler`): a \
                        `[routes]` entry mounts it, and `pie run` launches a `world inferlet` \
                        program, which exports `run`"
                    .to_string(),
                None => "No 'run' interface found".to_string(),
            },
        );
    };
    let (_, run_func_export) = instance
        .get_export(&mut *store, Some(&run_export), "run")
        .ok_or_else(|| "No 'run' function found".to_string())?;
    let run_func = instance
        .get_typed_func::<(&str,), (Result<String, String>,)>(&mut *store, &run_func_export)
        .map_err(|e| format!("Failed to get 'run' function: {e:?}"))?;
    // A script's component is its language component; the script itself
    // rides in the launch input.
    let input = match store.data().script() {
        Some(script) => script.envelope(&input),
        None => input,
    };
    let (pid, waits) = (store.data().id(), store.data().guest_waits());
    let call = run_func.call_async(&mut *store, (&input,));
    match idle::idling(pid, waits, call).await {
        Ok((result,)) => result,
        Err(call_err) => Err(trap_text(&call_err, store.data().stderr_said())),
    }
}

/// `instance`'s `serve` on `served`'s request: a `world driver` program's
/// launch. Its response goes to the request's sink, whole or as it was
/// streamed; a failure before any of it went out answers a bare 500 that
/// names the failure's logged request id, and one after aborts what was
/// sent.
async fn call_serve(
    store: &mut wasmtime::Store<ProcessCtx>,
    instance: &wasmtime::component::Instance,
    served: Served,
) -> Result<String, String> {
    use crate::inferlet::host::pie::inferlet::serve::Request;
    use crate::inferlet::host::serve::{Body, Response};
    use wasmtime::component::Resource;
    use wasmtime_wasi::WasiView;

    let Served {
        request,
        args,
        sink,
        request_id,
        ..
    } = served;
    let Some((_, handler)) = instance.get_export(&mut *store, None, HANDLER_INTERFACE) else {
        let why = "this program is no driver: a `[routes]` entry mounts a `world driver` \
                   program, which exports `handler`, and this one exports `run` (`pie run` \
                   launches it)";
        serve_failed(&sink, &request_id, false, why).await;
        return Err(why.to_string());
    };
    let Some((_, serve_export)) = instance.get_export(&mut *store, Some(&handler), "serve") else {
        serve_failed(&sink, &request_id, false, "the driver exports no `serve`").await;
        return Err("No 'serve' function found".to_string());
    };
    let serve = match instance
        .get_typed_func::<(Request, &str), (Resource<Response>,)>(&mut *store, &serve_export)
    {
        Ok(serve) => serve,
        Err(why) => {
            let why = format!("the driver's `serve` is not the host's: {why:#}");
            serve_failed(&sink, &request_id, false, &why).await;
            return Err(why);
        }
    };
    let content_type = request
        .headers
        .iter()
        .find(|(name, _)| name.eq_ignore_ascii_case("content-type"))
        .map(|(_, value)| value.clone())
        .unwrap_or_default();
    let body = Body::new(request.body, content_type);
    let body = match store.data_mut().ctx().table.push(body) {
        Ok(body) => body,
        Err(why) => {
            let why = format!("the request body is not held: {why}");
            serve_failed(&sink, &request_id, false, &why).await;
            return Err(why);
        }
    };
    store.data_mut().set_serve_sink(sink.clone());
    let request = Request {
        method: request.method,
        path: request.path,
        query: request.query,
        headers: request.headers,
        websocket: request.websocket,
        body,
    };
    let (pid, waits) = (store.data().id(), store.data().guest_waits());
    let call = serve.call_async(&mut *store, (request, &args));
    match idle::idling(pid, waits, call).await {
        Ok((response,)) => match store.data_mut().ctx().table.delete(response) {
            Ok(Response::Whole { .. }) if store.data().serve_opened() => {
                let why = "the driver opened a body stream and returned a whole response";
                serve_failed(&sink, &request_id, true, why).await;
                Err(why.to_string())
            }
            Ok(Response::Streamed) if !store.data().serve_finished() => {
                let why = "the driver returned a body stream it never finished";
                serve_failed(&sink, &request_id, true, why).await;
                Err(why.to_string())
            }
            Ok(response) => {
                response.send(&sink).await;
                Ok(String::new())
            }
            Err(why) => {
                let why = format!("the driver's response is not the host's: {why}");
                serve_failed(&sink, &request_id, store.data().serve_opened(), &why).await;
                Err(why)
            }
        },
        Err(call_err) => {
            let why = trap_text(&call_err, store.data().stderr_said());
            serve_failed(&sink, &request_id, store.data().serve_opened(), &why).await;
            Err(why)
        }
    }
}

/// Answers a served request whose driver failed: an abort where its
/// response went out in part, else a 500 that names only a request id,
/// under which `why` is logged.
async fn serve_failed(
    sink: &crate::inferlet::host::serve::ServeSink,
    request_id: &str,
    opened: bool,
    why: &str,
) {
    use crate::inferlet::host::serve::{Response, ServeEvent};
    if opened {
        tracing::error!(%request_id, %why, "served request aborted");
        let _ = sink.send(ServeEvent::Abort).await;
        return;
    }
    tracing::error!(%request_id, %why, "served request failed");
    Response::Whole {
        status: 500,
        headers: vec![
            (
                "content-type".to_string(),
                "text/plain; charset=utf-8".to_string(),
            ),
            ("x-request-id".to_string(), request_id.to_string()),
        ],
        body: bytes::Bytes::from(format!("internal error (request {request_id})\n")),
    }
    .send(sink)
    .await;
}

/// An HTTP request a driver serves, as its route hands it over.
pub(crate) struct ServedRequest {
    pub method: crate::inferlet::host::pie::inferlet::serve::Method,
    pub path: String,
    pub query: String,
    pub headers: Vec<(String, String)>,
    pub websocket: bool,
    pub body: crate::inferlet::host::serve::Arriving,
}

/// A launch that serves a request: what its driver's `serve` is called
/// with, and where the response goes.
pub(crate) struct Served {
    pub request: ServedRequest,
    /// The route's args, as JSON.
    pub args: String,
    pub sink: crate::inferlet::host::serve::ServeSink,
    /// The route's prefix, which its driver's log lines name.
    pub route: String,
    /// The id its log lines and a failure's 500 name.
    pub request_id: String,
}

/// The served request of each launch that serves one, taken as it runs.
static SERVED: LazyLock<Mutex<HashMap<ProcessId, Served>>> = LazyLock::new(Default::default);

static RESTARTABLE: LazyLock<RwLock<HashSet<ProcessId>>> = LazyLock::new(Default::default);
static RESTART_REQUESTED: LazyLock<RwLock<HashSet<ProcessId>>> = LazyLock::new(Default::default);
/// Sentinel stored in [`CLIENT_IDS`] when a process has no attached client.
pub(crate) const NO_CLIENT_ID: u64 = u64::MAX;
static CLIENT_IDS: LazyLock<RwLock<HashMap<ProcessId, Arc<AtomicU64>>>> =
    LazyLock::new(Default::default);

pub(crate) fn client_id_slot(process_id: ProcessId) -> Option<Arc<AtomicU64>> {
    CLIENT_IDS.read().unwrap().get(&process_id).cloned()
}

pub(crate) fn decode_client_id(raw: u64) -> Option<ClientId> {
    if raw == NO_CLIENT_ID {
        None
    } else {
        u32::try_from(raw).ok()
    }
}

fn encode_client_id(id: Option<ClientId>) -> u64 {
    id.map_or(NO_CLIENT_ID, u64::from)
}

pub(crate) fn declare_restartable(process_id: ProcessId) {
    RESTARTABLE.write().unwrap().insert(process_id);
}

pub(crate) fn is_restartable(process_id: ProcessId) -> bool {
    RESTARTABLE.read().unwrap().contains(&process_id)
}

pub(crate) fn request_restart(process_id: ProcessId) -> bool {
    if !is_restartable(process_id) {
        return false;
    }
    RESTART_REQUESTED.write().unwrap().insert(process_id);
    true
}

static RESTART_ALIAS: LazyLock<RwLock<HashMap<ProcessId, ProcessId>>> =
    LazyLock::new(Default::default);

pub fn resolve(process_id: ProcessId) -> ProcessId {
    RESTART_ALIAS
        .read()
        .unwrap()
        .get(&process_id)
        .copied()
        .unwrap_or(process_id)
}

fn restart_requested(process_id: ProcessId) -> bool {
    RESTART_REQUESTED.read().unwrap().contains(&process_id)
}

fn forget_restart_state(process_id: ProcessId) {
    RESTARTABLE.write().unwrap().remove(&process_id);
    RESTART_REQUESTED.write().unwrap().remove(&process_id);
}

static RESTART_TOTAL: AtomicUsize = AtomicUsize::new(0);

#[derive(Debug, Clone)]
pub enum ProcessEvent {
    Stdout(String),
    Stderr(String),
    Message(String),
    Return(String),
    Error(String),
}

impl ProcessEvent {
    pub fn name(&self) -> &'static str {
        match self {
            Self::Stdout(_) => "stdout",
            Self::Stderr(_) => "stderr",
            Self::Message(_) => "message",
            Self::Return(_) => "return",
            Self::Error(_) => "error",
        }
    }

    pub fn value(&self) -> &str {
        match self {
            Self::Stdout(v)
            | Self::Stderr(v)
            | Self::Message(v)
            | Self::Return(v)
            | Self::Error(v) => v,
        }
    }
}

pub type ProcessId = Uuid;

static SERVICES: LazyLock<ServiceMap<ProcessId, Message>> = LazyLock::new(ServiceMap::new);

static ADMISSION: Slot<Option<Arc<OrderedSemaphore>>> = Slot::new();
static BIND_ADMISSION: Slot<Option<Arc<OrderedSemaphore>>> = Slot::new();
static PREWARM_ADMISSION: Slot<Option<Arc<OrderedSemaphore>>> = Slot::new();
static EXECUTION_SLOT_CAPACITY: Slot<Option<usize>> = Slot::new();
/// Dropping an unused or paused seat returns both permits, execution first.
/// On exit, teardown or unregistering returns bind through the batch hold.
#[derive(Default)]
pub(crate) struct Seat {
    exec: Option<OrderedPermit>,
    bind: Option<OrderedPermit>,
}

static SEATS: LazyLock<Mutex<HashMap<ProcessId, Seat>>> = LazyLock::new(Default::default);

fn seats_held() -> std::sync::MutexGuard<'static, HashMap<ProcessId, Seat>> {
    SEATS.lock().expect("seats lock poisoned")
}

pub(crate) fn seats_capped() -> bool {
    ADMISSION.get().flatten().is_some() || BIND_ADMISSION.get().flatten().is_some()
}

fn take_permits(pid: ProcessId) -> Option<Seat> {
    seats_held().remove(&pid)
}

pub(crate) enum BindRelease {
    Immediate,
    RespectBatchHold,
}

/// Returns whether the process gave back an execution permit.
pub(crate) fn vacate_seat(pid: ProcessId, release: BindRelease) -> bool {
    let Some(mut seat) = take_permits(pid) else {
        return false;
    };
    let seated = seat.exec.is_some();
    if seated {
        crate::scheduler::worker::notify_execution_slot_released(pid);
    }
    if matches!(release, BindRelease::RespectBatchHold) {
        release_bind_permit(seat.bind.take());
    }
    seated
}

pub(crate) fn admission_gates() -> [Option<Arc<OrderedSemaphore>>; 2] {
    [BIND_ADMISSION.get().flatten(), ADMISSION.get().flatten()]
}

pub(crate) async fn take_seat(
    pid: ProcessId,
    planner: Option<&crate::planner::ResidencyPlanner>,
    mut bind: Option<OrderedPermit>,
    [bind_gate, exec_gate]: [Option<Arc<OrderedSemaphore>>; 2],
) -> Option<Seat> {
    loop {
        let mut seat = Seat {
            exec: None,
            bind: bind.take(),
        };
        let acquire = async {
            if seat.bind.is_none()
                && let Some(gate) = &bind_gate
            {
                seat.bind = Some(gate.clone().acquire_owned(pid).await);
            }
            if let Some(gate) = &exec_gate {
                let _queued = AdmissionQueued::enter(pid);
                seat.exec = Some(gate.clone().acquire_owned(pid).await);
            }
        };
        let wait = |ready| crate::planner::ResidencyPlanner::wait_for_state(planner, pid, ready);
        if tokio::select! {
            _ = wait(false) => false,
            _ = acquire => planner.map_or_else(|| !crate::policy::schedule::held(pid), |p| p.start_state(pid)),
        } {
            return Some(seat);
        }
        drop(seat);
        if !wait(true).await {
            return None;
        }
    }
}

pub(crate) fn reseat(pid: ProcessId, seat: Seat) {
    let seated = seat.exec.is_some();
    let replaced = seats_held().insert(pid, seat);
    drop(replaced);
    if seated {
        crate::scheduler::worker::notify_execution_slot_consumed(pid);
    }
}

pub(crate) fn execution_slot_capacity() -> Option<usize> {
    EXECUTION_SLOT_CAPACITY.get().flatten()
}

/// How long a process waits at one step of a fire's path before it says
/// so, and again after each such span.
const STEP_SAYS_AFTER: std::time::Duration = std::time::Duration::from_secs(5);

/// A wait said once an episode: at INFO when it is first known, at DEBUG
/// while it repeats, and at INFO again as it ends, with how long it ran.
#[derive(Debug, Default)]
pub(crate) struct WaitEpisode {
    since: Option<Instant>,
}

impl WaitEpisode {
    /// The wait is seen now: true the first time in its episode, the one
    /// said at INFO.
    pub(crate) fn seen(&mut self) -> bool {
        if self.since.is_some() {
            return false;
        }
        self.since = Some(Instant::now());
        true
    }

    /// The wait is over: how long since its episode was first seen, `None`
    /// where none was under way (nothing to say).
    pub(crate) fn end(&mut self) -> Option<std::time::Duration> {
        self.since.take().map(|since| since.elapsed())
    }
}

/// Whether a wait stage is one on the planner or a store (its process
/// blocked until room, a grant, its restore, a segment, a fire span or a
/// rung comes), not a request the engine's lane answers on its own.
pub(crate) fn blocks_on_planner(stage: &str) -> bool {
    matches!(
        stage,
        "plan: the planner's grant"
            | "plan: resident again"
            | "bind: resident again"
            | "bind: room for its guest state"
            | "bind: a segment for its guest state"
            | "bind: the program's fire span"
            | "enqueue: the activation rung"
            | "bind: its pair's move"
            | "seat the lanes"
            | "plan: pages another pass computes"
    )
}

/// Awaits `wait`, input from outside the runtime that `pid`'s guest
/// blocks on: a session receive, a timer, an HTTP response. Ready at once,
/// it parks nothing. Pending, the process's lanes are parked first: no
/// frame waits on a guest that waits on the outside, and each lane rejoins
/// with its own next submit. A guest that computes, or waits on its own
/// fires and channels, never comes here and stays awaited.
pub(crate) async fn away_while<F: std::future::Future>(pid: ProcessId, wait: F) -> F::Output {
    let mut wait = std::pin::pin!(wait);
    let first = std::future::poll_fn(|cx| std::task::Poll::Ready(wait.as_mut().poll(cx))).await;
    if let std::task::Poll::Ready(output) = first {
        return output;
    }
    crate::scheduler::worker::notify_owner_away(pid);
    wait.await
}

/// Awaits `step`, saying once [`STEP_SAYS_AFTER`] has passed that process
/// `pid` waits at `stage` (each span after that at DEBUG), and once more as
/// the wait ends, with its duration: what a stall on the way from a process
/// to the lane is read from (seats, bind, plan, enqueue). Outside a runtime
/// it only awaits.
pub(crate) async fn said<F: std::future::Future>(
    stage: &'static str,
    pid: ProcessId,
    step: F,
) -> F::Output {
    if tokio::runtime::Handle::try_current().is_err() {
        return step.await;
    }
    tokio::pin!(step);
    // A wait on the planner or a store: the owner is blocked only where the
    // planner or the store actually parks it ([`parks_here`]: queued for
    // room, a restore turn, a pair's move, a rung, a segment), and no frame
    // waits on its lanes meanwhile (the soaks' self-cycle: a frame held for
    // lanes whose owners waited on grants, an eviction waiting on that
    // frame's fire, the grants on the eviction). A wait that is merely not
    // ready on its first poll parks nothing (marked so, microsecond waits
    // flapped owners in and out of a frame's expected lanes).
    if blocks_on_planner(stage) {
        return WAITING_OWNER
            .scope(pid, said_waiting(stage, pid, step))
            .await;
    }
    said_waiting(stage, pid, step).await
}

tokio::task_local! {
    /// The process whose wait on the planner or a store this task is in
    /// ([`said`]), for [`parks_here`].
    static WAITING_OWNER: ProcessId;
}

/// How many parks each process stands in now ([`parks_here`]).
static PARKED: std::sync::LazyLock<std::sync::Mutex<HashMap<ProcessId, u32>>> =
    std::sync::LazyLock::new(Default::default);

/// The planner or a store parks the wait this task is in ([`said`]) until
/// the returned guard drops: its owner is told blocked (no frame waits on
/// its lanes) at its first park, and unblocked as its last ends, before
/// control goes back to its guest. `None` outside such a wait.
#[must_use]
pub(crate) fn parks_here() -> Option<Parked> {
    let pid = WAITING_OWNER.try_with(|pid| *pid).ok()?;
    let first = {
        let mut parked = PARKED.lock().unwrap();
        let count = parked.entry(pid).or_default();
        *count += 1;
        *count == 1
    };
    if first {
        crate::scheduler::worker::notify_owner_blocked(pid);
    }
    Some(Parked(pid))
}

/// A park of a process's wait ([`parks_here`]); its end unblocks the owner
/// once no other park of it stands.
pub(crate) struct Parked(ProcessId);

impl Drop for Parked {
    fn drop(&mut self) {
        let last = {
            let mut parked = PARKED.lock().unwrap();
            match parked.get_mut(&self.0) {
                Some(count) if *count > 1 => {
                    *count -= 1;
                    false
                }
                _ => {
                    parked.remove(&self.0);
                    true
                }
            }
        };
        if last {
            crate::scheduler::worker::notify_owner_unblocked(self.0);
        }
    }
}

async fn said_waiting<F: std::future::Future>(
    stage: &'static str,
    pid: ProcessId,
    mut step: std::pin::Pin<&mut F>,
) -> F::Output {
    let started = Instant::now();
    let mut episode = WaitEpisode::default();
    loop {
        match crate::rt::time::timeout(STEP_SAYS_AFTER, &mut step).await {
            Ok(output) => {
                if episode.end().is_some() {
                    tracing::info!(
                        stage,
                        %pid,
                        waited_ms = started.elapsed().as_millis() as u64,
                        "a process waited on its way to a fire"
                    );
                }
                return output;
            }
            Err(_) if episode.seen() => tracing::info!(
                stage,
                %pid,
                waited_s = started.elapsed().as_secs(),
                "a process waits on its way to a fire"
            ),
            Err(_) => tracing::debug!(
                stage,
                %pid,
                waited_s = started.elapsed().as_secs(),
                "a process still waits on its way to a fire"
            ),
        }
    }
}

pub fn live_count() -> usize {
    SERVICES.len()
}

pub fn seats() -> (usize, usize) {
    let live = live_count();
    let running = match (ADMISSION.get().flatten(), execution_slot_capacity()) {
        (Some(semaphore), Some(capacity)) => capacity.saturating_sub(semaphore.available_permits()),
        _ => live,
    }
    .min(live);
    (running, live - running)
}

static PROCESS_COMPLETED: AtomicU64 = AtomicU64::new(0);
static PROCESS_ADMISSION_WAIT_US: AtomicU64 = AtomicU64::new(0);
static PROCESS_INSTANTIATE_US: AtomicU64 = AtomicU64::new(0);
static PROCESS_CONTEXT_REGISTER_US: AtomicU64 = AtomicU64::new(0);
static PROCESS_WASM_RUN_US: AtomicU64 = AtomicU64::new(0);
static PROCESS_LAST_ADMISSION_WAIT_US: AtomicU64 = AtomicU64::new(0);
static PROCESS_LAST_INSTANTIATE_US: AtomicU64 = AtomicU64::new(0);
static PROCESS_LAST_CONTEXT_REGISTER_US: AtomicU64 = AtomicU64::new(0);
static PROCESS_LAST_WASM_RUN_US: AtomicU64 = AtomicU64::new(0);

#[derive(Debug, Clone, Copy, Default, serde::Serialize)]
pub struct RuntimeProcessStats {
    pub completed: u64,
    pub cumulative_admission_wait_us: u64,
    pub avg_admission_wait_us: u64,
    pub last_admission_wait_us: u64,
    pub cumulative_instantiate_us: u64,
    pub avg_instantiate_us: u64,
    pub last_instantiate_us: u64,
    pub cumulative_context_register_us: u64,
    pub avg_context_register_us: u64,
    pub last_context_register_us: u64,
    pub cumulative_wasm_run_us: u64,
    pub avg_wasm_run_us: u64,
    pub last_wasm_run_us: u64,
}

fn duration_us(d: Duration) -> u64 {
    d.as_micros().min(u128::from(u64::MAX)) as u64
}

fn record_process_timing(
    admission_wait_us: u64,
    instantiate_us: u64,
    context_register_us: u64,
    wasm_run_us: u64,
) {
    PROCESS_COMPLETED.fetch_add(1, Relaxed);
    PROCESS_ADMISSION_WAIT_US.fetch_add(admission_wait_us, Relaxed);
    PROCESS_INSTANTIATE_US.fetch_add(instantiate_us, Relaxed);
    PROCESS_CONTEXT_REGISTER_US.fetch_add(context_register_us, Relaxed);
    PROCESS_WASM_RUN_US.fetch_add(wasm_run_us, Relaxed);
    PROCESS_LAST_ADMISSION_WAIT_US.store(admission_wait_us, Relaxed);
    PROCESS_LAST_INSTANTIATE_US.store(instantiate_us, Relaxed);
    PROCESS_LAST_CONTEXT_REGISTER_US.store(context_register_us, Relaxed);
    PROCESS_LAST_WASM_RUN_US.store(wasm_run_us, Relaxed);
}

pub fn get_runtime_stats() -> RuntimeProcessStats {
    let completed = PROCESS_COMPLETED.load(Relaxed);
    let admission = PROCESS_ADMISSION_WAIT_US.load(Relaxed);
    let instantiate = PROCESS_INSTANTIATE_US.load(Relaxed);
    let context_register = PROCESS_CONTEXT_REGISTER_US.load(Relaxed);
    let wasm_run = PROCESS_WASM_RUN_US.load(Relaxed);
    RuntimeProcessStats {
        completed,
        cumulative_admission_wait_us: admission,
        avg_admission_wait_us: admission.checked_div(completed).unwrap_or(0),
        last_admission_wait_us: PROCESS_LAST_ADMISSION_WAIT_US.load(Relaxed),
        cumulative_instantiate_us: instantiate,
        avg_instantiate_us: instantiate.checked_div(completed).unwrap_or(0),
        last_instantiate_us: PROCESS_LAST_INSTANTIATE_US.load(Relaxed),
        cumulative_context_register_us: context_register,
        avg_context_register_us: context_register.checked_div(completed).unwrap_or(0),
        last_context_register_us: PROCESS_LAST_CONTEXT_REGISTER_US.load(Relaxed),
        cumulative_wasm_run_us: wasm_run,
        avg_wasm_run_us: wasm_run.checked_div(completed).unwrap_or(0),
        last_wasm_run_us: PROCESS_LAST_WASM_RUN_US.load(Relaxed),
    }
}

pub fn init_admission(max_concurrent: Option<usize>) {
    let limit = max_concurrent.filter(|&n| n > 0);
    // Passed in this order: none passes a gate ahead of a higher key
    // waiting at an earlier one. With no count stated the planner settles
    // contention.
    let prewarm = Some(OrderedSemaphore::new(
        "prewarm",
        limit.unwrap_or(usize::MAX / 2),
        true,
    ));
    const STAGED_COHORTS: usize = 1;
    let earlier = |gates: &[&Option<Arc<OrderedSemaphore>>]| -> Vec<Arc<OrderedSemaphore>> {
        gates
            .iter()
            .filter_map(|gate| gate.as_ref().map(Arc::clone))
            .collect()
    };
    let bind_ahead = limit.map(|n| OrderedSemaphore::after("bind", n, true, earlier(&[&prewarm])));
    // Execution looks back at bind alone: what waits before bind is bind's
    // to order, and a process there may wait on bind permits that
    // execution's own waiters hold.
    let sem = limit.map(|n| {
        // A hold can arrive after a request has bound.
        OrderedSemaphore::after("execution", n, true, earlier(&[&bind_ahead]))
    });
    BIND_STAGED_RESERVE.store(
        limit.map_or(0, |n| n.saturating_mul(STAGED_COHORTS)),
        Relaxed,
    );
    assert!(
        EXECUTION_SLOT_CAPACITY.set(limit).is_ok(),
        "execution slot capacity already initialized"
    );
    assert!(
        ADMISSION.set(sem).is_ok(),
        "admission controller already initialized"
    );
    assert!(
        BIND_ADMISSION.set(bind_ahead).is_ok(),
        "bind admission controller already initialized"
    );
    assert!(
        PREWARM_ADMISSION.set(prewarm).is_ok(),
        "prewarm admission controller already initialized"
    );
}

struct AdmissionQueued(ProcessId);

impl AdmissionQueued {
    fn enter(pid: ProcessId) -> Self {
        crate::scheduler::worker::notify_admission_queued(pid);
        Self(pid)
    }
}

impl Drop for AdmissionQueued {
    fn drop(&mut self) {
        crate::scheduler::worker::notify_admission_dequeued(self.0);
    }
}

static BIND_STAGED_RESERVE: AtomicUsize = AtomicUsize::new(0);

fn open_staged_bind_pool() {
    let reserve = BIND_STAGED_RESERVE.swap(0, Relaxed);
    if reserve == 0 {
        return;
    }
    if let Some(Some(semaphore)) = BIND_ADMISSION.get() {
        semaphore.add_permits(reserve);
    }
}

static BIND_RELEASE_HOLD: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static HELD_BIND_PERMITS: Mutex<Vec<OrderedPermit>> = Mutex::new(Vec::new());

pub(crate) fn release_bind_permit(permit: Option<OrderedPermit>) {
    let Some(permit) = permit else {
        return;
    };
    if BIND_RELEASE_HOLD.load(Relaxed) {
        let mut held = HELD_BIND_PERMITS
            .lock()
            .expect("held bind permits lock poisoned");
        if BIND_RELEASE_HOLD.load(Relaxed) {
            held.push(permit);
            return;
        }
    }
    drop(permit);
}

pub(crate) fn set_bind_release_hold(hold: bool) {
    if !BIND_RELEASE_HOLD.swap(hold, Relaxed) || hold {
        return;
    }
    let drained = {
        let mut held = HELD_BIND_PERMITS
            .lock()
            .expect("held bind permits lock poisoned");
        std::mem::take(&mut *held)
    };
    drop(drained);
}

#[cfg_attr(
    target_arch = "wasm32",
    allow(dead_code, reason = "no policy runs in the browser")
)]
pub(crate) fn regrant_admission() {
    let staged = {
        let mut seats = seats_held();
        let schedule = crate::policy::schedule::current();
        let held = |pid| schedule.as_ref().is_some_and(|s| s.held(pid));
        seats
            .iter_mut()
            .filter(|(pid, seat)| seat.exec.is_none() && seat.bind.is_some() && held(**pid))
            .map(|(_, seat)| std::mem::take(seat))
            .collect::<Vec<_>>()
    };
    drop(staged);
    for gate in [&PREWARM_ADMISSION, &BIND_ADMISSION, &ADMISSION] {
        if let Some(Some(semaphore)) = gate.get() {
            semaphore.regrant();
        }
    }
}

/// Forgets the boot's gates, seats and processes, for
/// [`crate::bootstrap::reset`].
pub(crate) fn reset() {
    BIND_RELEASE_HOLD.store(false, Relaxed);
    HELD_BIND_PERMITS
        .lock()
        .expect("held bind permits lock poisoned")
        .clear();
    seats_held().clear();
    for gate in [&PREWARM_ADMISSION, &BIND_ADMISSION, &ADMISSION] {
        gate.clear();
    }
    EXECUTION_SLOT_CAPACITY.clear();
    BIND_STAGED_RESERVE.store(0, Relaxed);
    SERVICES.clear();
    RESTARTABLE.write().unwrap().clear();
    RESTART_REQUESTED.write().unwrap().clear();
    RESTART_ALIAS.write().unwrap().clear();
    RESTART_TOTAL.store(0, Relaxed);
    PARKED.lock().unwrap().clear();
    for count in [
        &PROCESS_COMPLETED,
        &PROCESS_ADMISSION_WAIT_US,
        &PROCESS_INSTANTIATE_US,
        &PROCESS_CONTEXT_REGISTER_US,
        &PROCESS_WASM_RUN_US,
        &PROCESS_LAST_ADMISSION_WAIT_US,
        &PROCESS_LAST_INSTANTIATE_US,
        &PROCESS_LAST_CONTEXT_REGISTER_US,
        &PROCESS_LAST_WASM_RUN_US,
    ] {
        count.store(0, Relaxed);
    }
    crate::inferlet::host::frames::reset();
    residency::reset();
}

pub(crate) async fn ensure_bind_admitted(ctx: &mut ProcessCtx) {
    if ctx.execution_admitted() {
        return;
    }
    let pid = ctx.id();
    if let Some(gate) = BIND_ADMISSION.get().flatten() {
        while seats_held()
            .get(&pid)
            .is_none_or(|seat| seat.bind.is_none())
        {
            let permit = gate.clone().handoff(pid, ctx.take_prewarm_permit()).await;
            let mut seats = seats_held();
            if !crate::policy::schedule::held(pid) {
                seats.entry(pid).or_default().bind = Some(permit);
            }
        }
    }
    drop(ctx.take_prewarm_permit());
}

pub(crate) async fn ensure_execution_admitted(ctx: &mut ProcessCtx) {
    ensure_bind_admitted(ctx).await;
    if ctx.execution_admitted() {
        return;
    }
    let started = Instant::now();
    let pid = ctx.id();
    let planner = crate::planner::planner_of(pid);
    let bind = seats_held().get_mut(&pid).and_then(|seat| seat.bind.take());
    let Some(seat) = take_seat(pid, planner.as_deref(), bind, admission_gates()).await else {
        return;
    };
    let seated = seat.exec.is_some();
    if let Some(gate) = ADMISSION.get().flatten()
        && gate.available_permits() == 0
    {
        open_staged_bind_pool();
    }
    reseat(pid, seat);
    ctx.admit_execution(seated, duration_us(started.elapsed()));
    if let Some(planner) = planner {
        planner.note_admitted(ctx.id());
    }
    crate::store::waiting::left(ctx.id());
    crate::policy::report(crate::policy::Event::Started(ctx.id()));
}

#[allow(
    clippy::too_many_arguments,
    reason = "one spawn request, as its callers have it"
)]
pub(crate) fn spawn(
    username: String,
    program: Program,
    input: String,
    files: Arc<client::Files>,
    client_id: Option<ClientId>,
    capture_outputs: bool,
    result_tx: Option<oneshot::Sender<Result<String, String>>>,
    lease: Option<crate::handle::Lease>,
    arrival: Arrival,
    executors: Vec<String>,
) -> Result<ProcessId> {
    spawn_inner(
        username,
        program,
        input,
        files,
        client_id,
        capture_outputs,
        Arc::new(Mutex::new(result_tx)),
        None,
        None,
        lease,
        arrival,
        executors,
        false,
        None,
    )
    .map(|(id, _)| id)
}

/// Launches `program`, a driver, to serve one request: its response goes
/// to `served.sink` as it is made, and the launch sends nothing else.
/// The process's id, and how it ended once it has: its result, the error
/// text it was ended by where it failed (a planner's ends it led by its
/// code, `[never_fits] `).
pub(crate) fn spawn_served(
    username: String,
    program: Program,
    served: Served,
    arrival: Arrival,
    executors: Vec<String>,
) -> Result<(ProcessId, oneshot::Receiver<Result<String, String>>)> {
    let (ended, ending) = oneshot::channel();
    spawn_inner(
        username,
        program,
        String::new(),
        Arc::new(client::Files::new()),
        None,
        false,
        Arc::new(Mutex::new(Some(ended))),
        None,
        None,
        None,
        arrival,
        executors,
        false,
        Some(served),
    )
    .map(|(id, _)| (id, ending))
}

/// [`spawn`], with a watch on the process's full departure taken as its id
/// is made, before it holds anything or runs: its departure cannot be
/// missed.
#[allow(
    clippy::too_many_arguments,
    reason = "one spawn request, as its callers have it"
)]
pub(crate) fn spawn_watched(
    username: String,
    program: Program,
    input: String,
    files: Arc<client::Files>,
    client_id: Option<ClientId>,
    capture_outputs: bool,
    result_tx: Option<oneshot::Sender<Result<String, String>>>,
    lease: Option<crate::handle::Lease>,
    arrival: Arrival,
    executors: Vec<String>,
) -> Result<(ProcessId, crate::planner::DepartureWatch)> {
    let (id, watch) = spawn_inner(
        username,
        program,
        input,
        files,
        client_id,
        capture_outputs,
        Arc::new(Mutex::new(result_tx)),
        None,
        None,
        lease,
        arrival,
        executors,
        true,
        None,
    )?;
    Ok((id, watch.expect("a watch was asked for")))
}

#[allow(
    clippy::too_many_arguments,
    reason = "one spawn request, as its callers have it"
)]
fn spawn_inner(
    username: String,
    program: Program,
    input: String,
    files: Arc<client::Files>,
    client_id: Option<ClientId>,
    capture_outputs: bool,
    result_tx: SharedResultTx,
    inherit_seq: Option<u64>,
    inherit_client_pid: Option<ProcessId>,
    lease: Option<crate::handle::Lease>,
    arrival: Arrival,
    executors: Vec<String>,
    watch_departure: bool,
    served: Option<Served>,
) -> Result<(ProcessId, Option<crate::planner::DepartureWatch>)> {
    let _weights = crate::model::reload::launching()?;
    let id = Uuid::new_v4();
    // Before anything is held under the id, so no departure is missed.
    let watch = watch_departure.then(|| crate::planner::DepartureWatch::new(id));
    // The workers the cluster names to run its passes, best first: the
    // offload's alone, before the process can run one.
    crate::offload::executors::set(id, executors.clone());
    crate::policy::schedule::alias(id, inherit_client_pid.unwrap_or(id));
    crate::planner::assign(id, inherit_client_pid);
    // Its handles' pages are where they are: it goes to them.
    if let Some(engine) = lease.as_ref().and_then(crate::handle::Lease::engine) {
        crate::planner::place(id, engine);
    }
    let departure = crate::planner::planner_of(id).and_then(|planner| {
        match inherit_seq {
            Some(seq) => planner.register_with_seq(id, seq),
            None => planner.register(id),
        }
        planner.departure(id)
    });
    let process = Process::new(
        id,
        inherit_client_pid.unwrap_or(id),
        username,
        program,
        input,
        files,
        client_id,
        capture_outputs,
        result_tx,
        lease,
        arrival,
        executors,
        departure,
    );
    if let Some(served) = served {
        SERVED.lock().unwrap().insert(id, served);
    }
    if let Err(error) = SERVICES.spawn(id, || process) {
        SERVED.lock().unwrap().remove(&id);
        if let Some(planner) = crate::planner::planner_of(id) {
            planner.unregister(id);
        }
        crate::planner::release(id);
        crate::offload::executors::forget(id);
        return Err(error);
    }

    Ok((id, watch))
}

pub async fn attach(process_id: ProcessId, client_id: ClientId) -> Result<()> {
    let process_id = resolve(process_id);
    let (tx, rx) = oneshot::channel();
    SERVICES.send(
        &process_id,
        Message::AttachClient {
            client_id,
            response: tx,
        },
    )?;
    rx.await?
}

pub fn detach(process_id: ProcessId) {
    let _ = SERVICES.send(&resolve(process_id), Message::DetachClient);
}

/// Ends a process on its owner's behalf, never re-running it. A send that
/// misses because a restart retired the resolved id follows the new alias.
pub fn terminate(process_id: ProcessId, result: Result<String, String>) {
    terminate_by(process_id, result, By::Client);
}

pub fn terminate_by(process_id: ProcessId, result: Result<String, String>, by: By) {
    let mut target = resolve(process_id);
    while !send_terminate(target, result.clone(), false, by) {
        let next = resolve(process_id);
        if next == target {
            return;
        }
        target = next;
    }
}

fn send_terminate(
    process_id: ProcessId,
    result: Result<String, String>,
    from_run: bool,
    by: By,
) -> bool {
    let sent = SERVICES
        .send(
            &process_id,
            Message::Terminate {
                result,
                from_run,
                by,
            },
        )
        .is_ok();
    if sent {
        crate::scheduler::worker::post_process_terminate(process_id);
    }
    sent
}

pub fn stdout(process_id: ProcessId, content: String) {
    let _ = SERVICES.send(&process_id, Message::Stdout { content });
}

pub fn stderr(process_id: ProcessId, content: String) {
    let _ = SERVICES.send(&process_id, Message::Stderr { content });
}

#[derive(Clone, Debug, PartialEq, Eq, serde::Serialize)]
pub struct Owner {
    pub tenant: String,
    pub username: String,
}

pub async fn get_owner(process_id: ProcessId) -> Result<Owner> {
    let (tx, rx) = oneshot::channel();
    SERVICES.send(&process_id, Message::GetOwner { response: tx })?;
    rx.await?
}

pub async fn get_client_id(process_id: ProcessId) -> Result<Option<ClientId>> {
    let (tx, rx) = oneshot::channel();
    SERVICES.send(&process_id, Message::GetClientId { response: tx })?;
    rx.await?
}

pub async fn get_stats(process_id: ProcessId) -> Result<ProcessStats> {
    let (tx, rx) = oneshot::channel();
    SERVICES.send(&process_id, Message::GetStats { response: tx })?;
    rx.await?
}

pub fn list() -> Vec<ProcessId> {
    SERVICES.keys()
}

#[derive(Debug, serde::Serialize)]
pub struct ProcessStats {
    pub id: String,
    #[serde(flatten)]
    pub owner: Owner,
    pub program: String,
    pub input: String,
    pub elapsed_secs: u64,
}

enum Message {
    AttachClient {
        client_id: ClientId,
        response: oneshot::Sender<Result<()>>,
    },
    DetachClient,
    Terminate {
        result: Result<String, String>,
        /// Only the run task's own end may be replaced by a parked restart.
        from_run: bool,
        by: By,
    },

    Stdout {
        content: String,
    },
    GetOwner {
        response: oneshot::Sender<Result<Owner>>,
    },
    Stderr {
        content: String,
    },
    GetClientId {
        response: oneshot::Sender<Result<Option<ClientId>>>,
    },
    GetStats {
        response: oneshot::Sender<Result<ProcessStats>>,
    },
}

const OUTPUT_BUFFER_CAP: usize = 4096;

/// A guest's trap as its error: the trap with its cause and wasm backtrace,
/// and what the guest last wrote to stderr (a Rust guest's panic message).
fn trapped(call_err: &impl std::fmt::Debug, stderr: Option<String>) -> String {
    match stderr {
        Some(said) => format!("Call error: {call_err:?}\nguest stderr:\n{said}"),
        None => format!("Call error: {call_err:?}"),
    }
}

struct Process {
    process_id: ProcessId,
    client_pid: ProcessId,
    username: String,
    program: Program,
    input: String,
    files: Arc<client::Files>,
    start_time: Instant,
    handle: JoinHandle<()>,
    client_id: Option<ClientId>,
    client_id_atomic: Arc<AtomicU64>,
    capture_outputs: bool,
    output_buffer: VecDeque<ProcessEvent>,
    result_tx: SharedResultTx,
    arrival: Arrival,
    /// Kept for a restart: the new process runs its passes where this one did.
    executors: Vec<String>,
    /// Its hold on its place in the planner, given up once it has left:
    /// the planner forgets it after this and its working sets' holds.
    departure: Option<Arc<crate::planner::Departure>>,
}

impl Process {
    fn owner(&self) -> Owner {
        Owner {
            tenant: self.arrival.tenant.clone(),
            username: self.username.clone(),
        }
    }

    #[allow(
        clippy::too_many_arguments,
        reason = "`spawn_inner`'s arguments, with both process ids known"
    )]
    fn new(
        process_id: ProcessId,
        client_pid: ProcessId,
        username: String,
        program: Program,
        input: String,
        files: Arc<client::Files>,
        client_id: Option<ClientId>,
        capture_outputs: bool,
        result_tx: SharedResultTx,
        lease: Option<crate::handle::Lease>,
        arrival: Arrival,
        executors: Vec<String>,
        departure: Option<Arc<crate::planner::Departure>>,
    ) -> Self {
        let task = Self::run(
            process_id,
            program.clone(),
            input.clone(),
            files.clone(),
            capture_outputs,
            result_tx.clone(),
            lease,
            arrival.clone(),
        );
        let handle = crate::rt::spawn(task);

        let client_id_atomic = Arc::new(AtomicU64::new(encode_client_id(client_id)));
        CLIENT_IDS
            .write()
            .unwrap()
            .insert(process_id, Arc::clone(&client_id_atomic));

        Process {
            process_id,
            client_pid,
            username,
            program,
            input,
            files,
            start_time: Instant::now(),
            handle,
            client_id,
            client_id_atomic,
            capture_outputs,
            output_buffer: VecDeque::new(),
            result_tx,
            arrival,
            executors,
            departure,
        }
    }

    fn set_client_id(&mut self, id: Option<ClientId>) {
        self.client_id = id;
        self.client_id_atomic
            .store(encode_client_id(id), std::sync::atomic::Ordering::Release);
    }

    fn deliver_event(&mut self, event: ProcessEvent) {
        if let Some(client_id) = self.client_id {
            if server::send_event(client_id, self.client_pid, &event).is_err() {
                self.set_client_id(None);
                self.buffer_event(event);
            }
        } else if self.capture_outputs {
            self.buffer_event(event);
        }
    }

    fn buffer_event(&mut self, event: ProcessEvent) {
        if self.output_buffer.len() >= OUTPUT_BUFFER_CAP {
            self.output_buffer.pop_front();
        }
        self.output_buffer.push_back(event);
    }

    fn flush_output_buffer(&mut self) {
        let Some(client_id) = self.client_id else {
            return;
        };
        while let Some(event) = self.output_buffer.pop_front() {
            if server::send_event(client_id, self.client_pid, &event).is_err() {
                self.set_client_id(None);
                self.output_buffer.push_front(event);
                break;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    async fn run(
        process_id: ProcessId,
        program: Program,
        input: String,
        files: Arc<client::Files>,
        capture_outputs: bool,
        result_tx: SharedResultTx,
        lease: Option<crate::handle::Lease>,
        arrival: Arrival,
    ) {
        // A process arrives, as a policy sees it, before it waits: every gate
        // below orders by its key.
        let props = arrival.props.clone();
        let keying = match arrival.keys_under {
            Some(domain) => Keying::OnBehalf(domain),
            None => Keying::Asker(crate::policy::share::Asker {
                tenant: crate::policy::share::TenantId(arrival.tenant.clone()),
                session: match &arrival.session {
                    Some(session) => crate::policy::share::SessionId::Named(session.clone()),
                    None => crate::policy::share::SessionId::Process(process_id),
                },
            }),
        };
        crate::policy::report(crate::policy::Event::Arrived(process_id, arrival));
        crate::scheduler::worker::notify_process_arrived(process_id);
        crate::store::waiting::arrived(
            process_id,
            &props,
            match &keying {
                Keying::Asker(asker) => crate::policy::share::ShareAs::Scope(
                    crate::policy::share::ShareScope::Tenant,
                    asker.clone(),
                ),
                Keying::OnBehalf(domain) => crate::policy::share::ShareAs::OnBehalf(*domain),
            },
        );
        // Held ahead of every admission permit: a preempted process coming
        // back must not queue behind permits the held-back processes own.
        if let Some(planner) = crate::planner::planner_of(process_id) {
            planner.admit(process_id).await;
        }
        let prewarm_permit = match PREWARM_ADMISSION.get().flatten() {
            Some(sem) => Some(sem.acquire_owned(process_id).await),
            None => None,
        };
        let mut admission_wait_us = 0u64;
        let mut instantiate_us = 0u64;
        let context_register_us = 0u64;
        let mut wasm_run_us = 0u64;
        let has_handles = lease.is_some();
        let mut store_to_drop = None;
        let result: Result<String, String> = async {
            let instantiate_start = Instant::now();
            let route = (SERVED.lock().unwrap().get(&process_id)).map(|served| {
                output::RouteLog::new(served.route.clone(), served.request_id.clone())
            });
            let output = match route {
                Some(log) => OutputMode::Route(log),
                None if capture_outputs => OutputMode::Stream,
                None => OutputMode::Discard,
            };
            let (mut store, instance) = linker::instantiate(process_id, &program, output)
                .await
                .map_err(|e| e.to_string())?;
            instantiate_us = duration_us(instantiate_start.elapsed());
            store.data_mut().install_prewarm_permit(prewarm_permit);
            store.data_mut().set_keying(keying);
            store.data_mut().set_program(program.hash.to_string());
            store.data_mut().set_props(props);
            store.data_mut().set_files(files);
            if let Some(lease) = lease {
                let mut lease = lease;
                lease.prepare()?;
                lease.claim().await?;
                let (bag, bound) = lease.bind(store.data_mut());
                store.data_mut().set_handles(bag);
                bound.map_err(|e| e.to_string())?;
                crate::handle::enter(process_id).await?;
            }

            let served = SERVED.lock().unwrap().remove(&process_id);
            let wasm_run_start = Instant::now();
            let result = match served {
                Some(served) => call_serve(&mut store, &instance, served).await,
                None => call_run(&mut store, &instance, input).await,
            };
            wasm_run_us = duration_us(wasm_run_start.elapsed());
            admission_wait_us = store.data().admission_wait_us();
            tracing::debug!(
                target: "pie::launch",
                %program, %process_id, instantiate_us, wasm_run_us,
                "guest returned"
            );
            store_to_drop = Some(store);
            result
        }
        .await;
        // However the guest or the pipeline wrapped it, a failure the
        // planner coded leads with its code.
        let result = result.map_err(|text| crate::planner::lead_result(process_id, text));
        record_process_timing(
            admission_wait_us,
            instantiate_us,
            context_register_us,
            wasm_run_us,
        );

        if let Err(ref err) = result {
            tracing::info!("Process {process_id} failed: {err}");
        }
        tracing::debug!(
            pid = %process_id,
            ok = result.is_ok(),
            restart_requested = restart_requested(process_id),
            admission_wait_us,
            instantiate_us,
            wasm_run_us,
            "guest finished"
        );

        let restarted = restart_requested(process_id);
        if !restarted && let Some(tx) = result_tx.lock().unwrap().take() {
            let _ = tx.send(result.clone());
        }

        // For normal requests (no handle settlement, no KV-reclaim restart),
        // queue termination and response delivery before dropping the wasmtime
        // store so teardown (~100 us) stays off the client response path.
        if !has_handles && !restarted {
            send_terminate(process_id, result, true, By::Host);
            if let Some(store) = store_to_drop {
                crate::rt::spawn(async move {
                    drop(store);
                });
            }
        } else {
            drop(store_to_drop);
            send_terminate(process_id, result, true, By::Host);
        }
    }

    fn restart(&mut self) -> bool {
        let seq = crate::planner::planner_of(self.process_id)
            .and_then(|planner| planner.spawn_seq(self.process_id));
        let spawned = spawn_inner(
            self.username.clone(),
            self.program.clone(),
            self.input.clone(),
            self.files.clone(),
            self.client_id,
            self.capture_outputs,
            self.result_tx.clone(),
            seq,
            Some(self.client_pid),
            None,
            self.arrival.clone(),
            self.executors.clone(),
            false,
            None,
        )
        .map(|(id, _)| id);
        match spawned {
            Ok(new_id) => {
                // A watch on its departure follows the new run.
                crate::planner::follow_restart(self.process_id, new_id);
                RESTART_ALIAS
                    .write()
                    .unwrap()
                    .insert(self.client_pid, new_id);
                RESTART_TOTAL.fetch_add(1, Relaxed);
                tracing::info!(
                    old = %self.process_id,
                    new = %new_id,
                    client_pid = %self.client_pid,
                    "process restarted after KV reclaim",
                );
                true
            }
            Err(error) => {
                tracing::error!(pid = %self.process_id, %error, "process restart failed");
                false
            }
        }
    }

    fn terminate(&mut self, result: Result<String, String>, from_run: bool, by: By) {
        // Queued here before a restart handed the client's pid over.
        let current = resolve(self.client_pid);
        if current != self.process_id {
            terminate_by(self.client_pid, result, by);
            return;
        }
        self.handle.abort();

        let restarted = from_run && restart_requested(self.process_id) && self.restart();
        forget_restart_state(self.process_id);

        if !restarted {
            let outcome = match (&result, from_run, by) {
                (Ok(_), true, _) => Outcome::Completed,
                (Err(_), true, _) | (_, false, By::Host) => Outcome::Failed,
                (_, false, By::Client | By::Policy) => Outcome::Cancelled,
            };
            crate::store::waiting::left(self.client_pid);
            crate::policy::report(crate::policy::Event::Exited(self.client_pid, outcome));
            if let Some(tx) = self.result_tx.lock().unwrap().take() {
                let _ = tx.send(result.clone());
            }

            tracing::debug!(
                pid = %self.process_id,
                "delivering {}",
                if result.is_ok() { "return" } else { "error" }
            );
            match result {
                Ok(output) => self.deliver_event(ProcessEvent::Return(output)),
                Err(msg) => self.deliver_event(ProcessEvent::Error(msg)),
            }
        }

        let _ = server::inbox::clear(self.process_id.to_string());
        SERVICES.remove(&self.process_id);
        CLIENT_IDS.write().unwrap().remove(&self.process_id);
        crate::policy::schedule::forget(self.process_id);

        if !restarted {
            RESTART_ALIAS.write().unwrap().remove(&self.client_pid);
        }
        if let Some(planner) = crate::planner::planner_of(self.process_id) {
            planner.unregister(self.process_id);
        }
        // After `unregister`: what its working sets still hold is counted
        // as on its way back until their own holds drop as well.
        drop(self.departure.take());
        crate::planner::release(self.process_id);
        residency::unregister_residency(self.process_id);
        crate::offload::executors::forget(self.process_id);
    }
}

impl ServiceHandler for Process {
    type Message = Message;

    async fn handle(&mut self, msg: Message) {
        match msg {
            Message::AttachClient {
                client_id,
                response,
            } => {
                if self.client_id.is_some() {
                    let _ = response.send(Err(anyhow!("already attached")));
                } else {
                    self.set_client_id(Some(client_id));
                    self.flush_output_buffer();
                    let _ = response.send(Ok(()));
                }
            }

            Message::DetachClient => {
                self.set_client_id(None);
            }

            Message::Terminate {
                result,
                from_run,
                by,
            } => {
                self.terminate(result, from_run, by);
            }

            Message::Stdout { content } => self.deliver_event(ProcessEvent::Stdout(content)),
            Message::Stderr { content } => self.deliver_event(ProcessEvent::Stderr(content)),

            Message::GetOwner { response } => {
                let _ = response.send(Ok(self.owner()));
            }

            Message::GetClientId { response } => {
                let _ = response.send(Ok(self.client_id));
            }

            Message::GetStats { response } => {
                let _ = response.send(Ok(ProcessStats {
                    id: self.process_id.to_string(),
                    owner: self.owner(),
                    program: self.program.to_string(),
                    input: self.input.clone(),
                    elapsed_secs: self.start_time.elapsed().as_secs(),
                }));
            }
        }
    }
}

/// A stand-in registered under a process id, so a test can see what the
/// registry delivers to a process without instantiating a guest.
#[cfg(test)]
pub(crate) mod probe {
    use super::*;

    #[derive(Debug)]
    pub(crate) enum Seen {
        Terminate(Result<String, String>),
        Detach,
        Other,
    }

    struct Probe {
        process_id: ProcessId,
        report: Option<oneshot::Sender<Seen>>,
    }

    impl ServiceHandler for Probe {
        type Message = Message;

        async fn handle(&mut self, msg: Message) {
            let seen = match msg {
                Message::Terminate { result, .. } => {
                    SERVICES.remove(&self.process_id);
                    Seen::Terminate(result)
                }
                Message::DetachClient => Seen::Detach,
                _ => Seen::Other,
            };
            if let Some(report) = self.report.take() {
                let _ = report.send(seen);
            }
        }
    }

    pub(crate) fn spawn(process_id: ProcessId) -> oneshot::Receiver<Seen> {
        let (report, seen) = oneshot::channel();
        SERVICES
            .spawn(process_id, || Probe {
                process_id,
                report: Some(report),
            })
            .expect("a fresh process id");
        seen
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A trap says its cause and the guest's last stderr, its panic message.
    #[test]
    fn a_trap_says_the_guest_panic_message() {
        let tail = output::StderrTail::default();
        let err = output::LogStream::new_stderr(ProcessId::new_v4(), tail.clone(), false);
        err.write_bytes(b"\nthread '<unnamed>' panicked at crates/inferlet/src/eta.rs:164:14:\n");
        err.write_bytes(b"stage seed on a fresh channel: channel is closed\n");
        let trap = anyhow!("wasm trap: wasm `unreachable` instruction executed")
            .context("error while executing at wasm backtrace:\n    0: 0x7d0f - beam_search.wasm!teacher_forced");
        let said = trapped(&trap, tail.said());
        assert!(said.contains("0x7d0f"), "{said}");
        assert!(said.contains("unreachable"), "the cause: {said}");
        assert!(
            said.contains("panicked at crates/inferlet/src/eta.rs:164:14:\nstage seed on a fresh channel: channel is closed"),
            "{said}"
        );
        assert!(!trapped(&trap, None).contains("guest stderr"));
    }

    fn idle(process_id: ProcessId, client_pid: ProcessId, result_tx: SharedResultTx) -> Process {
        Process {
            process_id,
            client_pid,
            username: "test".to_string(),
            program: Program {
                name: "test".to_string(),
                hash: crate::inferlet::program::ProgramHash::of(b"test"),
            },
            input: String::new(),
            files: Arc::default(),
            start_time: Instant::now(),
            handle: crate::rt::spawn(std::future::pending::<()>()),
            client_id: None,
            client_id_atomic: Arc::new(AtomicU64::new(NO_CLIENT_ID)),
            capture_outputs: true,
            output_buffer: VecDeque::new(),
            result_tx,
            arrival: Arrival::default(),
            executors: Vec::new(),
            departure: None,
        }
    }

    #[tokio::test]
    async fn a_terminate_queued_behind_restarts_reaches_the_latest_process() {
        let (client_pid, latest) = (ProcessId::new_v4(), ProcessId::new_v4());
        let seen = probe::spawn(latest);
        RESTART_ALIAS.write().unwrap().insert(client_pid, latest);
        let mut superseded = idle(ProcessId::new_v4(), client_pid, Default::default());

        superseded
            .handle(Message::Terminate {
                result: Err("closed".to_string()),
                from_run: false,
                by: By::Client,
            })
            .await;

        let seen = tokio::time::timeout(Duration::from_secs(5), seen).await;
        RESTART_ALIAS.write().unwrap().remove(&client_pid);
        assert!(matches!(seen, Ok(Ok(probe::Seen::Terminate(Err(_))))));
        assert!(superseded.output_buffer.is_empty());
    }

    #[tokio::test]
    async fn an_owner_terminate_is_not_replaced_by_a_parked_restart() {
        let pid = ProcessId::new_v4();
        let (tx, rx) = oneshot::channel();
        let process = idle(pid, pid, Arc::new(Mutex::new(Some(tx))));
        SERVICES.spawn(pid, || process).unwrap();
        declare_restartable(pid);
        assert!(request_restart(pid));

        terminate(pid, Err("closed".to_string()));

        let result = tokio::time::timeout(Duration::from_secs(5), rx).await;
        assert_eq!(result.unwrap().unwrap(), Err("closed".to_string()));
        assert!(!RESTART_ALIAS.read().unwrap().contains_key(&pid));
    }
}

#[cfg(test)]
mod blocked_tests {
    use super::*;

    /// Every wait on the planner or a store parks its process's lanes once
    /// the planner or the store actually parks it ([`parks_here`]): one case
    /// per wait kind. A wait merely not ready on its first poll, or one that
    /// ends at once (a grant at hand), parks nothing, and a lane request (the
    /// engine answering on its own) never does.
    #[tokio::test(flavor = "current_thread")]
    async fn every_wait_on_the_planner_or_a_store_parks_its_process_once_it_blocks() {
        use crate::scheduler::frame::FramePolicy;
        let kinds = [
            "plan: the planner's grant",
            "plan: resident again",
            "bind: resident again",
            "bind: room for its guest state",
            "bind: a segment for its guest state",
            "bind: the program's fire span",
            "enqueue: the activation rung",
            "bind: its pair's move",
            "seat the lanes",
            "plan: pages another pass computes",
        ];
        let told = |pid: ProcessId| {
            crate::scheduler::worker::OWNERS_BLOCKED
                .lock()
                .unwrap()
                .contains(&pid)
        };
        for stage in kinds {
            assert!(blocks_on_planner(stage), "{stage}");
            // Parked by the planner or the store: told at once, before any
            // clock.
            let pid = ProcessId::new_v4();
            let waiting = tokio::spawn(said(stage, pid, async {
                let _parked = parks_here();
                std::future::pending::<()>().await
            }));
            for _ in 0..4 {
                tokio::task::yield_now().await;
            }
            assert!(told(pid), "{stage}: a parked wait parks its process");
            waiting.abort();
            let _ = waiting.await;
            assert!(
                !PARKED.lock().unwrap().contains_key(&pid),
                "{stage}: unparked as it ends"
            );
            // Pending but parked nowhere (a lock, a microsecond's turn):
            // nothing.
            let brief = ProcessId::new_v4();
            let pending = tokio::spawn(said(stage, brief, std::future::pending::<()>()));
            for _ in 0..4 {
                tokio::task::yield_now().await;
            }
            assert!(!told(brief), "{stage}: not ready at once is no park");
            pending.abort();
            // Its complete frame is waited on by no one.
            assert!(
                FramePolicy::parked_owner_frame_goes_at_once(pid),
                "{stage}: its complete frame waits only on lanes still expected"
            );
            // A wait that ends at once parks nothing.
            let quick = ProcessId::new_v4();
            said(stage, quick, std::future::ready(())).await;
            assert!(!told(quick));
        }
        assert!(parks_here().is_none(), "outside a wait, no park");
        // Evicted while its guest is between waits (in no said() at all):
        // the eviction's suspension parks its lanes, and its complete frame
        // goes at once all the same (the od-2 dump: its bind wait had ended
        // 6 s before its eviction began).
        assert!(
            FramePolicy::parked_owner_frame_goes_at_once_by(ProcessId::new_v4(), true),
            "suspended between waits: its complete frame waits on no boundary"
        );
        for request in [
            "bind",
            "bind: the lane's bind",
            "bind: register the program",
        ] {
            assert!(
                !blocks_on_planner(request),
                "{request} is the engine's lane, no wait on the planner"
            );
        }
    }
}
