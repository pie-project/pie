use std::collections::HashMap;
use std::collections::HashSet;
use std::net::IpAddr;
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use client::{ClientMessage, ServerMessage};
use fabric::gateway::{BlobRef, Priority, Request, Tokens};
use ids::{ReqId, SessionId, TenantId, WorkerId};
use tokio::sync::{mpsc, watch};

use crate::policy::By;
use fabric::control::Outcome;

const DEFAULT_PIPE_CAP: usize = 256;

const DRAIN_POLL: Duration = Duration::from_millis(50);

#[derive(Debug, Clone)]
pub struct Identity {
    pub tenant: TenantId,
    pub user: String,
    pub client_ip: Option<IpAddr>,
    pub request_id: Option<String>,
}

#[derive(Debug, Clone)]
pub struct TurnInput {
    pub message: ClientMessage,
    pub blobs: Vec<BlobRef>,
    pub priority: Priority,
    /// How a launch goes on after output it has sent, if it can: then it
    /// can be moved once running.
    pub resume: Option<Resume>,
    /// Target model filter (`None` matches any healthy decode worker).
    pub want_model: Option<String>,
}

/// Given each `message` a launch emits, in order, tracks enough state to build
/// the input that launches it again going on after them (`None` until it can).
/// A turn that has one moves once it has sent output: launched again elsewhere
/// under the same process, it sends the client only what follows.
///
/// Tracking (`note`) runs outside the gateway's global `turns` mutex and never
/// materializes the resumed launch input; `build` is invoked lazily only if
/// the turn actually migrates to another worker.
#[derive(Clone)]
pub struct Resume {
    note: Arc<dyn Fn(&str) + Send + Sync>,
    build: Arc<dyn Fn() -> Option<String> + Send + Sync>,
}

pub type ResumeFn = dyn Fn(&str) -> Option<String> + Send + Sync;

impl Resume {
    /// Separate lightweight per-frame observer (`note`) and lazy resume-input
    /// builder (`build`, invoked only when migrating a turn).
    pub fn lazy(
        note: impl Fn(&str) + Send + Sync + 'static,
        build: impl Fn() -> Option<String> + Send + Sync + 'static,
    ) -> Self {
        Self {
            note: Arc::new(note),
            build: Arc::new(build),
        }
    }

    /// Convenience adapter for tests/callers with a single callback.
    pub fn from_fn(f: Arc<ResumeFn>) -> Self {
        let last: Arc<Mutex<Option<String>>> = Arc::default();
        let last_note = last.clone();
        Self {
            note: Arc::new(move |value: &str| {
                *last_note.lock().unwrap() = f(value);
            }),
            build: Arc::new(move || last.lock().unwrap().clone()),
        }
    }

    pub fn note(&self, value: &str) {
        (self.note)(value);
    }

    pub fn build(&self) -> Option<String> {
        (self.build)()
    }
}

impl std::fmt::Debug for Resume {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Resume")
    }
}

#[derive(Debug, Clone)]
pub enum SessionError {
    Admission(String),
    NoWorker,
    Draining,
    Launch(String),
    Refused(String),
    /// The worker holding the session's handles is gone, and they with it.
    HandlesLost,
    /// The cluster policy leaves off the worker holding them.
    Excluded(WorkerId),
}

impl std::fmt::Display for SessionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SessionError::Admission(r) => write!(f, "admission rejected: {r}"),
            SessionError::NoWorker => f.write_str("no worker available"),
            SessionError::Draining => f.write_str("gateway draining"),
            SessionError::Launch(r) => write!(f, "launch refused: {r}"),
            SessionError::Refused(r) => write!(f, "refused by the cluster policy: {r}"),
            SessionError::HandlesLost => {
                f.write_str("dead: the worker holding this session's handles is gone")
            }
            SessionError::Excluded(worker) => write!(
                f,
                "the policy excluded worker {}, which holds this launch's session",
                worker.0
            ),
        }
    }
}

impl std::error::Error for SessionError {}

pub struct TokenRx {
    rx: mpsc::Receiver<Tokens>,
    lost: Arc<AtomicBool>,
}

impl TokenRx {
    pub async fn recv(&mut self) -> Option<Tokens> {
        self.rx.recv().await
    }

    /// The turn ended because its worker was lost after it had sent the
    /// client output: what it sent cannot be unsent, so it was not run
    /// again. An ingress that knows the API may continue it
    /// (`ingress::compat`); any other client is told to retry.
    #[must_use]
    pub fn lost(&self) -> bool {
        self.lost.load(Ordering::Acquire)
    }
}

/// What a client hears when the worker running its turn is lost after the
/// turn sent output.
pub const LOST_AFTER_OUTPUT: &str = "the worker running this turn was lost after it sent output; \
                                     what it sent stands, and the turn did not finish: retry it";

#[derive(Debug, Clone)]
pub enum AdmitReject {
    Full(String),
    Refused(String),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DispatchFail {
    /// No worker took it.
    NoWorker,
    /// The policy's row leaves off the worker it is tied to.
    Excluded(WorkerId),
}

/// What the gateway knows of a turn beyond what its client sent, for the
/// cluster policies.
#[derive(Debug, Clone, Copy, Default)]
pub struct Facts {
    /// The client connection it came on.
    pub connection: Option<SessionId>,
    /// The worker that holds its session's handles.
    pub tied: Option<WorkerId>,
}

#[async_trait::async_trait]
pub trait TurnRouter: Send + Sync + 'static {
    async fn admit(&self, req: &Request, facts: Facts) -> Result<(), AdmitReject>;

    async fn dispatch(
        &self,
        req: &Request,
        pinned: Option<WorkerId>,
    ) -> Result<WorkerId, DispatchFail>;

    async fn cancel(&self, worker: WorkerId, req: ReqId);

    async fn end_session(&self, session: SessionId);

    fn connected(&self) -> watch::Receiver<Arc<HashSet<WorkerId>>>;

    /// The workers a launch may run on.
    fn eligible(&self) -> Vec<WorkerId>;

    fn launched(&self, _req: ReqId, _process: &str, _worker: WorkerId) {}

    fn ended(&self, _req: &Request, _outcome: Outcome, _by: By) {}

    /// A running turn moved to `worker`, or (`None`) could not.
    fn moved(&self, _req: &Request, _worker: Option<WorkerId>, _why: &str) {}

    /// The worker started the turn's process.
    fn started(&self, _req: &Request) {}
}

struct TurnState {
    worker: Option<WorkerId>,
    /// Goes to this worker or nowhere: it holds what the turn names.
    pinned: Option<WorkerId>,
    request: Request,
    /// The client has been handed output: a process event (a message, a
    /// return, stdout, stderr, an error) or a file, not just the launch's
    /// answer. From then on the turn is not run again. It is marked as the
    /// output goes to the client's pipe, before the send waits on it, so a
    /// slow reader cannot leave the turn looking unsent.
    emitted: bool,
    sink: mpsc::Sender<Tokens>,
    open: Arc<AtomicBool>,
    outcome: Option<Outcome>,
    /// Run again elsewhere before it sent output: the worker it left, whose
    /// late frames are dropped, and the new launch's answer, which the
    /// client does not see again.
    left: Option<WorkerId>,
    relaunched: bool,
    /// The client has had the launch's answer, naming this process: what a
    /// launch run again elsewhere is called to the client too.
    answered: bool,
    process: Option<String>,
    lost: Arc<AtomicBool>,
    resume: Option<Resume>,
}

struct Inner {
    turns: Mutex<HashMap<ReqId, TurnState>>,
    router: Arc<dyn TurnRouter>,
    next_req: AtomicU64,
    next_session: AtomicU64,
    draining: AtomicBool,
    live: AtomicUsize,
    pipe_cap: usize,
}

/// Readies a turn that has sent no output to be launched again away from
/// `old`, from its own input: `old`'s late frames are kept from the client,
/// and so is the new launch's answer if it had the first one.
fn relaunch(turn: &mut TurnState, old: WorkerId) {
    turn.worker = None;
    turn.left = Some(old);
    turn.relaunched = turn.answered;
}

/// The upload a frame is of: its id, which chunk, and of how many.
fn upload_of(message: &ClientMessage) -> Option<(u32, usize, usize)> {
    match message {
        ClientMessage::AddProgram {
            corr_id,
            chunk_index,
            total_chunks,
            ..
        } => Some((*corr_id, *chunk_index, *total_chunks)),
        _ => None,
    }
}

/// What one worker said to a chunk: its answer, if it had one; or it was
/// lost first.
async fn answer_of(mut rx: mpsc::Receiver<Tokens>) -> Result<Option<(bool, String)>, ()> {
    let mut answer = None;
    while let Some(token) = rx.recv().await {
        match token {
            Tokens::Chunk(ServerMessage::Response { ok, result, .. }) => {
                answer = Some((ok, result));
            }
            Tokens::Chunk(_) => {}
            Tokens::Eos => return Ok(answer),
        }
    }
    answer.map(Some).ok_or(())
}

fn is_launch_answer(turn: &TurnState, message: &ServerMessage) -> bool {
    matches!(
        (&turn.request.message, message),
        (ClientMessage::LaunchProcess { corr_id, .. }, ServerMessage::Response { corr_id: answered, .. })
            if corr_id == answered
    )
}

impl Inner {
    #[allow(
        clippy::too_many_arguments,
        reason = "one turn's whole context, as its session has it"
    )]
    async fn run_turn(
        self: &Arc<Self>,
        session: SessionId,
        tenant: &TenantId,
        user: &str,
        mut input: TurnInput,
        connection: Option<SessionId>,
        pinned: Option<WorkerId>,
        open: &Arc<AtomicBool>,
    ) -> Result<(ReqId, TokenRx, WorkerId), SessionError> {
        if let ClientMessage::LaunchProcess { props, session, .. } = &mut input.message {
            client::props::from_client(props).map_err(SessionError::Launch)?;
            client::props::check_session(session.as_deref()).map_err(SessionError::Launch)?;
        }
        let req_id = ReqId(self.next_req.fetch_add(1, Ordering::Relaxed));
        let request = Request {
            req_id,
            session,
            tenant: tenant.clone(),
            user: user.to_string(),
            priority: input.priority,
            blobs: input.blobs,
            message: input.message,
            cluster_props: Default::default(),
            executors: Vec::new(),
            want_model: input.want_model,
        };

        if let Err(refusal) = self
            .router
            .admit(
                &request,
                Facts {
                    connection,
                    tied: pinned,
                },
            )
            .await
        {
            let r = match refusal {
                AdmitReject::Refused(why) => return Err(SessionError::Refused(why)),
                AdmitReject::Full(why) => why,
            };
            // The client hears each refusal under its own id; the server log
            // hears the first and then every doubling, so a pool that admits
            // nothing for minutes leaves a trace without a line per launch.
            static REFUSED: AtomicU64 = AtomicU64::new(0);
            let refused = REFUSED.fetch_add(1, Ordering::Relaxed) + 1;
            if refused.is_power_of_two() {
                tracing::warn!(
                    tenant = %tenant,
                    refused,
                    "turn refused at admission: {}",
                    r
                );
            }
            return Err(SessionError::Admission(r));
        }

        let (tx, rx) = mpsc::channel(self.pipe_cap);
        let lost = Arc::new(AtomicBool::new(false));
        {
            let mut turns = self.turns.lock().unwrap();
            turns.insert(
                req_id,
                TurnState {
                    worker: None,
                    pinned,
                    request: request.clone(),
                    emitted: false,
                    sink: tx,
                    open: open.clone(),
                    outcome: None,
                    left: None,
                    relaunched: false,
                    answered: false,
                    process: None,
                    lost: lost.clone(),
                    resume: input.resume,
                },
            );
        }

        // On a task of its own so a caller dropped mid-dispatch still learns
        // where the turn landed, and `dispatch` can cancel it there.
        let inner = self.clone();
        let open = open.clone();
        match tokio::spawn(async move { inner.dispatch(req_id, &request, &open).await }).await {
            Ok(Ok(worker)) => Ok((req_id, TokenRx { rx, lost }, worker)),
            // Busy or draining is not gone: the handles are still there.
            _ if pinned
                .is_some_and(|worker| !self.router.connected().borrow().contains(&worker)) =>
            {
                Err(SessionError::HandlesLost)
            }
            Ok(Err(DispatchFail::Excluded(worker))) => Err(SessionError::Excluded(worker)),
            _ => Err(SessionError::NoWorker),
        }
    }

    /// A frame about a program (a chunk of its upload, or whether it is
    /// installed), to every worker of `to`: a program is launched on
    /// whichever worker a launch is placed on, so it is there when each of
    /// them has it. The client is answered once, when each worker still
    /// there has: one lost meanwhile is left out, one that refuses an upload
    /// fails it, by name, and one without the program answers for all. `to`
    /// is left with the workers that took the frame.
    #[allow(
        clippy::too_many_arguments,
        reason = "one turn's whole context, as its session has it"
    )]
    async fn everywhere(
        self: &Arc<Self>,
        session: SessionId,
        tenant: &TenantId,
        user: &str,
        input: TurnInput,
        corr_id: u32,
        to: Arc<Mutex<Vec<WorkerId>>>,
        open: &Arc<AtomicBool>,
    ) -> Result<(Vec<ReqId>, TokenRx), SessionError> {
        let workers = to.lock().unwrap().clone();
        let mut sent = Vec::new();
        for &worker in &workers {
            let req_id = ReqId(self.next_req.fetch_add(1, Ordering::Relaxed));
            let request = Request {
                req_id,
                session,
                tenant: tenant.clone(),
                user: user.to_string(),
                priority: input.priority,
                blobs: input.blobs.clone(),
                message: input.message.clone(),
                cluster_props: Default::default(),
                executors: Vec::new(),
                want_model: input.want_model.clone(),
            };
            let (tx, rx) = mpsc::channel(self.pipe_cap);
            self.turns.lock().unwrap().insert(
                req_id,
                TurnState {
                    worker: None,
                    pinned: Some(worker),
                    request: request.clone(),
                    emitted: false,
                    sink: tx,
                    open: open.clone(),
                    outcome: None,
                    left: None,
                    relaunched: false,
                    answered: false,
                    process: None,
                    lost: Arc::default(),
                    resume: None,
                },
            );
            let inner = self.clone();
            let open = open.clone();
            let dispatch =
                tokio::spawn(async move { inner.dispatch(req_id, &request, &open).await });
            sent.push((worker, req_id, rx, dispatch));
        }
        // Each worker has this chunk before the next is sent. One that does
        // not take it (gone, or draining) is out.
        let mut taken = Vec::new();
        for (worker, req_id, rx, dispatch) in sent {
            match dispatch.await {
                Ok(Ok(_)) => taken.push((worker, req_id, rx)),
                _ => to.lock().unwrap().retain(|w| *w != worker),
            }
        }
        if taken.is_empty() {
            return Err(SessionError::NoWorker);
        }
        let reqs = taken.iter().map(|(_, req_id, _)| *req_id).collect();
        let (tx, rx) = mpsc::channel(self.pipe_cap);
        let several = workers.len() > 1;
        let upload = upload_of(&input.message).is_some();
        tokio::spawn(async move {
            let mut accepted = None;
            let mut refused = None;
            let mut kept = false;
            for (worker, _, rx) in taken {
                match answer_of(rx).await {
                    Ok(Some((false, why))) if refused.is_none() => {
                        refused = Some(if several && upload {
                            format!("worker {} refused the program: {why}", worker.0)
                        } else {
                            why
                        });
                    }
                    // One worker without it: not installed.
                    Ok(Some((true, result))) if upload || result != "true" => {
                        accepted = Some(result);
                    }
                    Ok(Some((true, result))) => accepted = accepted.or(Some(result)),
                    Ok(_) => kept = true,
                    Err(()) => to.lock().unwrap().retain(|w| *w != worker),
                }
            }
            let answer = match (refused, accepted) {
                (Some(why), _) => Some((false, why)),
                (None, accepted) => accepted.map(|result| (true, result)),
            };
            let answered = answer.is_some();
            if let Some((ok, result)) = answer {
                let _ = tx
                    .send(Tokens::Chunk(ServerMessage::Response {
                        corr_id,
                        ok,
                        result,
                    }))
                    .await;
            }
            if answered || kept {
                let _ = tx.send(Tokens::Eos).await;
            }
        });
        Ok((
            reqs,
            TokenRx {
                rx,
                lost: Arc::default(),
            },
        ))
    }

    /// Dispatches a turn and binds it to the worker that took it. A turn
    /// aborted meanwhile, or whose receiver is gone, is cancelled there, and
    /// its session ended there too once closed, since the dispatch reopened it.
    async fn dispatch(
        &self,
        req_id: ReqId,
        request: &Request,
        open: &AtomicBool,
    ) -> Result<WorkerId, DispatchFail> {
        let pinned = self
            .turns
            .lock()
            .unwrap()
            .get(&req_id)
            .and_then(|turn| turn.pinned);
        let worker = match self.router.dispatch(request, pinned).await {
            Ok(worker) => worker,
            Err(why) => {
                self.end(req_id, Outcome::Failed, By::Host);
                return Err(why);
            }
        };
        let bound = {
            let mut turns = self.turns.lock().unwrap();
            match turns.get_mut(&req_id) {
                Some(turn) if !turn.sink.is_closed() => {
                    turn.worker = Some(worker);
                    true
                }
                Some(_) => {
                    let turn = turns.remove(&req_id).expect("just found");
                    self.router
                        .ended(&turn.request, Outcome::Cancelled, By::Client);
                    false
                }
                None => false,
            }
        };
        if !bound {
            self.router.cancel(worker, req_id).await;
            if !open.load(Ordering::Acquire) {
                self.router.end_session(request.session).await;
            }
        }
        Ok(worker)
    }

    /// Ends an active turn initiated by client abort/drop. Returns `Some(worker)`
    /// only when the turn had NOT already reported its terminal host outcome
    /// (`return`/`error`), so completed non-stream turns do not trigger a
    /// spurious `router.cancel` RPC storm when `SessionHandle` drops before `Eos`.
    fn abort_turn(&self, req_id: ReqId) -> Option<WorkerId> {
        let turn = self.turns.lock().unwrap().remove(&req_id)?;
        let already_ended = turn.outcome.is_some();
        let (outcome, by) = turn
            .outcome
            .map_or((Outcome::Cancelled, By::Client), |said| (said, By::Host));
        self.router.ended(&turn.request, outcome, by);
        if already_ended { None } else { turn.worker }
    }

    /// A stream that already said how it ends is believed: a client that leaves
    /// with its answer cancelled nothing.
    fn end(&self, req_id: ReqId, outcome: Outcome, by: By) -> Option<WorkerId> {
        let turn = self.turns.lock().unwrap().remove(&req_id)?;
        let (outcome, by) = turn.outcome.map_or((outcome, by), |said| (said, By::Host));
        self.router.ended(&turn.request, outcome, by);
        turn.worker
    }
}

#[derive(Clone)]
pub struct Sessions {
    inner: Arc<Inner>,
}

impl Sessions {
    pub fn new(router: Arc<dyn TurnRouter>) -> Self {
        Self::with_pipe_cap(router, DEFAULT_PIPE_CAP)
    }

    pub fn with_pipe_cap(router: Arc<dyn TurnRouter>, pipe_cap: usize) -> Self {
        let inner = Arc::new(Inner {
            turns: Mutex::new(HashMap::new()),
            router,
            next_req: AtomicU64::new(0),
            next_session: AtomicU64::new(0),
            draining: AtomicBool::new(false),
            live: AtomicUsize::new(0),
            pipe_cap,
        });
        spawn_drop_watcher(inner.clone());
        Self { inner }
    }

    /// A session of one request. [`Self::connect`] is a connection's.
    pub async fn create(
        &self,
        ident: Identity,
        first: TurnInput,
    ) -> Result<(SessionHandle, TokenRx), SessionError> {
        self.open(ident, first, false).await
    }

    /// A client connection's session: its turns are known as one client's.
    pub async fn connect(
        &self,
        ident: Identity,
        first: TurnInput,
    ) -> Result<(SessionHandle, TokenRx), SessionError> {
        self.open(ident, first, true).await
    }

    async fn open(
        &self,
        ident: Identity,
        first: TurnInput,
        connection: bool,
    ) -> Result<(SessionHandle, TokenRx), SessionError> {
        if self.inner.draining.load(Ordering::Acquire) {
            return Err(SessionError::Draining);
        }
        let session = SessionId(self.inner.next_session.fetch_add(1, Ordering::Relaxed));
        self.inner.live.fetch_add(1, Ordering::Relaxed);
        // Made before the first turn so a create dropped mid-dispatch still
        // releases its count and ends the session.
        let handle = SessionHandle {
            inner: self.inner.clone(),
            session,
            tenant: ident.tenant,
            user: ident.user,
            connection: connection.then_some(session),
            current: Mutex::new(Vec::new()),
            open: Arc::new(AtomicBool::new(true)),
            holds_handles: Mutex::new(None),
            uploads: Mutex::default(),
        };
        match handle.turn(first).await {
            Ok(rx) => Ok((handle, rx)),
            Err(e) => {
                // Nothing reached a worker, so there is no session to end.
                handle.open.store(false, Ordering::Release);
                Err(e)
            }
        }
    }

    pub async fn feed(&self, req_id: ReqId, chunk: Tokens) -> fabric::gateway::Control {
        self.feed_from(req_id, chunk, None).await
    }

    /// A batch of chunks from worker `from`, stopping at the first `Abort`.
    pub async fn feed_batch_from(
        &self,
        req_id: ReqId,
        chunks: Vec<Tokens>,
        from: Option<WorkerId>,
    ) -> fabric::gateway::Control {
        use fabric::gateway::Control;
        for chunk in chunks {
            if matches!(self.feed_from(req_id, chunk, from).await, Control::Abort) {
                return Control::Abort;
            }
        }
        Control::Continue
    }

    /// A chunk from worker `from`: one from a worker the turn has left is
    /// dropped.
    pub async fn feed_from(
        &self,
        req_id: ReqId,
        mut chunk: Tokens,
        from: Option<WorkerId>,
    ) -> fabric::gateway::Control {
        use fabric::gateway::Control;

        let (sink, resume_hook) = {
            let mut turns = self.inner.turns.lock().unwrap();
            let Some(turn) = turns.get_mut(&req_id) else {
                return Control::Abort;
            };
            if from.is_some() && turn.left.is_some() && from == turn.left {
                return Control::Abort;
            }
            let mut resume_hook = None;
            if let Tokens::Chunk(message) = &mut chunk {
                // A launch run again is another process to the worker, and
                // the one the client knows to the client.
                if let Some(known) = &turn.process
                    && let ServerMessage::ProcessEvent { process_id, .. }
                    | ServerMessage::File { process_id, .. } = message
                {
                    process_id.clone_from(known);
                }
                // The client knows this process: a launch run again answers
                // it again, which it hears only if the launch failed.
                let relaunch = turn.relaunched && is_launch_answer(turn, message);
                if relaunch {
                    turn.relaunched = false;
                }
                self.note(turn, req_id, message);
                if relaunch && matches!(message, ServerMessage::Response { ok: true, .. }) {
                    return Control::Continue;
                }
                if let ServerMessage::ProcessEvent { event, .. } = message
                    && event == "message"
                    && let Some(resume) = &turn.resume
                {
                    resume_hook = Some(resume.clone());
                }
                if let ServerMessage::ProcessEvent { process_id, .. }
                | ServerMessage::File { process_id, .. } = message
                {
                    turn.emitted = true;
                    // What the client calls it, if it never had the answer.
                    if turn.process.is_none() {
                        turn.process = Some(process_id.clone());
                    }
                }
            }
            (turn.sink.clone(), resume_hook)
        };

        // Run continuation bookkeeping outside the global `turns` mutex so
        // per-token streaming never serializes across unrelated requests.
        if let Some(resume) = resume_hook
            && let Tokens::Chunk(ServerMessage::ProcessEvent { value, .. }) = &chunk
        {
            resume.note(value);
        }

        let is_eos = matches!(chunk, Tokens::Eos);
        match sink.send(chunk).await {
            Ok(()) => {
                if is_eos {
                    self.inner.end(req_id, Outcome::Completed, By::Host);
                }
                Control::Continue
            }
            Err(_) => {
                self.inner.end(req_id, Outcome::Cancelled, By::Client);
                Control::Abort
            }
        }
    }

    fn note(&self, turn: &mut TurnState, req_id: ReqId, message: &ServerMessage) {
        let ClientMessage::LaunchProcess { corr_id, .. } = &turn.request.message else {
            return;
        };
        match message {
            ServerMessage::Response {
                corr_id: answered,
                ok,
                result,
            } if answered == corr_id => {
                if !turn.answered && *ok {
                    turn.process = Some(result.clone());
                }
                turn.answered = true;
                if !ok {
                    turn.outcome = Some(Outcome::Failed);
                } else if let Some(worker) = turn.worker
                    && !result.is_empty()
                {
                    self.inner.router.launched(req_id, result, worker);
                }
            }
            ServerMessage::ProcessEvent { event, .. } if event == "return" => {
                turn.outcome = Some(Outcome::Completed);
            }
            ServerMessage::ProcessEvent { event, .. } if event == "error" => {
                turn.outcome = Some(Outcome::Failed);
            }
            _ => {}
        }
    }

    /// Moves a running turn to `target` while it has sent no output: ends it
    /// where it runs and launches it again from its own input. One that has
    /// sent output stays where it is. The placement table already names
    /// `target`, so the dispatch goes there.
    pub async fn migrate(&self, req_id: ReqId, target: WorkerId) -> bool {
        let entry = {
            let mut turns = self.inner.turns.lock().unwrap();
            let Some(turn) = turns.get_mut(&req_id) else {
                return false;
            };
            let Some(old) = turn.worker else {
                return false;
            };
            if old == target || turn.outcome.is_some() {
                return false;
            }
            // Run again from its input, it would send what the client
            // already has, or find the handles it names left behind: it
            // moves after output only going on from it.
            if turn.request.message.uses_handles() {
                Err(turn.request.clone())
            } else if !turn.emitted {
                relaunch(turn, old);
                Ok((old, turn.request.clone(), turn.open.clone()))
            } else if let Some(resumed) = turn.resume.as_ref().and_then(Resume::build)
                && let ClientMessage::LaunchProcess { input, .. } = &mut turn.request.message
            {
                *input = resumed;
                relaunch(turn, old);
                Ok((old, turn.request.clone(), turn.open.clone()))
            } else {
                Err(turn.request.clone())
            }
        };
        let entry = match entry {
            Ok(entry) => entry,
            Err(request) => {
                tracing::debug!(req = %req_id, "a turn that sent output is not moved");
                self.inner.router.moved(
                    &request,
                    None,
                    "it has sent output it cannot go on from, or names handles, so it finishes where it runs",
                );
                return false;
            }
        };
        let (old, request, open) = entry;
        tracing::info!(req = %req_id, from = %old, to = %target, "moving a turn");
        self.inner.router.cancel(old, req_id).await;
        match self.inner.dispatch(req_id, &request, &open).await {
            Ok(worker) => {
                self.inner.router.moved(&request, Some(worker), "");
                true
            }
            Err(_) => {
                self.inner
                    .router
                    .moved(&request, None, "no worker took the moved turn");
                false
            }
        }
    }

    pub async fn terminate(&self, req_id: ReqId) {
        if let Some(worker) = self.inner.end(req_id, Outcome::Cancelled, By::Policy) {
            self.inner.router.cancel(worker, req_id).await;
        }
    }

    /// The worker says the turn's process started.
    pub fn started(&self, req_id: ReqId) {
        let request = self
            .inner
            .turns
            .lock()
            .unwrap()
            .get(&req_id)
            .map(|turn| turn.request.clone());
        if let Some(request) = request {
            self.inner.router.started(&request);
        }
    }

    pub fn redirect(&self, req_id: ReqId) {
        let inner = self.inner.clone();
        let entry = {
            let mut turns = inner.turns.lock().unwrap();
            match turns.get_mut(&req_id) {
                Some(turn) => {
                    turn.worker = None;
                    Some((turn.request.clone(), turn.open.clone()))
                }
                None => None,
            }
        };
        let Some((request, open)) = entry else {
            return;
        };
        tokio::spawn(async move {
            let _ = inner.dispatch(req_id, &request, &open).await;
        });
    }

    /// Marks the gateway as draining so no new turns (or worker-loss
    /// continuations) are admitted while in-flight streams flush their errors.
    pub fn begin_drain(&self) {
        self.inner.draining.store(true, Ordering::Release);
    }

    pub async fn drain(&self, max: Duration) {
        self.begin_drain();
        let deadline = Instant::now() + max;
        while self.inner.live.load(Ordering::Acquire) > 0 {
            if Instant::now() >= deadline {
                break;
            }
            tokio::time::sleep(DRAIN_POLL).await;
        }
        self.inner.turns.lock().unwrap().clear();
    }

    pub fn live(&self) -> usize {
        self.inner.live.load(Ordering::Acquire)
    }
}

pub struct SessionHandle {
    inner: Arc<Inner>,
    session: SessionId,
    tenant: TenantId,
    user: String,
    connection: Option<SessionId>,
    current: Mutex<Vec<ReqId>>,
    open: Arc<AtomicBool>,
    /// Where this session's handles are, from its first frame that names one.
    holds_handles: Mutex<Option<WorkerId>>,
    /// Its uploads under way, by id, and the workers that have each whole
    /// so far.
    uploads: Mutex<HashMap<u32, Arc<Mutex<Vec<WorkerId>>>>>,
}

impl SessionHandle {
    pub async fn turn(&self, next: TurnInput) -> Result<TokenRx, SessionError> {
        if let Some((corr_id, chunk, chunks)) = upload_of(&next.message) {
            // The workers an upload goes to are those at its first chunk:
            // one that joins later has not the chunks before.
            let to = {
                let mut uploads = self.uploads.lock().unwrap();
                if chunk == 0 {
                    let to = Arc::new(Mutex::new(self.inner.router.eligible()));
                    uploads.insert(corr_id, to);
                }
                let to = uploads.get(&corr_id).cloned();
                if chunk + 1 >= chunks {
                    uploads.remove(&corr_id);
                }
                to
            }
            .unwrap_or_else(|| Arc::new(Mutex::new(self.inner.router.eligible())));
            return self.everywhere(next, corr_id, to).await;
        }
        if let ClientMessage::CheckProgram { corr_id, .. } = next.message {
            let to = Arc::new(Mutex::new(self.inner.router.eligible()));
            return self.everywhere(next, corr_id, to).await;
        }
        let handles = next.message.uses_handles();
        let pinned = if handles {
            *self.holds_handles.lock().unwrap()
        } else {
            None
        };
        let (req_id, rx, worker) = self
            .inner
            .run_turn(
                self.session,
                &self.tenant,
                &self.user,
                next,
                self.connection,
                pinned,
                &self.open,
            )
            .await?;
        if handles && pinned.is_none() {
            *self.holds_handles.lock().unwrap() = Some(worker);
        }
        self.current.lock().unwrap().push(req_id);
        Ok(rx)
    }

    async fn everywhere(
        &self,
        input: TurnInput,
        corr_id: u32,
        to: Arc<Mutex<Vec<WorkerId>>>,
    ) -> Result<TokenRx, SessionError> {
        let (reqs, rx) = self
            .inner
            .everywhere(
                self.session,
                &self.tenant,
                &self.user,
                input,
                corr_id,
                to,
                &self.open,
            )
            .await?;
        self.current.lock().unwrap().extend(reqs);
        Ok(rx)
    }

    pub async fn cancel(&self) {
        let req_ids = std::mem::take(&mut *self.current.lock().unwrap());
        for req_id in req_ids {
            if let Some(worker) = self.inner.abort_turn(req_id) {
                self.inner.router.cancel(worker, req_id).await;
            }
        }
    }

    pub async fn close(&self) {
        self.cancel().await;
        if self.open.swap(false, Ordering::AcqRel) {
            self.inner.router.end_session(self.session).await;
        }
    }

    pub fn id(&self) -> SessionId {
        self.session
    }
}

impl Drop for SessionHandle {
    fn drop(&mut self) {
        self.inner.live.fetch_sub(1, Ordering::Relaxed);
        let req_ids = std::mem::take(&mut *self.current.lock().unwrap());
        for req_id in req_ids {
            if let Some(worker) = self.inner.abort_turn(req_id) {
                let router = self.inner.router.clone();
                tokio::spawn(async move { router.cancel(worker, req_id).await });
            }
        }
        if self.open.swap(false, Ordering::AcqRel) {
            let router = self.inner.router.clone();
            let session = self.session;
            tokio::spawn(async move { router.end_session(session).await });
        }
    }
}

fn spawn_drop_watcher(inner: Arc<Inner>) {
    let mut connected = inner.router.connected();
    tokio::spawn(async move {
        loop {
            if connected.changed().await.is_err() {
                break;
            }
            let live: Arc<HashSet<WorkerId>> = connected.borrow_and_update().clone();

            let affected: Vec<_> = {
                let turns = inner.turns.lock().unwrap();
                turns
                    .iter()
                    .filter(|(_, t)| t.worker.is_some_and(|w| !live.contains(&w)))
                    .map(|(id, t)| (*id, t.open.clone()))
                    .collect()
            };

            // A turn that has sent no output is launched again from its own
            // input; one that has is told why it ends, and ends: what it sent
            // cannot be unsent.
            for (req_id, open) in affected {
                enum Next {
                    Again(Box<Request>),
                    Lost(mpsc::Sender<Tokens>, Option<String>),
                    End,
                }
                let next = {
                    let mut turns = inner.turns.lock().unwrap();
                    let Some(turn) = turns.get_mut(&req_id) else {
                        continue;
                    };
                    let Some(old) = turn.worker else {
                        continue;
                    };
                    if turn.outcome.is_some() || upload_of(&turn.request.message).is_some() {
                        // An upload goes on with the workers that still
                        // have it whole.
                        Next::End
                    } else if turn.emitted
                        || turn.request.message.uses_handles()
                        || inner.draining.load(Ordering::Acquire)
                    {
                        // Its handles went with the worker, output was already
                        // sent, or the gateway is draining on a fatal fault:
                        // fail the turn immediately so clients receive a
                        // structured error instead of hanging on a relaunch.
                        turn.lost.store(true, Ordering::Release);
                        tracing::info!(req = %req_id, from = %old, "a turn that sent output lost its worker");
                        Next::Lost(turn.sink.clone(), turn.process.clone())
                    } else {
                        relaunch(turn, old);
                        tracing::info!(req = %req_id, from = %old, "running a turn again: its worker dropped it before it sent output");
                        Next::Again(Box::new(turn.request.clone()))
                    }
                };
                match next {
                    Next::Again(request) => {
                        let _ = inner.dispatch(req_id, &request, &open).await;
                    }
                    Next::Lost(sink, process_id) => {
                        // Ended first, so nothing the lost worker still sends
                        // reaches the client after the error; told on its
                        // own, so a client that does not read holds no other
                        // turn's recovery.
                        inner.end(req_id, Outcome::Failed, By::Host);
                        if let Some(process_id) = process_id {
                            tokio::spawn(async move {
                                let _ = sink
                                    .send(Tokens::Chunk(ServerMessage::ProcessEvent {
                                        process_id,
                                        event: "error".to_string(),
                                        value: LOST_AFTER_OUTPUT.to_string(),
                                    }))
                                    .await;
                            });
                        }
                    }
                    Next::End => {
                        inner.end(req_id, Outcome::Failed, By::Host);
                    }
                }
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use client::ServerMessage;
    use fabric::gateway::Control;

    struct MockRouter {
        admit_ok: AtomicBool,
        dispatch_worker: Mutex<Option<WorkerId>>,
        dispatched: Mutex<Vec<ReqId>>,
        /// Where uploads go; with any, a pinned turn goes to its worker.
        eligible: Mutex<Vec<WorkerId>>,
        pins: Mutex<Vec<Option<WorkerId>>>,
        cancels: Mutex<Vec<(WorkerId, ReqId)>>,
        ended: Mutex<Vec<SessionId>>,
        held: AtomicBool,
        launches: Mutex<Vec<(ReqId, String, WorkerId)>>,
        endings: Mutex<Vec<(ReqId, Outcome, By)>>,
        entered: tokio::sync::Notify,
        release: tokio::sync::Notify,
        messages: Mutex<Vec<ClientMessage>>,
        moves: Mutex<Vec<(ReqId, Option<WorkerId>)>>,
        _connected_tx: watch::Sender<Arc<HashSet<WorkerId>>>,
        connected_rx: watch::Receiver<Arc<HashSet<WorkerId>>>,
    }

    impl MockRouter {
        fn new(worker: Option<WorkerId>) -> Arc<Self> {
            let init: Arc<HashSet<WorkerId>> = Arc::new(worker.into_iter().collect::<HashSet<_>>());
            let (tx, rx) = watch::channel(init);
            Arc::new(Self {
                admit_ok: AtomicBool::new(true),
                dispatch_worker: Mutex::new(worker),
                dispatched: Mutex::new(Vec::new()),
                eligible: Mutex::default(),
                pins: Mutex::new(Vec::new()),
                cancels: Mutex::new(Vec::new()),
                ended: Mutex::new(Vec::new()),
                held: AtomicBool::new(false),
                launches: Mutex::new(Vec::new()),
                endings: Mutex::new(Vec::new()),
                entered: tokio::sync::Notify::new(),
                release: tokio::sync::Notify::new(),
                messages: Mutex::new(Vec::new()),
                moves: Mutex::new(Vec::new()),
                _connected_tx: tx,
                connected_rx: rx,
            })
        }
    }

    #[async_trait::async_trait]
    impl TurnRouter for MockRouter {
        async fn admit(&self, _req: &Request, _facts: Facts) -> Result<(), AdmitReject> {
            if self.admit_ok.load(Ordering::Acquire) {
                Ok(())
            } else {
                Err(AdmitReject::Full("full".into()))
            }
        }
        async fn dispatch(
            &self,
            req: &Request,
            pinned: Option<WorkerId>,
        ) -> Result<WorkerId, DispatchFail> {
            self.pins.lock().unwrap().push(pinned);
            self.dispatched.lock().unwrap().push(req.req_id);
            self.messages.lock().unwrap().push(req.message.clone());
            if self.held.load(Ordering::Acquire) {
                self.entered.notify_one();
                self.release.notified().await;
            }
            match *self.dispatch_worker.lock().unwrap() {
                Some(_) if !self.eligible.lock().unwrap().is_empty() => {
                    pinned.ok_or(DispatchFail::NoWorker)
                }
                Some(w) => Ok(w),
                None => Err(DispatchFail::NoWorker),
            }
        }
        async fn cancel(&self, worker: WorkerId, req: ReqId) {
            self.cancels.lock().unwrap().push((worker, req));
        }
        async fn end_session(&self, session: SessionId) {
            self.ended.lock().unwrap().push(session);
        }
        fn connected(&self) -> watch::Receiver<Arc<HashSet<WorkerId>>> {
            self.connected_rx.clone()
        }
        fn eligible(&self) -> Vec<WorkerId> {
            self.eligible.lock().unwrap().clone()
        }
        fn launched(&self, req: ReqId, process: &str, worker: WorkerId) {
            self.launches
                .lock()
                .unwrap()
                .push((req, process.to_string(), worker));
        }
        fn ended(&self, req: &Request, outcome: Outcome, by: By) {
            self.endings.lock().unwrap().push((req.req_id, outcome, by));
        }
        fn moved(&self, req: &Request, worker: Option<WorkerId>, _why: &str) {
            self.moves.lock().unwrap().push((req.req_id, worker));
        }
    }

    fn launch() -> TurnInput {
        TurnInput {
            message: ClientMessage::LaunchProcess {
                corr_id: 4,
                inferlet: "chat".into(),
                input: String::new(),
                capture_outputs: true,
                props: Default::default(),
                session: None,
                files: Default::default(),
                handles: Default::default(),
                returns: Default::default(),
                cluster_props: Default::default(),
                executors: Vec::new(),
            },
            blobs: Vec::new(),
            priority: Priority::Normal,
            resume: None,
            want_model: None,
        }
    }

    fn handles() -> TurnInput {
        TurnInput {
            message: ClientMessage::Handles {
                corr_id: 5,
                ops: Vec::new(),
            },
            blobs: Vec::new(),
            priority: Priority::Normal,
            resume: None,
            want_model: None,
        }
    }

    #[tokio::test]
    async fn a_session_with_handles_goes_nowhere_but_where_they_are() {
        let router = MockRouter::new(Some(WorkerId(7)));
        let sessions = Sessions::new(router.clone());
        let (handle, _rx) = sessions.create(ident(), handles()).await.unwrap();
        let _ = handle.turn(handles()).await.unwrap();
        let _ = handle.turn(launch()).await.unwrap();
        assert_eq!(
            *router.pins.lock().unwrap(),
            [None, Some(WorkerId(7)), None],
            "the first frame pins; a turn naming no handle stays free"
        );

        *router.dispatch_worker.lock().unwrap() = None;
        let busy = handle.turn(handles()).await.err().unwrap();
        assert!(
            matches!(busy, SessionError::NoWorker),
            "still connected, it only said no"
        );

        router._connected_tx.send(Arc::new(HashSet::new())).unwrap();
        let lost = handle.turn(handles()).await.err().unwrap();
        assert!(matches!(lost, SessionError::HandlesLost));
        assert!(lost.to_string().starts_with("dead"), "{lost}");
    }

    #[tokio::test]
    async fn a_turn_naming_handles_is_never_run_again() {
        let router = MockRouter::new(Some(WorkerId(7)));
        let sessions = Sessions::new(router.clone());
        let (handle, _rx) = sessions.create(ident(), handles()).await.unwrap();
        let req = router.dispatched.lock().unwrap()[0];
        assert!(!sessions.migrate(req, WorkerId(8)).await);
        assert_eq!(router.dispatched.lock().unwrap().len(), 1);
        drop(handle);
    }

    fn event(event: &str) -> Tokens {
        Tokens::Chunk(ServerMessage::ProcessEvent {
            process_id: "p".into(),
            event: event.into(),
            value: String::new(),
        })
    }

    #[tokio::test]
    async fn the_router_hears_where_a_launch_started_and_how_each_turn_ended() {
        let router = MockRouter::new(Some(WorkerId(7)));
        let sessions = Sessions::new(router.clone());
        let (handle, mut rx) = sessions.create(ident(), launch()).await.unwrap();
        let req = router.dispatched.lock().unwrap()[0];
        let started = Tokens::Chunk(ServerMessage::Response {
            corr_id: 4,
            ok: true,
            result: "p".into(),
        });
        for chunk in [started, event("return"), Tokens::Eos] {
            sessions.feed(req, chunk).await;
            rx.recv().await;
        }
        assert_eq!(
            *router.launches.lock().unwrap(),
            [(req, "p".to_string(), WorkerId(7))]
        );

        let failing = handle.turn(launch()).await.unwrap();
        let failed = router.dispatched.lock().unwrap()[1];
        sessions.feed(failed, event("error")).await;
        sessions.feed(failed, Tokens::Eos).await;
        let answered = handle.turn(launch()).await.unwrap();
        let answered_req = router.dispatched.lock().unwrap()[2];
        sessions.feed(answered_req, event("return")).await;
        let _cancelled = handle.turn(input()).await.unwrap();
        let cancelled = router.dispatched.lock().unwrap()[3];
        handle.cancel().await;
        drop((failing, answered));
        assert_eq!(
            *router.endings.lock().unwrap(),
            [
                (req, Outcome::Completed, By::Host),
                (failed, Outcome::Failed, By::Host),
                (answered_req, Outcome::Completed, By::Host),
                (cancelled, Outcome::Cancelled, By::Client),
            ]
        );
    }

    fn ident() -> Identity {
        Identity {
            tenant: TenantId("t".into()),
            user: "u".into(),
            client_ip: None,
            request_id: None,
        }
    }

    fn input() -> TurnInput {
        TurnInput {
            message: ClientMessage::Ping { corr_id: 1 },
            blobs: Vec::new(),
            priority: Priority::Normal,
            resume: None,
            want_model: None,
        }
    }

    fn chunk() -> Tokens {
        Tokens::Chunk(ServerMessage::Response {
            corr_id: 1,
            ok: true,
            result: String::new(),
        })
    }

    #[tokio::test]
    async fn create_then_stream_chunk_and_eos() {
        let router = MockRouter::new(Some(WorkerId(7)));
        let sessions = Sessions::new(router.clone());
        let (_h, mut rx) = sessions.create(ident(), input()).await.unwrap();

        let req_id = router.dispatched.lock().unwrap()[0];
        assert_eq!(sessions.feed(req_id, chunk()).await, Control::Continue);
        assert!(matches!(rx.recv().await, Some(Tokens::Chunk(_))));

        assert_eq!(sessions.feed(req_id, Tokens::Eos).await, Control::Continue);
        assert!(matches!(rx.recv().await, Some(Tokens::Eos)));
        assert!(rx.recv().await.is_none());
    }

    #[tokio::test]
    async fn feed_unknown_req_aborts() {
        let router = MockRouter::new(Some(WorkerId(1)));
        let sessions = Sessions::new(router);
        assert_eq!(sessions.feed(ReqId(999), chunk()).await, Control::Abort);
    }

    #[tokio::test]
    async fn dropped_consumer_aborts_feed() {
        let router = MockRouter::new(Some(WorkerId(1)));
        let sessions = Sessions::new(router.clone());
        let (_h, rx) = sessions.create(ident(), input()).await.unwrap();
        let req_id = router.dispatched.lock().unwrap()[0];
        drop(rx);
        assert_eq!(sessions.feed(req_id, chunk()).await, Control::Abort);
    }

    #[tokio::test]
    async fn closing_a_session_ends_it_on_the_worker() {
        let router = MockRouter::new(Some(WorkerId(3)));
        let sessions = Sessions::new(router.clone());
        let (handle, _rx) = sessions.create(ident(), input()).await.unwrap();
        let session = handle.id();
        handle.close().await;
        assert!(router.ended.lock().unwrap().contains(&session));
    }

    #[tokio::test]
    async fn no_worker_surfaces() {
        let router = MockRouter::new(None);
        let sessions = Sessions::new(router);
        let res = sessions.create(ident(), input()).await;
        assert!(matches!(res, Err(SessionError::NoWorker)));
    }

    async fn settle() {
        for _ in 0..16 {
            tokio::task::yield_now().await;
        }
    }

    #[tokio::test]
    async fn a_turn_its_worker_dropped_before_it_sent_output_runs_again_from_its_input() {
        let router = MockRouter::new(Some(WorkerId(7)));
        let sessions = Sessions::new(router.clone());
        let mut turn = launch();
        if let ClientMessage::LaunchProcess { input, .. } = &mut turn.message {
            *input = r#"{"prompt":"hi"}"#.into();
        }
        let (_h, mut rx) = sessions.create(ident(), turn).await.unwrap();
        let req = router.dispatched.lock().unwrap()[0];
        let answer = || {
            Tokens::Chunk(ServerMessage::Response {
                corr_id: 4,
                ok: true,
                result: "p".into(),
            })
        };
        sessions.feed_from(req, answer(), Some(WorkerId(7))).await;
        assert!(matches!(
            rx.recv().await,
            Some(Tokens::Chunk(ServerMessage::Response { .. }))
        ));

        // Worker 7 goes; 8 is all there is.
        *router.dispatch_worker.lock().unwrap() = Some(WorkerId(8));
        router
            ._connected_tx
            .send_replace(Arc::new([WorkerId(8)].into_iter().collect()));
        settle().await;
        assert_eq!(router.dispatched.lock().unwrap().len(), 2);
        let relaunch = router.messages.lock().unwrap()[1].clone();
        let ClientMessage::LaunchProcess { input, .. } = &relaunch else {
            panic!("a launch");
        };
        assert_eq!(input, r#"{"prompt":"hi"}"#, "the program's own input");
        assert!(
            router.endings.lock().unwrap().is_empty(),
            "the turn goes on"
        );

        // The new launch's answer is not heard again; its frames are, and
        // late frames from the worker it left are not.
        sessions
            .feed_from(req, event("message"), Some(WorkerId(7)))
            .await;
        sessions.feed_from(req, answer(), Some(WorkerId(8))).await;
        let again = Tokens::Chunk(ServerMessage::ProcessEvent {
            process_id: "q".into(),
            event: "message".into(),
            value: String::new(),
        });
        sessions.feed_from(req, again, Some(WorkerId(8))).await;
        let Some(Tokens::Chunk(ServerMessage::ProcessEvent {
            event, process_id, ..
        })) = rx.recv().await
        else {
            panic!("the next frame");
        };
        assert_eq!(event, "message");
        assert_eq!(process_id, "p", "under the process the client knows");
        assert!(!rx.lost());
    }

    #[tokio::test]
    async fn a_turn_that_sent_output_fails_with_its_worker_and_says_why() {
        let router = MockRouter::new(Some(WorkerId(7)));
        let sessions = Sessions::new(router.clone());
        let (_h, mut rx) = sessions.create(ident(), launch()).await.unwrap();
        let req = router.dispatched.lock().unwrap()[0];
        sessions
            .feed_from(req, event("message"), Some(WorkerId(7)))
            .await;
        rx.recv().await;
        router._connected_tx.send_replace(Arc::new(HashSet::new()));
        settle().await;
        assert_eq!(
            *router.endings.lock().unwrap(),
            [(req, Outcome::Failed, By::Host)]
        );
        assert_eq!(router.dispatched.lock().unwrap().len(), 1, "not run again");
        let Some(Tokens::Chunk(ServerMessage::ProcessEvent { event, value, .. })) = rx.recv().await
        else {
            panic!("the reason");
        };
        assert_eq!(
            (event.as_str(), value.as_str()),
            ("error", LOST_AFTER_OUTPUT)
        );
        assert!(rx.lost());
    }

    #[tokio::test]
    async fn a_turn_that_sent_output_is_not_moved() {
        let router = MockRouter::new(Some(WorkerId(7)));
        let sessions = Sessions::new(router.clone());
        let (_h, _rx) = sessions.create(ident(), launch()).await.unwrap();
        let req = router.dispatched.lock().unwrap()[0];
        assert!(
            sessions.migrate(req, WorkerId(8)).await,
            "before output a turn moves"
        );
        let req = router.dispatched.lock().unwrap()[1];
        sessions
            .feed_from(req, event("message"), Some(WorkerId(8)))
            .await;
        assert!(
            !sessions.migrate(req, WorkerId(7)).await,
            "run again, it would send what the client has"
        );
        assert_eq!(router.dispatched.lock().unwrap().len(), 2);
    }

    fn upload(index: usize) -> TurnInput {
        TurnInput {
            message: ClientMessage::AddProgram {
                corr_id: 9,
                program_hash: "h".into(),
                file: "p.py".into(),
                chunk_index: index,
                total_chunks: 2,
                chunk_data: vec![0],
            },
            ..input()
        }
    }

    /// An upload goes to every worker a launch may run on, each chunk to
    /// the workers of the first, and answers once each has answered. A
    /// worker lost meanwhile is left out; one that refuses fails it, by
    /// name.
    #[tokio::test]
    async fn an_upload_goes_to_every_worker_and_answers_once_each_has_it() {
        let said = |ok: bool, result: &str| {
            Tokens::Chunk(ServerMessage::Response {
                corr_id: 9,
                ok,
                result: result.into(),
            })
        };
        // What the last of three workers does with the last chunk: refuses
        // it, or is lost.
        for refuses in [true, false] {
            let router = MockRouter::new(Some(WorkerId(1)));
            let ids = [WorkerId(1), WorkerId(2), WorkerId(3)];
            router._connected_tx.send_replace(Arc::new(ids.into()));
            *router.eligible.lock().unwrap() = ids.into();
            let sessions = Sessions::new(router.clone());
            let (handle, mut rx) = sessions.connect(ident(), upload(0)).await.unwrap();
            let first = router.dispatched.lock().unwrap().clone();
            assert_eq!(first.len(), 3);
            for req in first {
                sessions.feed(req, Tokens::Eos).await;
            }
            assert!(matches!(rx.recv().await, Some(Tokens::Eos)));

            // One that joins has not the chunks before.
            router.eligible.lock().unwrap().push(WorkerId(4));
            let mut rx = handle.turn(upload(1)).await.unwrap();
            let last = router.dispatched.lock().unwrap()[3..].to_vec();
            let mut pins = router.pins.lock().unwrap()[3..].to_vec();
            pins.sort();
            assert_eq!(pins, ids.map(Some));
            let req_of = |worker| {
                let turns = sessions.inner.turns.lock().unwrap();
                *last
                    .iter()
                    .find(|req| turns[req].worker == Some(worker))
                    .unwrap()
            };
            let reqs = ids.map(req_of);
            for req in &reqs[..2] {
                sessions.feed(*req, said(true, "p@1")).await;
                sessions.feed(*req, Tokens::Eos).await;
            }
            assert!(
                tokio::time::timeout(Duration::from_millis(50), rx.recv())
                    .await
                    .is_err(),
                "the third has not answered"
            );
            if refuses {
                sessions.feed(reqs[2], said(false, "bad bytes")).await;
                sessions.feed(reqs[2], Tokens::Eos).await;
            } else {
                let left = HashSet::from([WorkerId(1), WorkerId(2)]);
                router._connected_tx.send_replace(Arc::new(left));
            }
            let Some(Tokens::Chunk(ServerMessage::Response { ok, result, .. })) =
                tokio::time::timeout(Duration::from_secs(5), rx.recv())
                    .await
                    .unwrap()
            else {
                panic!("an answer");
            };
            if refuses {
                assert!(!ok);
                assert_eq!(result, "worker 3 refused the program: bad bytes");
            } else {
                assert!(ok);
                assert_eq!(result, "p@1");
            }
            assert!(matches!(rx.recv().await, Some(Tokens::Eos)));
            assert_eq!(router.dispatched.lock().unwrap().len(), 6, "run once each");
        }
    }

    /// A program is installed when every worker a launch may run on has it.
    #[tokio::test]
    async fn a_program_one_worker_lacks_is_not_installed() {
        for (answers, installed) in [
            (["true", "false"], "false"),
            (["false", "true"], "false"),
            (["true", "true"], "true"),
        ] {
            let router = MockRouter::new(Some(WorkerId(1)));
            *router.eligible.lock().unwrap() = vec![WorkerId(1), WorkerId(2)];
            let sessions = Sessions::new(router.clone());
            let check = TurnInput {
                message: ClientMessage::CheckProgram {
                    corr_id: 9,
                    inferlet: "p".into(),
                },
                ..input()
            };
            let (_h, mut rx) = sessions.connect(ident(), check).await.unwrap();
            let reqs = router.dispatched.lock().unwrap().clone();
            assert_eq!(reqs.len(), 2);
            for (req, result) in reqs.into_iter().zip(answers) {
                let said = Tokens::Chunk(ServerMessage::Response {
                    corr_id: 9,
                    ok: true,
                    result: result.into(),
                });
                sessions.feed(req, said).await;
                sessions.feed(req, Tokens::Eos).await;
            }
            let Some(Tokens::Chunk(ServerMessage::Response { result, .. })) = rx.recv().await
            else {
                panic!("an answer");
            };
            assert_eq!(result, installed);
            assert!(matches!(rx.recv().await, Some(Tokens::Eos)));
        }
    }

    /// A turn that can go on (it has a `Resume`) moves after it sent
    /// output: it is cancelled where it was and launched again elsewhere
    /// from what the client was sent.
    #[tokio::test]
    async fn a_turn_that_can_go_on_moves_after_output_under_its_process() {
        let router = MockRouter::new(Some(WorkerId(7)));
        let sessions = Sessions::new(router.clone());
        let mut input = launch();
        input.resume = Some(Resume::from_fn(Arc::new(|value: &str| {
            Some(format!("after {value}"))
        })));
        let (_h, _rx) = sessions.create(ident(), input).await.unwrap();
        let req = router.dispatched.lock().unwrap()[0];
        let said = Tokens::Chunk(ServerMessage::ProcessEvent {
            process_id: "p".into(),
            event: "message".into(),
            value: "one".into(),
        });
        sessions.feed_from(req, said, Some(WorkerId(7))).await;
        *router.dispatch_worker.lock().unwrap() = Some(WorkerId(8));
        assert!(sessions.migrate(req, WorkerId(8)).await);
        assert_eq!(*router.cancels.lock().unwrap(), [(WorkerId(7), req)]);
        let ClientMessage::LaunchProcess { input, .. } = router.messages.lock().unwrap()[1].clone()
        else {
            panic!("a launch");
        };
        assert_eq!(input, "after one", "it goes on after what was sent");
    }

    #[tokio::test]
    async fn cancelled_dispatches_are_cancelled_where_they_land() {
        let router = MockRouter::new(Some(WorkerId(7)));
        let sessions = Sessions::new(router.clone());
        router.held.store(true, Ordering::Release);

        let create = tokio::spawn({
            let sessions = sessions.clone();
            async move { sessions.create(ident(), input()).await }
        });
        router.entered.notified().await;
        create.abort();
        let _ = create.await;
        router.release.notify_one();
        settle().await;
        assert_eq!(
            *router.cancels.lock().unwrap(),
            vec![(WorkerId(7), ReqId(0))]
        );
        assert!(router.ended.lock().unwrap().contains(&SessionId(0)));
        assert_eq!(sessions.live(), 0);

        router.held.store(false, Ordering::Release);
        let (handle, _rx) = sessions.create(ident(), input()).await.unwrap();
        router.held.store(true, Ordering::Release);
        {
            let mut turn = Box::pin(handle.turn(input()));
            tokio::select! {
                _ = router.entered.notified() => {}
                _ = &mut turn => panic!("turn dispatched while held"),
            }
        }
        router.release.notify_one();
        settle().await;
        assert!(
            router
                .cancels
                .lock()
                .unwrap()
                .contains(&(WorkerId(7), ReqId(2)))
        );
        assert!(!sessions.inner.turns.lock().unwrap().contains_key(&ReqId(2)));
        assert!(!router.ended.lock().unwrap().contains(&handle.id()));
    }

    #[tokio::test]
    async fn resume_builds_lazily_only_on_migrate() {
        let router = MockRouter::new(Some(WorkerId(7)));
        let sessions = Sessions::new(router.clone());
        let noted = Arc::new(AtomicUsize::new(0));
        let built = Arc::new(AtomicUsize::new(0));
        let noted_c = noted.clone();
        let built_c = built.clone();
        let last: Arc<Mutex<String>> = Arc::default();
        let last_note = last.clone();
        let last_build = last.clone();

        let mut input = launch();
        input.resume = Some(Resume::lazy(
            move |value: &str| {
                noted_c.fetch_add(1, Ordering::Relaxed);
                *last_note.lock().unwrap() = value.to_string();
            },
            move || {
                built_c.fetch_add(1, Ordering::Relaxed);
                Some(format!("resumed:{}", *last_build.lock().unwrap()))
            },
        ));
        let (_h, mut rx) = sessions.create(ident(), input).await.unwrap();
        let req = router.dispatched.lock().unwrap()[0];

        for i in 0..50 {
            let chunk = Tokens::Chunk(ServerMessage::ProcessEvent {
                process_id: "p".into(),
                event: "message".into(),
                value: format!("tok-{i}"),
            });
            sessions.feed_from(req, chunk, Some(WorkerId(7))).await;
            let _ = rx.recv().await;
        }
        assert_eq!(noted.load(Ordering::Relaxed), 50);
        assert_eq!(
            built.load(Ordering::Relaxed),
            0,
            "resumed launch input must NOT be built during normal streaming"
        );

        *router.dispatch_worker.lock().unwrap() = Some(WorkerId(8));
        assert!(sessions.migrate(req, WorkerId(8)).await);
        assert_eq!(
            built.load(Ordering::Relaxed),
            1,
            "resumed launch input should be built lazily once on migrate"
        );
        let ClientMessage::LaunchProcess { input, .. } = router.messages.lock().unwrap()[1].clone()
        else {
            panic!("expected LaunchProcess");
        };
        assert_eq!(input, "resumed:tok-49");
    }

    #[tokio::test]
    async fn dropping_handle_after_return_skips_worker_cancel() {
        let router = MockRouter::new(Some(WorkerId(7)));
        let sessions = Sessions::new(router.clone());
        let (handle, mut rx) = sessions.create(ident(), launch()).await.unwrap();
        let req = router.dispatched.lock().unwrap()[0];

        sessions.feed(req, event("return")).await;
        let _ = rx.recv().await;
        // Drop handle before Tokens::Eos arrives (exact compat non-stream path).
        drop(handle);
        settle().await;

        assert!(
            router.cancels.lock().unwrap().is_empty(),
            "completed turn must not fire spurious worker cancel on SessionHandle drop"
        );
        assert_eq!(
            *router.endings.lock().unwrap(),
            [(req, Outcome::Completed, By::Host)]
        );
    }
}
