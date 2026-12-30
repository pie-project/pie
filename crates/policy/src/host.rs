//! The host: what the engine has reported, the policies, and the rounds
//! that call them.
//!
//! The engine's thread only ever appends an event or updates a counter; it
//! never waits for a policy. The port that embeds the host keeps its time
//! ([`Host::set_now`]) and runs its rounds ([`Host::run`]): a round takes the
//! events, freezes a snapshot, calls each policy, and commits each call's
//! writes whole. The port then enacts what changed, at its own pace.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use crate::runtime::{Call, Fault, Proc, Program, Snapshot, snap, wit, wit_subject};
use crate::tables::{self, COLUMNS, Column, Prefix, Refusal, Subject, Tables, TierSet, Value};

/// How soon a policy whose call failed is called again, doubled for each
/// failure in a row.
const RETRY_NS: u64 = 1_000_000;

#[derive(Clone)]
pub struct Config {
    /// The columns this host's engine or router can enact.
    pub supported: Vec<String>,
    /// CPU time one call may take.
    pub deadline_ms: u64,
    /// Failed calls in a row before a policy's rows are withdrawn.
    pub lease_calls: u32,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            supported: COLUMNS.iter().map(|c| c.to_string()).collect(),
            deadline_ms: 50,
            lease_calls: 3,
        }
    }
}

/// What a snapshot is built from. The maps are persistent (`imbl`): a
/// round clones them under the lock in O(1) and builds its snapshot after
/// the lock is released, so the engine's appends never wait on it.
type Map<K, V> = imbl::HashMap<K, V>;

/// A subject's hints or attributes: small, shared with a snapshot until the
/// next change copies them.
type Named = Arc<HashMap<String, Value>>;

#[derive(Clone)]
struct Parts {
    procs: Map<String, Proc>,
    workers: Map<String, snap::Worker>,
    sets: Map<String, snap::WorkingSet>,
    hints: Map<Subject, Named>,
    attrs: Map<Subject, Named>,
}

#[derive(Default)]
struct State {
    procs: Map<String, Proc>,
    workers: Map<String, snap::Worker>,
    sets: Map<String, snap::WorkingSet>,
    hints: Map<Subject, Named>,
    attrs: Map<Subject, Named>,
    events: Vec<wit::Event>,
    /// Columns with a row newly refused: their writers hear `refused`.
    refused: Vec<&'static str>,
    /// Sessions closed since the last round: their notes go after the
    /// round that hears `closed`.
    closed: Vec<String>,
    /// Processes that exited since the last round: that round sees them
    /// and reaps them, so it needs no scan of every process.
    exited: Vec<String>,
    /// The sequence number of the last event reported.
    seq: u64,
}

/// A running process's counts at a step: (id, prompt tokens, cached tokens,
/// generated tokens), each `None` where the engine has not counted it.
pub type Counter = (String, Option<u32>, Option<u32>, Option<u32>);

/// One column's changes since the last poll.
#[derive(Debug, Clone, PartialEq)]
pub struct ColumnDelta<K, V> {
    /// A key and its row now; `None`: no row (the default applies).
    pub rows: Vec<(K, Option<V>)>,
    /// `Some(v)` if the default changed: `Some(None)` is the column's own.
    pub default: Option<Option<V>>,
}

impl<K, V> ColumnDelta<K, V> {
    pub fn is_empty(&self) -> bool {
        self.rows.is_empty() && self.default.is_none()
    }
}

/// What changed in the tables since the last poll (`Host::poll_delta`).
#[derive(Debug, Clone)]
pub struct Delta {
    pub schedule_priority: ColumnDelta<String, i64>,
    pub schedule_hold: ColumnDelta<String, bool>,
    pub retention_priority: ColumnDelta<Prefix, i64>,
    pub retention_tiers: ColumnDelta<Prefix, TierSet>,
    pub placement_workers: ColumnDelta<String, Vec<String>>,
    pub placement_helpers: ColumnDelta<String, Vec<String>>,
    pub replication_workers: ColumnDelta<Prefix, Vec<String>>,
    /// pie's extension: group -> tenants, sorted.
    pub share_groups: ColumnDelta<String, Vec<String>>,
    /// pie's extension: Tier-1 cluster memory governance directives.
    pub memory_budgets: ColumnDelta<tables::BudgetTarget, tables::BudgetDirective>,
    /// Processes to end, and why.
    pub terminate: Vec<(String, String)>,
    /// Notes written for the other scope: (writer, subject, name, value).
    pub notes: Vec<(String, Subject, String, Option<Value>)>,
}

#[derive(Default, Clone)]
pub struct Stats {
    pub rounds: u64,
    pub calls: u64,
    pub traps: u64,
    pub deadlines: u64,
    pub withdrawn: u64,
    pub call_ns: u64,
    pub max_call_ns: u64,
    pub commits: u64,
    pub last_fault: Option<String>,
}

struct Shared {
    config: Config,
    /// The time as the port last set it.
    now: AtomicU64,
    state: Mutex<State>,
    tables: Arc<Mutex<Tables>>,
    programs: Mutex<Vec<Program>>,
    /// Events for the next round that one policy must not hear (its own
    /// note): (the policy's index, the event).
    carry: Mutex<Vec<(usize, wit::Event)>>,
    /// Bumped by every commit that changed something a port enacts.
    version: AtomicU64,
    /// The last event sequence number a completed round has taken
    /// (`Host::heard`).
    heard: AtomicU64,
    /// Events are waiting for a round.
    pending: AtomicBool,
    /// The earliest alarm, or `u64::MAX`.
    alarm_at: AtomicU64,
    stats: Mutex<Stats>,
}

pub struct Host {
    shared: Shared,
}

fn by_of(name: &str) -> wit::By {
    match name {
        "policy" => wit::By::Policy,
        "client" => wit::By::Client,
        _ => wit::By::Host,
    }
}

impl Shared {
    fn now(&self) -> u64 {
        self.now.load(Ordering::Relaxed)
    }

    /// Queues an event for the next round: its sequence number.
    fn push(&self, state: &mut State, event: wit::Event) -> u64 {
        state.events.push(event);
        state.seq += 1;
        self.pending.store(true, Ordering::Release);
        state.seq
    }

    fn move_to(&self, proc: &mut Proc, to: wit::ProcessState, now: u64) {
        let spent = now.saturating_sub(proc.since);
        if proc.rec.state == wit::ProcessState::Running {
            proc.rec.service += spent;
        } else {
            proc.rec.waited += spent;
        }
        proc.since = proc.since.max(now);
        proc.rec.state = to;
    }

    /// The state's maps as they are now: O(1), for under the lock.
    fn parts(state: &State) -> Parts {
        Parts {
            procs: state.procs.clone(),
            workers: state.workers.clone(),
            sets: state.sets.clone(),
            hints: state.hints.clone(),
            attrs: state.attrs.clone(),
        }
    }

    /// A round's snapshot: the maps as `parts` took them, read lazily.
    fn snapshot(parts: Parts, now: u64) -> Snapshot {
        Snapshot::new(
            now,
            parts.procs,
            parts.workers,
            parts.sets,
            parts.hints,
            parts.attrs,
        )
    }

    /// One round: every policy that has something to hear is called once,
    /// on one snapshot, and each call's writes are committed as it returns.
    fn round(&self, force: bool) -> bool {
        let now = self.now();
        let (events, parts, refused, exited, closed, upto) = {
            let mut state = self.state.lock().unwrap();
            let upto = state.seq;
            self.pending.store(false, Ordering::Release);
            let events = std::mem::take(&mut state.events);
            let refused = std::mem::take(&mut state.refused);
            let parts = Self::parts(&state);
            // An exited process is seen by this round and no other (one
            // that arrived again under the same id since is live).
            let exited: Vec<String> = std::mem::take(&mut state.exited)
                .into_iter()
                .filter(|id| {
                    state
                        .procs
                        .get(id)
                        .is_some_and(|p| p.rec.state == wit::ProcessState::Exited)
                })
                .collect();
            for id in &exited {
                state.procs.remove(id);
                state.hints.remove(&Subject::Process(id.clone()));
                state.attrs.remove(&Subject::Process(id.clone()));
            }
            let closed = std::mem::take(&mut state.closed);
            (events, parts, refused, exited, closed, upto)
        };
        let snapshot = Arc::new(Self::snapshot(parts, now));
        let carried = std::mem::take(&mut *self.carry.lock().unwrap());
        let mut programs = self.programs.lock().unwrap();
        let mut changed = false;
        let mut noted: Vec<(usize, wit::Event)> = Vec::new();
        let mut called = false;
        for index in 0..programs.len() {
            let program = &mut programs[index];
            let mut heard = events.clone();
            heard.extend(
                carried
                    .iter()
                    .filter(|(writer, _)| *writer > index)
                    .map(|(_, e)| e.clone()),
            );
            heard.extend(noted.iter().map(|(_, e)| e.clone()));
            if refused.iter().any(|column| program.writes(column)) {
                heard.push(wit::Event::Refused);
            }
            if program.alarm.is_some_and(|at| at <= now) {
                program.alarm = None;
                heard.push(wit::Event::Alarm);
            }
            // A policy's first call may hear nothing: it plans from the
            // snapshot as it starts. So may a forced round's.
            if heard.is_empty() && !program.fresh && !force {
                continue;
            }
            program.fresh = false;
            called = true;
            let call = Call {
                policy: program.name.clone(),
                snapshot: snapshot.clone(),
                tables: self.tables.clone(),
                staged: Default::default(),
            };
            let started = Instant::now();
            let result = program.react(call, &heard, now, self.config.deadline_ms);
            let spent = started.elapsed().as_nanos() as u64;
            let mut stats = self.stats.lock().unwrap();
            stats.calls += 1;
            stats.call_ns += spent;
            stats.max_call_ns = stats.max_call_ns.max(spent);
            match result {
                Ok(staged) => {
                    program.failures = 0;
                    if let Some(at) = staged.alarm {
                        program.alarm = Some(at);
                    }
                    let mut tables = self.tables.lock().unwrap();
                    let before = tables.notes_out.len();
                    if tables.commit(&program.name, staged) {
                        changed = true;
                        stats.commits += 1;
                    }
                    // A note for the other scope is a change a port carries.
                    if tables.notes_out.len() > before {
                        changed = true;
                    }
                    for (_, subject, name, _) in &tables.notes_out[before..] {
                        noted.push((
                            index,
                            wit::Event::NoteChanged(wit::Change {
                                subject: wit_subject(subject),
                                name: name.clone(),
                            }),
                        ));
                    }
                }
                Err(fault) => {
                    program.failures += 1;
                    match &fault {
                        Fault::Deadline => stats.deadlines += 1,
                        Fault::Trap(_) => stats.traps += 1,
                    }
                    stats.last_fault = Some(format!("{}: {fault:?}", program.name));
                    // A fresh instance takes the next call, and is called
                    // soon whether or not anything happens: a policy that
                    // traps once recovers at once, and one that keeps
                    // failing runs out its lease in a few milliseconds
                    // rather than waiting for events that may never come.
                    program.fresh = true;
                    let retry = now + RETRY_NS * (1 << program.failures.min(6)) as u64;
                    program.alarm = Some(program.alarm.map_or(retry, |at| at.min(retry)));
                    if program.failures >= self.config.lease_calls {
                        // The lease ran out: the columns' own defaults.
                        let mut tables = self.tables.lock().unwrap();
                        if tables.withdraw(&program.imports) {
                            changed = true;
                            stats.withdrawn += 1;
                        }
                        // Called again at its next event, as a fresh
                        // instance: one that recovers writes its rows anew.
                        program.alarm = None;
                    }
                }
            }
        }
        // A note reaches the policies after its writer in this round, and
        // the ones before it in the next.
        noted.retain(|(writer, _)| *writer > 0);
        if !noted.is_empty() {
            self.carry.lock().unwrap().extend(noted);
            self.pending.store(true, Ordering::Release);
        }
        {
            let mut tables = self.tables.lock().unwrap();
            for id in &exited {
                changed |= tables.reap_process(id);
            }
            for session in closed {
                tables.notes.remove(&Subject::Session(session));
            }
        }
        let alarm = programs
            .iter()
            .filter_map(|p| p.alarm)
            .min()
            .unwrap_or(u64::MAX);
        self.alarm_at.store(alarm, Ordering::Release);
        self.stats.lock().unwrap().rounds += called as u64;
        if changed {
            self.version.fetch_add(1, Ordering::Release);
        }
        // Every policy has now been called on what was reported up to
        // `upto` (or had nothing to hear), its writes committed: a gate
        // waiting on an arrival can open.
        self.heard.fetch_max(upto, Ordering::Release);
        changed
    }
}

impl Host {
    pub fn new(config: Config) -> Host {
        let shared = Shared {
            config,
            now: AtomicU64::new(0),
            state: Mutex::new(State::default()),
            tables: Arc::new(Mutex::new(Tables::default())),
            programs: Mutex::new(Vec::new()),
            carry: Mutex::new(Vec::new()),
            version: AtomicU64::new(0),
            heard: AtomicU64::new(0),
            pending: AtomicBool::new(false),
            alarm_at: AtomicU64::new(u64::MAX),
            stats: Mutex::new(Stats::default()),
        };
        Host { shared }
    }

    /// Loads a policy. Its imports are what it may write: a column this
    /// host cannot enact, or one another policy writes, refuses the load.
    pub fn load(&self, name: &str, wasm: &[u8]) -> Result<Vec<String>, String> {
        let program = Program::load(name, wasm)?;
        let mut programs = self.shared.programs.lock().unwrap();
        if programs.iter().any(|p| p.name == name) {
            return Err(format!("a policy named {name} is loaded"));
        }
        for import in &program.imports {
            if !COLUMNS.contains(&import.as_str()) {
                continue;
            }
            if !self.shared.config.supported.iter().any(|c| c == import) {
                return Err(format!(
                    "{name} writes {import}, which this host cannot enact"
                ));
            }
            if let Some(other) = programs.iter().find(|p| p.writes(import)) {
                return Err(format!("{name} and {} both write {import}", other.name));
            }
        }
        let imports = program.imports.clone();
        programs.push(program);
        drop(programs);
        // Its first call: a policy plans from the snapshot when it starts.
        self.shared.pending.store(true, Ordering::Release);
        Ok(imports)
    }

    pub fn unload(&self, name: &str) -> bool {
        let mut programs = self.shared.programs.lock().unwrap();
        let Some(index) = programs.iter().position(|p| p.name == name) else {
            return false;
        };
        let program = programs.remove(index);
        if self
            .shared
            .tables
            .lock()
            .unwrap()
            .withdraw(&program.imports)
        {
            self.shared.version.fetch_add(1, Ordering::Release);
        }
        true
    }

    // Time.

    /// States the time, in nanoseconds: the port's clock.
    pub fn set_now(&self, now: u64) {
        self.shared.now.store(now, Ordering::Relaxed);
    }

    /// Runs a round now, if there is anything to hear or it is forced.
    pub fn run(&self, force: bool) -> bool {
        (force || self.due()) && self.shared.round(force)
    }

    /// The earliest time a policy asked to be called again.
    pub fn alarm(&self) -> Option<u64> {
        match self.shared.alarm_at.load(Ordering::Acquire) {
            u64::MAX => None,
            at => Some(at),
        }
    }

    /// Whether there is something for a round to hear.
    pub fn due(&self) -> bool {
        if self.shared.pending.load(Ordering::Acquire) {
            return true;
        }
        let alarm = self.shared.alarm_at.load(Ordering::Acquire);
        alarm != u64::MAX && self.shared.now() >= alarm
    }

    pub fn version(&self) -> u64 {
        self.shared.version.load(Ordering::Acquire)
    }

    /// The last sequence number every policy has heard: the events up to
    /// it were taken by a round that has ended, with every policy called
    /// on them (a call that trapped heard them too) and its writes
    /// committed. A gate that must not dispatch before the policies have
    /// seen an arrival waits until `heard() >= arrived(..)`.
    pub fn heard(&self) -> u64 {
        self.shared.heard.load(Ordering::Acquire)
    }

    // What the engine reports.

    #[allow(clippy::too_many_arguments)]
    pub fn arrived(
        &self,
        id: &str,
        session: Option<String>,
        tenant: Option<String>,
        worker: Option<String>,
        prompt_tokens: Option<u32>,
        max_tokens: Option<u32>,
        hints: Vec<(String, Value)>,
        age_ns: u64,
    ) -> u64 {
        let now = self.shared.now();
        let arrival = now.saturating_sub(age_ns);
        let mut state = self.shared.state.lock().unwrap();
        let rec = snap::Process {
            id: id.to_string(),
            session,
            tenant,
            state: if worker.is_some() {
                wit::ProcessState::Waiting
            } else {
                wit::ProcessState::Pending
            },
            worker,
            arrival,
            first_token: None,
            service: 0,
            waited: 0,
            prompt_tokens,
            cached_tokens: None,
            generated_tokens: 0,
            max_tokens,
        };
        state.procs.insert(
            id.to_string(),
            Proc {
                rec,
                since: arrival,
            },
        );
        if !hints.is_empty() {
            Arc::make_mut(
                state
                    .hints
                    .entry(Subject::Process(id.to_string()))
                    .or_default(),
            )
            .extend(hints);
        }
        self.shared
            .push(&mut state, wit::Event::Arrived(id.to_string()))
    }

    pub fn dispatched(&self, id: &str, worker: &str) {
        let now = self.shared.now();
        let mut state = self.shared.state.lock().unwrap();
        let Some(proc) = state.procs.get_mut(id) else {
            return;
        };
        proc.rec.worker = Some(worker.to_string());
        if proc.rec.state == wit::ProcessState::Pending {
            self.shared.move_to(proc, wit::ProcessState::Waiting, now);
        }
        self.shared.push(
            &mut state,
            wit::Event::Dispatched(wit::Dispatch {
                process: id.to_string(),
                worker: worker.to_string(),
            }),
        );
    }

    /// Started or resumed.
    pub fn started(&self, id: &str) {
        let now = self.shared.now();
        let mut state = self.shared.state.lock().unwrap();
        let Some(proc) = state.procs.get_mut(id) else {
            return;
        };
        if proc.rec.state == wit::ProcessState::Running {
            return;
        }
        self.shared.move_to(proc, wit::ProcessState::Running, now);
        self.shared
            .push(&mut state, wit::Event::Started(id.to_string()));
    }

    pub fn paused(&self, id: &str, by: &str) {
        let now = self.shared.now();
        let mut state = self.shared.state.lock().unwrap();
        let Some(proc) = state.procs.get_mut(id) else {
            return;
        };
        if proc.rec.state == wit::ProcessState::Paused {
            return;
        }
        self.shared.move_to(proc, wit::ProcessState::Paused, now);
        self.shared.push(
            &mut state,
            wit::Event::Paused(wit::Pause {
                process: id.to_string(),
                by: by_of(by),
            }),
        );
    }

    pub fn exited(
        &self,
        id: &str,
        outcome: &str,
        prompt_tokens: Option<u32>,
        cached_tokens: Option<u32>,
        generated_tokens: u32,
    ) {
        let now = self.shared.now();
        let mut state = self.shared.state.lock().unwrap();
        let Some(proc) = state.procs.get_mut(id) else {
            return;
        };
        if proc.rec.state == wit::ProcessState::Exited {
            return;
        }
        self.shared.move_to(proc, wit::ProcessState::Exited, now);
        state.exited.push(id.to_string());
        let Some(proc) = state.procs.get_mut(id) else {
            return;
        };
        proc.rec.prompt_tokens = prompt_tokens.or(proc.rec.prompt_tokens);
        proc.rec.cached_tokens = cached_tokens.or(proc.rec.cached_tokens);
        proc.rec.generated_tokens = generated_tokens.max(proc.rec.generated_tokens);
        if proc.rec.first_token.is_none() && generated_tokens > 0 {
            proc.rec.first_token = Some(now);
        }
        let outcome = match outcome {
            "completed" => wit::Outcome::Completed,
            "cancelled" => wit::Outcome::Cancelled,
            _ => wit::Outcome::Failed,
        };
        self.shared.push(
            &mut state,
            wit::Event::Exited(wit::Exit {
                process: id.to_string(),
                outcome,
            }),
        );
    }

    /// The counters of live processes, as of now: (id, prompt tokens,
    /// cached tokens, generated tokens).
    pub fn tick(&self, counters: Vec<Counter>) {
        let now = self.shared.now();
        let mut state = self.shared.state.lock().unwrap();
        for (id, prompt, cached, generated) in counters {
            if let Some(proc) = state.procs.get_mut(&id) {
                proc.rec.prompt_tokens = prompt.or(proc.rec.prompt_tokens);
                proc.rec.cached_tokens = cached.or(proc.rec.cached_tokens);
                if let Some(generated) = generated {
                    if generated > 0 && proc.rec.first_token.is_none() {
                        proc.rec.first_token = Some(now);
                    }
                    proc.rec.generated_tokens = generated;
                }
            }
        }
    }

    pub fn closed(&self, session: &str) {
        let mut state = self.shared.state.lock().unwrap();
        state.hints.remove(&Subject::Session(session.to_string()));
        state.closed.push(session.to_string());
        self.shared
            .push(&mut state, wit::Event::Closed(session.to_string()));
    }

    /// A client set a hint (some) or removed it (none).
    pub fn hint(&self, subject: Subject, name: &str, value: Option<Value>) {
        let mut state = self.shared.state.lock().unwrap();
        let changed = match value {
            Some(v) => {
                Arc::make_mut(state.hints.entry(subject.clone()).or_default())
                    .insert(name.to_string(), v.clone())
                    != Some(v)
            }
            None => state
                .hints
                .get_mut(&subject)
                .is_some_and(|h| Arc::make_mut(h).remove(name).is_some()),
        };
        if changed {
            self.shared.push(
                &mut state,
                wit::Event::HintChanged(wit::Change {
                    subject: wit_subject(&subject),
                    name: name.to_string(),
                }),
            );
        }
    }

    /// A measured value beyond the records (`get-attr`). No event.
    pub fn attr(&self, subject: Subject, name: &str, value: Option<Value>) {
        let mut state = self.shared.state.lock().unwrap();
        match value {
            Some(v) => {
                Arc::make_mut(state.attrs.entry(subject).or_default()).insert(name.to_string(), v);
            }
            None => {
                if let Some(attrs) = state.attrs.get_mut(&subject) {
                    Arc::make_mut(attrs).remove(name);
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn put_worker(
        &self,
        id: &str,
        draining: bool,
        tiers: Vec<(wit::Tier, Option<u64>, u64)>,
        running: u32,
        waiting: u32,
        step_ns: Option<u64>,
    ) {
        let now = self.shared.now();
        let mut state = self.shared.state.lock().unwrap();
        let rec = snap::Worker {
            id: id.to_string(),
            draining,
            tiers: tiers
                .into_iter()
                .map(|(tier, capacity_tokens, used_tokens)| snap::Room {
                    tier,
                    capacity_tokens,
                    used_tokens,
                })
                .collect(),
            running,
            waiting,
            step: step_ns,
            as_of: now,
        };
        let news = state
            .workers
            .get(id)
            .is_none_or(|old| old.draining != draining);
        state.workers.insert(id.to_string(), rec);
        if news {
            self.shared
                .push(&mut state, wit::Event::WorkerChanged(id.to_string()));
        }
    }

    pub fn remove_worker(&self, id: &str) {
        let mut state = self.shared.state.lock().unwrap();
        if state.workers.remove(id).is_some() {
            state.hints.remove(&Subject::Worker(id.to_string()));
            state.attrs.remove(&Subject::Worker(id.to_string()));
            if self.shared.tables.lock().unwrap().reap_worker(id) {
                self.shared.version.fetch_add(1, Ordering::Release);
            }
            self.shared
                .push(&mut state, wit::Event::WorkerChanged(id.to_string()));
        }
    }

    /// A working set as it is now. `idle_ns` is how long since its last
    /// use. No event: `retained` and `evicted` are reported apart.
    #[allow(clippy::too_many_arguments)]
    pub fn put_working_set(
        &self,
        id: &str,
        parent: Option<String>,
        owner: Option<String>,
        session: Option<String>,
        tokens: u32,
        idle_ns: u64,
        copies: Vec<(String, wit::Tier, u32)>,
    ) {
        let now = self.shared.now();
        let mut state = self.shared.state.lock().unwrap();
        state.sets.insert(
            id.to_string(),
            snap::WorkingSet {
                id: id.to_string(),
                parent,
                owner,
                session,
                tokens,
                last_use: now.saturating_sub(idle_ns),
                copies: copies
                    .into_iter()
                    .map(|(worker, tier, tokens)| snap::Replica {
                        worker,
                        tier,
                        tokens,
                    })
                    .collect(),
            },
        );
    }

    pub fn retained(&self, working_set: &str, worker: &str) {
        let mut state = self.shared.state.lock().unwrap();
        if let Some(set) = state.sets.get_mut(working_set) {
            set.owner = None;
        }
        self.shared.push(
            &mut state,
            wit::Event::Retained(wit::Retention {
                working_set: working_set.to_string(),
                worker: worker.to_string(),
            }),
        );
    }

    /// The last of a working set left `worker`. With `gone`, it is nowhere
    /// any more: its rows and notes go with it.
    pub fn evicted(&self, working_set: &str, worker: &str, by: &str, gone: bool) {
        let mut state = self.shared.state.lock().unwrap();
        if gone {
            state.sets.remove(working_set);
            state
                .hints
                .remove(&Subject::WorkingSet(working_set.to_string()));
            state
                .attrs
                .remove(&Subject::WorkingSet(working_set.to_string()));
            if self
                .shared
                .tables
                .lock()
                .unwrap()
                .reap_working_set(working_set)
            {
                self.shared.version.fetch_add(1, Ordering::Release);
            }
        }
        self.shared.push(
            &mut state,
            wit::Event::Evicted(wit::Eviction {
                working_set: working_set.to_string(),
                worker: worker.to_string(),
                by: by_of(by),
            }),
        );
    }

    /// The port cannot enact a row (some), or now can (none). `key` is a
    /// process id, or a working set and its token count.
    pub fn refuse(
        &self,
        column: &str,
        key: &str,
        tokens: Option<u32>,
        why: Option<Refusal>,
    ) -> bool {
        fn mark<K: std::hash::Hash + Eq + Clone, V>(
            column: &mut Column<K, V>,
            key: K,
            why: Option<Refusal>,
        ) -> bool {
            match why {
                Some(why) if column.rows.contains_key(&key) => {
                    column.refused.insert(key, why) != Some(why)
                }
                Some(_) => false,
                None => {
                    column.refused.remove(&key);
                    false
                }
            }
        }
        let Some(name) = COLUMNS.iter().find(|c| **c == column) else {
            return false;
        };
        let mut tables = self.shared.tables.lock().unwrap();
        let prefix: Prefix = (key.to_string(), tokens);
        let news = match *name {
            tables::SCHEDULE_PRIORITY => mark(&mut tables.schedule_priority, key.to_string(), why),
            tables::SCHEDULE_HOLD => mark(&mut tables.schedule_hold, key.to_string(), why),
            tables::RETENTION_PRIORITY => mark(&mut tables.retention_priority, prefix, why),
            tables::RETENTION_TIERS => mark(&mut tables.retention_tiers, prefix, why),
            tables::PLACEMENT_WORKERS => mark(&mut tables.placement_workers, key.to_string(), why),
            tables::PLACEMENT_HELPERS => mark(&mut tables.placement_helpers, key.to_string(), why),
            tables::REPLICATION_WORKERS => mark(&mut tables.replication_workers, prefix, why),
            _ => false,
        };
        drop(tables);
        if news {
            let mut state = self.shared.state.lock().unwrap();
            state.refused.push(name);
            self.shared.pending.store(true, Ordering::Release);
        }
        news
    }

    // What the port enacts.

    /// What changed in the tables since the last `poll` or `poll_delta`,
    /// typed: per column the rows that changed (`None`: no row now) and
    /// the default if it changed (`Some(None)`: the column's own again),
    /// then the processes to terminate and the notes for the other scope.
    /// Coalesced: a port enacts only the difference.
    pub fn poll_delta(&self) -> Delta {
        fn take<K: Clone + Eq + std::hash::Hash, V: Clone>(
            c: &mut Column<K, V>,
        ) -> ColumnDelta<K, V> {
            let rows = c.changed.drain().collect();
            let default = std::mem::take(&mut c.default_changed).then(|| c.default.clone());
            ColumnDelta { rows, default }
        }
        let mut tables = self.shared.tables.lock().unwrap();
        let t = &mut *tables;
        Delta {
            schedule_priority: take(&mut t.schedule_priority),
            schedule_hold: take(&mut t.schedule_hold),
            retention_priority: take(&mut t.retention_priority),
            retention_tiers: take(&mut t.retention_tiers),
            placement_workers: take(&mut t.placement_workers),
            placement_helpers: take(&mut t.placement_helpers),
            replication_workers: take(&mut t.replication_workers),
            share_groups: take(&mut t.share_groups),
            memory_budgets: take(&mut t.memory_budgets),
            terminate: std::mem::take(&mut t.terminate),
            notes: std::mem::take(&mut t.notes_out),
        }
    }

    pub fn stats(&self) -> Stats {
        self.shared.stats.lock().unwrap().clone()
    }
}
