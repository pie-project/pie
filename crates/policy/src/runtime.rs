//! A policy as a wasm component: its imports, served from one call's
//! snapshot and staged writes, and its one export.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

use wasmtime::component::{Component, HasSelf, Linker};
use wasmtime::{Engine, Store, StoreLimits, StoreLimitsBuilder, Trap};

use crate::tables::{self, MAX_ROWS, Prefix, Refusal, Staged, Subject, Tables, TierSet};

wasmtime::component::bindgen!({
    path: "wit",
    world: "pie:policy/all@0.2.0",
});

pub use pie::policy::snapshot as snap;
pub use pie::policy::types as wit;

/// The memory one policy instance may use.
pub const MEMORY_BYTES: usize = 64 << 20;

/// A process as the host keeps it: its record as of `since`, when it last
/// changed state (`service` and `waited` are counted up to there).
#[derive(Clone)]
pub struct Proc {
    pub rec: snap::Process,
    pub since: u64,
}

impl Proc {
    /// Its record as of `now`: the time since `since` added to `service`
    /// (running) or `waited` (any other live state).
    pub fn at(&self, now: u64) -> snap::Process {
        let mut rec = self.rec.clone();
        let spent = now.saturating_sub(self.since);
        match rec.state {
            wit::ProcessState::Running => rec.service += spent,
            wit::ProcessState::Exited => {}
            _ => rec.waited += spent,
        }
        rec
    }
}

type Map<K, V> = imbl::HashMap<K, V>;
type Named = Arc<HashMap<String, tables::Value>>;

/// What one call reads: the host's state as of its start. It holds the
/// host's persistent maps (an O(1) clone taken under the lock) and builds
/// what a policy asks for when it asks: one process or worker by id from
/// the map, the full sorted lists once per round (shared by every call of
/// the round). A round no policy reads costs nothing per process.
pub struct Snapshot {
    now: u64,
    procs: Map<String, Proc>,
    workers: Map<String, snap::Worker>,
    sets: Map<String, snap::WorkingSet>,
    hints: Map<Subject, Named>,
    attrs: Map<Subject, Named>,
    processes: OnceLock<Vec<snap::Process>>,
    worker_list: OnceLock<Vec<snap::Worker>>,
    set_list: OnceLock<Vec<snap::WorkingSet>>,
}

impl Default for Snapshot {
    fn default() -> Self {
        Snapshot::new(
            0,
            Map::new(),
            Map::new(),
            Map::new(),
            Map::new(),
            Map::new(),
        )
    }
}

impl Snapshot {
    pub fn new(
        now: u64,
        procs: Map<String, Proc>,
        workers: Map<String, snap::Worker>,
        sets: Map<String, snap::WorkingSet>,
        hints: Map<Subject, Named>,
        attrs: Map<Subject, Named>,
    ) -> Self {
        Snapshot {
            now,
            procs,
            workers,
            sets,
            hints,
            attrs,
            processes: OnceLock::new(),
            worker_list: OnceLock::new(),
            set_list: OnceLock::new(),
        }
    }

    /// Every process, in a stable order (arrival, then id), so a policy
    /// that breaks ties by position is deterministic.
    pub fn processes(&self) -> &Vec<snap::Process> {
        self.processes.get_or_init(|| {
            let mut v: Vec<snap::Process> = self.procs.values().map(|p| p.at(self.now)).collect();
            v.sort_by(|a, b| (a.arrival, &a.id).cmp(&(b.arrival, &b.id)));
            v
        })
    }

    pub fn workers(&self) -> &Vec<snap::Worker> {
        self.worker_list.get_or_init(|| {
            let mut v: Vec<snap::Worker> = self.workers.values().cloned().collect();
            v.sort_by(|a, b| a.id.cmp(&b.id));
            v
        })
    }

    pub fn working_sets(&self) -> &Vec<snap::WorkingSet> {
        self.set_list.get_or_init(|| {
            let mut v: Vec<snap::WorkingSet> = self.sets.values().cloned().collect();
            v.sort_by(|a, b| a.id.cmp(&b.id));
            v
        })
    }

    pub fn process(&self, id: &str) -> Option<snap::Process> {
        self.procs.get(id).map(|p| p.at(self.now))
    }

    pub fn worker(&self, id: &str) -> Option<snap::Worker> {
        self.workers.get(id).cloned()
    }

    pub fn working_set(&self, id: &str) -> Option<snap::WorkingSet> {
        self.sets.get(id).cloned()
    }

    pub fn has_working_set(&self, id: &str) -> bool {
        self.sets.contains_key(id)
    }

    pub fn has_worker(&self, id: &str) -> bool {
        self.workers.contains_key(id)
    }

    pub fn hint(&self, of: &Subject, name: &str) -> Option<&tables::Value> {
        self.hints.get(of)?.get(name)
    }

    pub fn attr(&self, of: &Subject, name: &str) -> Option<&tables::Value> {
        self.attrs.get(of)?.get(name)
    }

    fn live_process(&self, id: &str) -> bool {
        self.procs
            .get(id)
            .is_some_and(|p| p.rec.state != wit::ProcessState::Exited)
    }
}

/// One call in progress.
pub struct Call {
    pub policy: String,
    pub snapshot: Arc<Snapshot>,
    pub tables: Arc<Mutex<Tables>>,
    pub staged: Staged,
}

pub struct Ctx {
    limits: StoreLimits,
    call: Option<Call>,
}

impl Ctx {
    fn call(&mut self) -> &mut Call {
        self.call
            .as_mut()
            .expect("an import is only called inside react")
    }
}

fn subject(s: wit::Subject) -> Subject {
    match s {
        wit::Subject::Global => Subject::Global,
        wit::Subject::Process(id) => Subject::Process(id),
        wit::Subject::Session(id) => Subject::Session(id),
        wit::Subject::Worker(id) => Subject::Worker(id),
        wit::Subject::WorkingSet(id) => Subject::WorkingSet(id),
    }
}

pub fn wit_subject(s: &Subject) -> wit::Subject {
    match s {
        Subject::Global => wit::Subject::Global,
        Subject::Process(id) => wit::Subject::Process(id.clone()),
        Subject::Session(id) => wit::Subject::Session(id.clone()),
        Subject::Worker(id) => wit::Subject::Worker(id.clone()),
        Subject::WorkingSet(id) => wit::Subject::WorkingSet(id.clone()),
    }
}

fn value(v: &tables::Value) -> wit::Value {
    match v {
        tables::Value::Boolean(b) => wit::Value::Boolean(*b),
        tables::Value::Int(i) => wit::Value::Int(*i),
        tables::Value::Float(f) => wit::Value::Float(*f),
        tables::Value::Text(t) => wit::Value::Text(t.clone()),
    }
}

fn own_value(v: wit::Value) -> tables::Value {
    match v {
        wit::Value::Boolean(b) => tables::Value::Boolean(b),
        wit::Value::Int(i) => tables::Value::Int(i),
        wit::Value::Float(f) => tables::Value::Float(f),
        wit::Value::Text(t) => tables::Value::Text(t),
    }
}

fn error(r: Refusal) -> wit::ErrorCode {
    match r {
        Refusal::NotSupported => wit::ErrorCode::NotSupported,
        Refusal::InvalidArgument => wit::ErrorCode::InvalidArgument,
        Refusal::LimitExceeded => wit::ErrorCode::LimitExceeded,
        Refusal::Other => wit::ErrorCode::Other(None),
    }
}

pub fn tier_bit(t: wit::Tier) -> TierSet {
    match t {
        wit::Tier::Device => 1,
        wit::Tier::Host => 2,
        wit::Tier::Disk => 4,
    }
}

fn tier_set(tiers: Vec<wit::Tier>) -> TierSet {
    tiers.into_iter().fold(0, |set, t| set | tier_bit(t))
}

fn tier_list(set: TierSet) -> Vec<wit::Tier> {
    [wit::Tier::Device, wit::Tier::Host, wit::Tier::Disk]
        .into_iter()
        .filter(|t| set & tier_bit(*t) != 0)
        .collect()
}

fn prefix(p: wit::Prefix) -> Prefix {
    (p.working_set, p.tokens)
}

fn wit_prefix(p: &Prefix) -> wit::Prefix {
    wit::Prefix {
        working_set: p.0.clone(),
        tokens: p.1,
    }
}

/// Whether every worker a row names is one the host knows.
fn known_workers(snapshot: &Snapshot, workers: &[String]) -> bool {
    workers.iter().all(|w| snapshot.has_worker(w))
}

/// A column's seven functions, over one field of the tables. `live` says
/// whether a key's subject still exists (a write to one that does not is
/// ignored); `valid` whether a value can be taken.
macro_rules! column {
    (
        $trait:path, $field:ident,
        key: $wkey:ty => |$k:ident| $key:expr, back: |$bk:ident| $back:expr,
        live: |$snap:ident, $lk:ident| $live:expr,
        value: $wval:ty => |$v:ident| $val:expr, back: |$bv:ident| $vback:expr,
        valid: |$vsnap:ident, $vv:ident| $valid:expr
    ) => {
        impl $trait for Ctx {
            fn get(&mut self, key: $wkey) -> Option<$wval> {
                let call = self.call();
                let key = {
                    let $k = key;
                    $key
                };
                let tables = call.tables.lock().unwrap();
                call.staged
                    .$field
                    .get(&tables.$field, &key)
                    .map(|$bv| $vback)
            }

            fn set(&mut self, key: $wkey, value: $wval) -> Result<(), wit::ErrorCode> {
                self.set_list(vec![(key, value)])
            }

            fn set_list(&mut self, entries: Vec<($wkey, $wval)>) -> Result<(), wit::ErrorCode> {
                let call = self.call();
                let mut rows = Vec::with_capacity(entries.len());
                for (key, value) in entries {
                    let key = {
                        let $k = key;
                        $key
                    };
                    let value = {
                        let $v = value;
                        $val
                    };
                    // A row naming something that is gone (its subject, or a
                    // worker that left) is ignored, as a stale id is.
                    let ok = {
                        let ($vsnap, $vv) = (&*call.snapshot, &value);
                        $valid
                    };
                    let ($snap, $lk) = (&*call.snapshot, &key);
                    if ok && $live {
                        rows.push((key, value));
                    }
                }
                let committed = call.tables.lock().unwrap();
                if call.staged.$field.len(&committed.$field) + rows.len() > MAX_ROWS {
                    return Err(wit::ErrorCode::LimitExceeded);
                }
                drop(committed);
                for (key, value) in rows {
                    call.staged.$field.set(key, value);
                }
                Ok(())
            }

            fn delete(&mut self, key: $wkey) {
                let key = {
                    let $k = key;
                    $key
                };
                self.call().staged.$field.delete(key);
            }

            fn set_default(&mut self, value: $wval) -> Result<(), wit::ErrorCode> {
                let call = self.call();
                let value = {
                    let $v = value;
                    $val
                };
                {
                    let ($vsnap, $vv) = (&*call.snapshot, &value);
                    if !$valid {
                        return Err(wit::ErrorCode::InvalidArgument);
                    }
                }
                call.staged.$field.set_default(value);
                Ok(())
            }

            fn clear(&mut self) {
                self.call().staged.$field.clear();
            }

            fn get_refused(&mut self) -> Vec<($wkey, wit::ErrorCode)> {
                let call = self.call();
                let tables = call.tables.lock().unwrap();
                tables
                    .$field
                    .refused
                    .iter()
                    .map(|($bk, why)| ($back, error(*why)))
                    .collect()
            }
        }
    };
}

column!(pie::policy::schedule_priority::Host, schedule_priority,
    key: String => |k| k, back: |k| k.clone(),
    live: |s, k| s.live_process(k),
    value: i64 => |v| v, back: |v| v,
    valid: |_s, _v| true);

column!(pie::policy::schedule_hold::Host, schedule_hold,
    key: String => |k| k, back: |k| k.clone(),
    live: |s, k| s.live_process(k),
    value: bool => |v| v, back: |v| v,
    valid: |_s, _v| true);

column!(pie::policy::retention_priority::Host, retention_priority,
    key: wit::Prefix => |k| prefix(k), back: |k| wit_prefix(k),
    live: |s, k| s.has_working_set(&k.0),
    value: i64 => |v| v, back: |v| v,
    valid: |_s, _v| true);

column!(pie::policy::retention_tiers::Host, retention_tiers,
    key: wit::Prefix => |k| prefix(k), back: |k| wit_prefix(k),
    live: |s, k| s.has_working_set(&k.0),
    value: Vec<wit::Tier> => |v| tier_set(v), back: |v| tier_list(v),
    valid: |_s, _v| true);

column!(pie::policy::placement_workers::Host, placement_workers,
    key: String => |k| k, back: |k| k.clone(),
    live: |s, k| s.live_process(k),
    value: Vec<String> => |v| v, back: |v| v,
    valid: |s, v| known_workers(s, v));

column!(pie::policy::placement_helpers::Host, placement_helpers,
    key: String => |k| k, back: |k| k.clone(),
    live: |s, k| s.live_process(k),
    value: Vec<String> => |v| v, back: |v| v,
    valid: |s, v| known_workers(s, v));

column!(pie::policy::replication_workers::Host, replication_workers,
    key: wit::Prefix => |k| prefix(k), back: |k| wit_prefix(k),
    live: |s, k| s.has_working_set(&k.0),
    value: Vec<String> => |v| v, back: |v| v,
    valid: |s, v| known_workers(s, v));

impl pie::policy::types::Host for Ctx {}

/// A share grant as the column keeps it: its tenants sorted, once each.
/// `None` where a name is empty (`invalid-argument`).
fn grant(group: &str, tenants: Vec<String>) -> Option<Vec<String>> {
    if group.is_empty() || tenants.iter().any(String::is_empty) {
        return None;
    }
    let mut tenants = tenants;
    tenants.sort_unstable();
    tenants.dedup();
    Some(tenants)
}

/// pie's extension column. Written out rather than by `column!`: a group
/// has no lifetime (a row is never stale), and an empty name is refused at
/// the write rather than passed over.
impl pie::policy::share_groups::Host for Ctx {
    fn get(&mut self, group: String) -> Option<Vec<String>> {
        let call = self.call();
        let tables = call.tables.lock().unwrap();
        call.staged.share_groups.get(&tables.share_groups, &group)
    }

    fn set(&mut self, group: String, value: Vec<String>) -> Result<(), wit::ErrorCode> {
        self.set_list(vec![(group, value)])
    }

    fn set_list(&mut self, entries: Vec<(String, Vec<String>)>) -> Result<(), wit::ErrorCode> {
        let call = self.call();
        let rows: Vec<(String, Vec<String>)> = entries
            .into_iter()
            .map(|(group, tenants)| Some((group.clone(), grant(&group, tenants)?)))
            .collect::<Option<_>>()
            .ok_or(wit::ErrorCode::InvalidArgument)?;
        let committed = call.tables.lock().unwrap();
        if call.staged.share_groups.len(&committed.share_groups) + rows.len() > MAX_ROWS {
            return Err(wit::ErrorCode::LimitExceeded);
        }
        drop(committed);
        for (group, tenants) in rows {
            call.staged.share_groups.set(group, tenants);
        }
        Ok(())
    }

    fn delete(&mut self, group: String) {
        self.call().staged.share_groups.delete(group);
    }

    fn set_default(&mut self, value: Vec<String>) -> Result<(), wit::ErrorCode> {
        let tenants = grant("default", value).ok_or(wit::ErrorCode::InvalidArgument)?;
        self.call().staged.share_groups.set_default(tenants);
        Ok(())
    }

    fn clear(&mut self) {
        self.call().staged.share_groups.clear();
    }

    fn get_refused(&mut self) -> Vec<(String, wit::ErrorCode)> {
        Vec::new()
    }
}

fn from_wit_budget_scope(s: pie::policy::memory_budgets::BudgetScope) -> tables::BudgetScope {
    match s {
        pie::policy::memory_budgets::BudgetScope::All => tables::BudgetScope::All,
        pie::policy::memory_budgets::BudgetScope::Shard(id) => tables::BudgetScope::Shard(id),
        pie::policy::memory_budgets::BudgetScope::Node(name) => tables::BudgetScope::Node(name),
    }
}

fn to_wit_budget_scope(s: &tables::BudgetScope) -> pie::policy::memory_budgets::BudgetScope {
    match s {
        tables::BudgetScope::All => pie::policy::memory_budgets::BudgetScope::All,
        tables::BudgetScope::Shard(id) => pie::policy::memory_budgets::BudgetScope::Shard(*id),
        tables::BudgetScope::Node(name) => {
            pie::policy::memory_budgets::BudgetScope::Node(name.clone())
        }
    }
}

fn from_wit_budget_target(
    t: pie::policy::memory_budgets::BudgetTarget,
) -> Option<tables::BudgetTarget> {
    if t.worker.trim().is_empty() {
        return None;
    }
    Some(tables::BudgetTarget {
        worker: t.worker,
        scope: from_wit_budget_scope(t.scope),
    })
}

fn to_wit_budget_target(t: &tables::BudgetTarget) -> pie::policy::memory_budgets::BudgetTarget {
    pie::policy::memory_budgets::BudgetTarget {
        worker: t.worker.clone(),
        scope: to_wit_budget_scope(&t.scope),
    }
}

fn from_wit_budget_directive(
    d: pie::policy::memory_budgets::BudgetDirective,
) -> Option<tables::BudgetDirective> {
    if !d.yield_ratio.is_finite() || !(0.0..=1.0).contains(&d.yield_ratio) {
        return None;
    }
    Some(tables::BudgetDirective {
        device_bytes: d.device_bytes,
        yield_ratio: d.yield_ratio,
        lease_ms: d.lease_ms,
    })
}

fn to_wit_budget_directive(
    d: tables::BudgetDirective,
) -> pie::policy::memory_budgets::BudgetDirective {
    pie::policy::memory_budgets::BudgetDirective {
        device_bytes: d.device_bytes,
        yield_ratio: d.yield_ratio,
        lease_ms: d.lease_ms,
    }
}

impl pie::policy::memory_budgets::Host for Ctx {
    fn get(
        &mut self,
        target: pie::policy::memory_budgets::BudgetTarget,
    ) -> Option<pie::policy::memory_budgets::BudgetDirective> {
        let target = from_wit_budget_target(target)?;
        let call = self.call();
        let tables = call.tables.lock().unwrap();
        call.staged
            .memory_budgets
            .get(&tables.memory_budgets, &target)
            .map(to_wit_budget_directive)
    }

    fn set(
        &mut self,
        target: pie::policy::memory_budgets::BudgetTarget,
        value: pie::policy::memory_budgets::BudgetDirective,
    ) -> Result<(), wit::ErrorCode> {
        self.set_list(vec![(target, value)])
    }

    fn set_list(
        &mut self,
        entries: Vec<(
            pie::policy::memory_budgets::BudgetTarget,
            pie::policy::memory_budgets::BudgetDirective,
        )>,
    ) -> Result<(), wit::ErrorCode> {
        let call = self.call();
        let rows: Vec<(tables::BudgetTarget, tables::BudgetDirective)> = entries
            .into_iter()
            .map(|(t, d)| Some((from_wit_budget_target(t)?, from_wit_budget_directive(d)?)))
            .collect::<Option<_>>()
            .ok_or(wit::ErrorCode::InvalidArgument)?;
        let committed = call.tables.lock().unwrap();
        if call.staged.memory_budgets.len(&committed.memory_budgets) + rows.len() > MAX_ROWS {
            return Err(wit::ErrorCode::LimitExceeded);
        }
        drop(committed);
        for (target, directive) in rows {
            call.staged.memory_budgets.set(target, directive);
        }
        Ok(())
    }

    fn delete(&mut self, target: pie::policy::memory_budgets::BudgetTarget) {
        if let Some(target) = from_wit_budget_target(target) {
            self.call().staged.memory_budgets.delete(target);
        }
    }

    fn set_default(
        &mut self,
        value: pie::policy::memory_budgets::BudgetDirective,
    ) -> Result<(), wit::ErrorCode> {
        let directive = from_wit_budget_directive(value).ok_or(wit::ErrorCode::InvalidArgument)?;
        self.call().staged.memory_budgets.set_default(directive);
        Ok(())
    }

    fn clear(&mut self) {
        self.call().staged.memory_budgets.clear();
    }

    fn get_refused(&mut self) -> Vec<(pie::policy::memory_budgets::BudgetTarget, wit::ErrorCode)> {
        let call = self.call();
        let tables = call.tables.lock().unwrap();
        tables
            .memory_budgets
            .refused
            .iter()
            .map(|(k, r)| (to_wit_budget_target(k), error(*r)))
            .collect()
    }
}

impl snap::Host for Ctx {
    fn get_processes(&mut self) -> Vec<snap::Process> {
        self.call().snapshot.processes().clone()
    }

    fn get_workers(&mut self) -> Vec<snap::Worker> {
        self.call().snapshot.workers().clone()
    }

    fn get_working_sets(&mut self) -> Vec<snap::WorkingSet> {
        self.call().snapshot.working_sets().clone()
    }

    fn get_process(&mut self, id: String) -> Option<snap::Process> {
        self.call().snapshot.process(&id)
    }

    fn get_worker(&mut self, id: String) -> Option<snap::Worker> {
        self.call().snapshot.worker(&id)
    }

    fn get_working_set(&mut self, id: String) -> Option<snap::WorkingSet> {
        self.call().snapshot.working_set(&id)
    }

    fn get_attr(&mut self, of: wit::Subject, name: String) -> Option<wit::Value> {
        self.call().snapshot.attr(&subject(of), &name).map(value)
    }
}

impl pie::policy::hints::Host for Ctx {
    fn get(&mut self, of: wit::Subject, name: String) -> Option<wit::Value> {
        self.call().snapshot.hint(&subject(of), &name).map(value)
    }
}

impl pie::policy::notes::Host for Ctx {
    fn get(&mut self, of: wit::Subject, writer: String, name: String) -> Option<wit::Value> {
        let call = self.call();
        let of = subject(of);
        if writer == call.policy {
            // Its own writes of this call come first.
            if let Some((_, _, staged)) = call
                .staged
                .notes
                .iter()
                .rev()
                .find(|(s, n, _)| *s == of && *n == name)
            {
                return staged.as_ref().map(value);
            }
        }
        let tables = call.tables.lock().unwrap();
        tables.notes.get(&of)?.get(&(writer, name)).map(value)
    }

    fn set(
        &mut self,
        of: wit::Subject,
        name: String,
        val: wit::Value,
    ) -> Result<(), wit::ErrorCode> {
        let call = self.call();
        if call.staged.notes.len() >= MAX_ROWS {
            return Err(wit::ErrorCode::LimitExceeded);
        }
        call.staged
            .notes
            .push((subject(of), name, Some(own_value(val))));
        Ok(())
    }

    fn delete(&mut self, of: wit::Subject, name: String) {
        self.call().staged.notes.push((subject(of), name, None));
    }
}

impl pie::policy::alarm::Host for Ctx {
    fn set(&mut self, when: u64) {
        self.call().staged.alarm = Some(when);
    }
}

impl pie::policy::terminate::Host for Ctx {
    fn terminate(&mut self, process: String, reason: String) -> Result<(), wit::ErrorCode> {
        let call = self.call();
        if call.snapshot.live_process(&process) {
            call.staged.terminate.push((process, reason));
        }
        Ok(())
    }
}

/// Apple's platforms other than macOS (iOS, visionOS, tvOS, watchOS) give an
/// app no executable memory: a component there runs as Pulley bytecode, with
/// memories allocated on demand. Every wasm engine of the process is
/// configured by this one.
///
/// # Errors
/// Where Pulley is not compiled in.
#[cfg(all(target_vendor = "apple", not(target_os = "macos")))]
pub fn interpret_where_no_jit(config: &mut wasmtime::Config) -> Result<(), String> {
    config
        .target("pulley64")
        .map_err(|error| format!("pulley64 is compiled in where an app may not JIT: {error:#}"))?;
    config.signals_based_traps(false);
    config.memory_reservation(0);
    config.memory_guard_size(0);
    config.memory_init_cow(false);
    Ok(())
}

/// The wasm engine every policy shares, and the thread that ticks its
/// epoch every millisecond: a deadline costs a policy nothing until it is
/// passed.
pub fn engine() -> &'static Engine {
    static ENGINE: OnceLock<Engine> = OnceLock::new();
    ENGINE.get_or_init(|| {
        let mut config = wasmtime::Config::new();
        config.wasm_component_model(true);
        config.epoch_interruption(true);
        #[cfg(all(target_vendor = "apple", not(target_os = "macos")))]
        interpret_where_no_jit(&mut config).expect("a wasm engine");
        let engine = Engine::new(&config).expect("a wasm engine");
        let ticker = engine.clone();
        std::thread::Builder::new()
            .name("plex-epoch".into())
            .spawn(move || {
                loop {
                    std::thread::sleep(Duration::from_millis(1));
                    ticker.increment_epoch();
                }
            })
            .expect("spawn the epoch ticker");
        engine
    })
}

#[derive(Debug)]
pub enum Fault {
    /// The call ran past its deadline.
    Deadline,
    Trap(String),
}

pub struct Program {
    pub name: String,
    /// The interfaces it imports, without their versions.
    pub imports: Vec<String>,
    pre: AllPre<Ctx>,
    live: Option<(Store<Ctx>, All)>,
    /// When it asked to be called again.
    pub alarm: Option<u64>,
    /// Calls that failed in a row.
    pub failures: u32,
    /// Not yet called since it was loaded.
    pub fresh: bool,
}

impl Program {
    /// `wasm` is a component, or a core module carrying its component type,
    /// as a PLEX policy is built: it is made that component here, encoded
    /// and compiled once a process for the same bytes.
    pub fn load(name: &str, wasm: &[u8]) -> Result<Program, String> {
        static COMPILED: OnceLock<Mutex<HashMap<Vec<u8>, Component>>> = OnceLock::new();
        let engine = engine();
        let compiled = COMPILED.get_or_init(Mutex::default);
        let held = compiled
            .lock()
            .expect("the compiled policy table poisoned")
            .get(wasm)
            .cloned();
        let component = match held {
            Some(component) => component,
            None => {
                let encoded;
                let bytes = if is_core_module(wasm) {
                    encoded = wit_component::ComponentEncoder::default()
                        .module(wasm)
                        .and_then(|encoder| encoder.validate(true).encode())
                        .map_err(|e| format!("not a PLEX component: {e:#}"))?;
                    &encoded[..]
                } else {
                    wasm
                };
                let component =
                    Component::new(engine, bytes).map_err(|e| format!("not a component: {e:#}"))?;
                compiled
                    .lock()
                    .expect("the compiled policy table poisoned")
                    .insert(wasm.to_vec(), component.clone());
                component
            }
        };
        let mut imports = Vec::new();
        for (import, _) in component.component_type().imports(engine) {
            let bare = import.split('@').next().unwrap_or(import).to_string();
            if !bare.starts_with("pie:policy/") {
                return Err(format!(
                    "imports {import}: a policy imports only plex interfaces"
                ));
            }
            imports.push(bare);
        }
        let mut linker: Linker<Ctx> = Linker::new(engine);
        All::add_to_linker::<_, HasSelf<_>>(&mut linker, |ctx| ctx)
            .map_err(|e| format!("{e:#}"))?;
        let pre = linker
            .instantiate_pre(&component)
            .map_err(|e| format!("does not link: {e:#}"))?;
        let pre = AllPre::new(pre).map_err(|e| format!("exports no policy: {e:#}"))?;
        Ok(Program {
            name: name.to_string(),
            imports,
            pre,
            live: None,
            alarm: None,
            failures: 0,
            fresh: true,
        })
    }

    pub fn writes(&self, column: &str) -> bool {
        self.imports.iter().any(|i| i == column)
    }

    fn instance(&mut self, deadline_ms: u64) -> Result<&mut (Store<Ctx>, All), Fault> {
        if self.live.is_none() {
            let ctx = Ctx {
                limits: StoreLimitsBuilder::new().memory_size(MEMORY_BYTES).build(),
                call: None,
            };
            let mut store = Store::new(engine(), ctx);
            store.limiter(|ctx| &mut ctx.limits);
            store.set_epoch_deadline(deadline_ms.max(1));
            let instance = self.pre.instantiate(&mut store).map_err(fault)?;
            self.live = Some((store, instance));
        }
        Ok(self.live.as_mut().unwrap())
    }

    /// One call. Its writes come back staged; on a fault they are dropped
    /// with the instance, and a fresh one takes the next call.
    pub fn react(
        &mut self,
        call: Call,
        events: &[wit::Event],
        now: u64,
        deadline_ms: u64,
    ) -> Result<Staged, Fault> {
        let (store, instance) = self.instance(deadline_ms)?;
        store.data_mut().call = Some(call);
        store.set_epoch_deadline(deadline_ms.max(1));
        let result = instance
            .pie_policy_policy()
            .call_react(&mut *store, events, now);
        let call = store.data_mut().call.take();
        match result {
            Ok(()) => Ok(call.map(|c| c.staged).unwrap_or_default()),
            Err(e) => {
                self.live = None;
                Err(fault(e))
            }
        }
    }

    /// Drops the instance: the next call starts without its memory.
    pub fn reset(&mut self) {
        self.live = None;
    }
}

fn fault(e: wasmtime::Error) -> Fault {
    match e.downcast_ref::<Trap>() {
        Some(Trap::Interrupt) => Fault::Deadline,
        _ => Fault::Trap(format!("{e:#}")),
    }
}

/// Whether `wasm` is a core module (version 1), not a component.
fn is_core_module(wasm: &[u8]) -> bool {
    wasm.starts_with(b"\0asm\x01\0\0\0")
}
