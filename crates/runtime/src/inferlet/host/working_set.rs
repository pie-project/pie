//! The inferlet's working set: the KV working set and, where the model keeps
//! one, the recurrent one.

use std::sync::{Arc, Mutex};

use anyhow::Result;
use wasmtime::component::Resource;
use wasmtime_wasi::WasiView;

use crate::inferlet::ProcessCtx;
use crate::inferlet::host::pie;
use crate::inferlet::host::pipeline::Pipeline;
use crate::store::kv::working_set::KvWorkingSet;
use crate::store::registry as store_registry;
use crate::store::rs::RsGeometry;
use crate::store::rs::working_set::RsWorkingSet;

#[derive(Clone, Debug)]
/// Where a working set's rows end. What it folded is not here, nor whether
/// that is known: both are its KV working set's, one length the recurrent
/// state follows.
pub struct Cursor {
    pub tail: Option<u32>,
    pub reserved: u32,
    /// One past the highest slot a fire is known to have written: a mark
    /// that only rises, since a lane that rewinds leaves the rows it wrote
    /// further on in its buffer, where a mask may still admit them.
    pub written: u32,
    /// One past the slots the set holds written without a gap, by its own
    /// fires or in the prefix it shares: what a fire staged now may read
    /// ([`engine::KvDelta::readable`]). A page holds what its last owner
    /// left until the set writes it, so unlike [`Self::written`] it never
    /// counts what the set only reserved. Rows the host places count from
    /// their fire's submission (and stop counting if it fails); rows the
    /// device places, from where their fire reported they ended.
    pub readable: u32,
    /// A fire whose rows the device placed settled with no end told: what
    /// it wrote is known to its engine alone, which from then on holds the
    /// set's lanes to what the set wrote ([`engine::extent`]).
    pub untold: bool,
    /// The fires staged on the set whose rows land where the device says,
    /// and which have not settled: where they land is not known until they
    /// do. A fork shares them, as it does the rows they write.
    pub staged: Vec<Arc<StagedRows>>,
    /// M-RoPE spans `(start_slot, end_slot, lag)`, `lag = token_count - position_span`.
    pub spans: Vec<(u32, u32, u32)>,
    /// The run-ahead fires on the set whose rows the program has not
    /// accepted yet, oldest first: a fold never passes their first row, so
    /// a stop can take them back ([`Cursor::accepted`]).
    pub unaccepted: std::collections::VecDeque<Unaccepted>,
    /// The run-ahead bound accepted the rows below this the program had not
    /// read: they fold, and a retract never reaches them.
    pub bound_accepted: u32,
}

/// One run-ahead fire's rows on a set, `start..end`, not yet accepted: the
/// program accepts them as it takes each of `reads`, the outputs the fire
/// publishes to the host.
#[derive(Clone, Debug)]
pub struct Unaccepted {
    pub start: u32,
    pub end: u32,
    pub reads: Vec<HostRead>,
}

/// The `index`th cell a ring the host reads holds (counted from its first):
/// taken once the host has taken more than `index` of its cells.
#[derive(Clone)]
pub struct HostRead {
    pub cell: std::sync::Weak<Mutex<crate::pipeline::channel::ChannelCell>>,
    pub index: u64,
}

impl std::fmt::Debug for HostRead {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HostRead")
            .field("index", &self.index)
            .finish_non_exhaustive()
    }
}

impl HostRead {
    /// Whether it is `cell`'s value `index`, or one before it.
    pub(crate) fn of(
        &self,
        cell: &Arc<Mutex<crate::pipeline::channel::ChannelCell>>,
        index: u64,
    ) -> bool {
        self.index <= index && std::ptr::eq(self.cell.as_ptr(), Arc::as_ptr(cell))
    }

    /// The host has taken the cell, or its ring is gone (nothing will).
    fn taken(&self) -> bool {
        self.cell
            .upgrade()
            .is_none_or(|cell| cell.lock().unwrap().taken() > self.index)
    }
}

impl Unaccepted {
    fn accepted(&self) -> bool {
        self.reads.iter().all(HostRead::taken)
    }
}

/// The rows of one fire on a working set that land where the device says,
/// from its staging until it settles.
#[derive(Debug)]
pub struct StagedRows {
    rows: u32,
    settled: std::sync::OnceLock<Option<u32>>,
}

impl StagedRows {
    #[must_use]
    pub fn new(rows: u32) -> Arc<StagedRows> {
        Arc::new(StagedRows {
            rows,
            settled: std::sync::OnceLock::new(),
        })
    }

    /// The fire settled: its rows ended at `end`, one past the last slot
    /// they landed at, as its engine reported; `None` where none was
    /// reported (a fire that failed, or never ran).
    pub fn settle(&self, end: Option<u32>) {
        let _ = self.settled.set(end);
    }
}

impl Cursor {
    /// `fire` is staged on the set, its rows to land where the device says.
    pub fn stage(&mut self, fire: Arc<StagedRows>) {
        let (written, _) = self.standing();
        self.written = written;
        self.readable = self.readable();
        self.untold |= self
            .staged
            .iter()
            .any(|fire| matches!(fire.settled.get(), Some(None)));
        self.staged.retain(|fire| fire.settled.get().is_none());
        self.staged.push(fire);
    }

    /// The written end as far as settled fires tell it, and the rows of
    /// the fires still to settle. A fire that settled with no end reported
    /// wrote inside what the set reserved, as every such fire does.
    pub fn standing(&self) -> (u32, u32) {
        let (mut written, mut staged) = (self.written, 0u32);
        for fire in &self.staged {
            match fire.settled.get() {
                Some(end) => written = written.max(end.unwrap_or(self.reserved)),
                None => staged = staged.saturating_add(fire.rows),
            }
        }
        (written, staged)
    }

    /// The written end a fire staged now may read: [`Self::readable`] as
    /// far as the device-placed fires that settled reported it. A fire that
    /// reported no end moves it nowhere.
    pub fn readable(&self) -> u32 {
        self.staged
            .iter()
            .filter_map(|fire| fire.settled.get().copied().flatten())
            .fold(self.readable, u32::max)
    }

    /// Whether the host knows the set's written end: no device-placed fire
    /// is still to settle on it, and every one that settled told its end.
    pub fn readable_known(&self) -> bool {
        !self.untold
            && self
                .staged
                .iter()
                .all(|fire| fire.settled.get().is_some_and(Option::is_some))
    }

    /// The host placed rows ending at `end` on the set, in a fire just
    /// submitted.
    pub fn wrote(&mut self, end: u32) {
        self.readable = self.readable.max(end);
    }

    /// A fire that wrote from `start` failed: its rows may never have
    /// landed, so nothing from there on counts as written.
    pub fn unwrote(&mut self, start: u32) {
        self.readable = self.readable.min(start);
    }

    /// No more than this many rows stand unfolded in the set's buffer when
    /// a fire staged now runs, its recurrent state folded through `frozen`:
    /// those written past `frozen` by fires that settled, and every row of
    /// the fires still to settle ([`engine::fire::rung_holds`], device
    /// geometry).
    pub fn unfolded(&self, frozen: u32) -> u32 {
        let (written, staged) = self.standing();
        written.saturating_sub(frozen).saturating_add(staged)
    }

    /// The written end a snapshot states: what the set reserved while a
    /// fire is still to settle.
    #[cfg(not(target_arch = "wasm32"))]
    pub fn written_end(&self) -> u32 {
        match self.standing() {
            (written, 0) => written,
            _ => self.reserved.max(self.written),
        }
    }

    /// Where the rows the program has accepted end on a set written to
    /// `end`: the first row of the oldest run-ahead fire whose outputs it
    /// has not taken, else `end`. No more than `bound` fires stand
    /// unaccepted: past it the oldest are accepted unread, and
    /// [`Self::bound_accepted`] marks them.
    pub fn accepted(&mut self, end: u32, bound: usize) -> u32 {
        while self.unaccepted.front().is_some_and(Unaccepted::accepted) {
            self.unaccepted.pop_front();
        }
        while self.unaccepted.len() > bound {
            if let Some(fire) = self.unaccepted.pop_front() {
                self.bound_accepted = self.bound_accepted.max(fire.end);
            }
        }
        self.unaccepted
            .front()
            .map_or(end, |fire| fire.start.min(end))
    }

    /// The program accepted every row the set holds: it placed the tokens
    /// that follow them.
    pub fn accept_all(&mut self) {
        self.unaccepted.clear();
    }

    /// A run-ahead fire wrote `start..end`, accepted as `reads` are taken.
    pub fn run_ahead(&mut self, start: u32, end: u32, reads: Vec<HostRead>) {
        if start < end {
            self.unaccepted.push_back(Unaccepted { start, end, reads });
        }
    }

    /// The rows from `cut` on are taken back: no fire stands unaccepted
    /// past it. `Err` where the bound accepted rows past `cut`.
    pub fn take_back(&mut self, cut: u32) -> Result<(), String> {
        if cut < self.bound_accepted {
            return Err(format!(
                "the run-ahead bound accepted the rows below {} unread, past the cut at {cut}",
                self.bound_accepted
            ));
        }
        self.unaccepted.retain(|fire| fire.start < cut);
        if let Some(last) = self.unaccepted.back_mut() {
            last.end = last.end.min(cut);
        }
        Ok(())
    }

    /// The last write wins from `start` on.
    pub fn rewrite(&mut self, start: u32, spans: impl IntoIterator<Item = (u32, u32, u32)>) {
        self.spans.retain(|&(from, _, _)| from < start);
        self.spans.extend(spans);
    }
}

/// The summed lags of spans ending at or before `slot`: its position is `slot - lag`.
pub fn lag(spans: &[(u32, u32, u32)], slot: u32) -> u32 {
    spans
        .iter()
        .filter(|&&(_, end, _)| end <= slot)
        .map(|&(_, _, lag)| lag)
        .sum()
}

impl Default for Cursor {
    fn default() -> Self {
        Cursor {
            tail: Some(0),
            reserved: 0,
            written: 0,
            readable: 0,
            untold: false,
            staged: Vec::new(),
            spans: Vec::new(),
            unaccepted: std::collections::VecDeque::new(),
            bound_accepted: 0,
        }
    }
}

pub struct WorkingSet {
    pub kv: u32,
    pub rs: Option<u32>,
    pub cursor: Arc<Mutex<Cursor>>,
}

impl WorkingSet {
    pub fn cursor(&self) -> Cursor {
        self.cursor.lock().unwrap().clone()
    }
}

fn new_kv(ctx: &mut ProcessCtx) -> Result<u32> {
    let engine = crate::planner::engine_of(ctx.id());
    let stores = store_registry::get(0, engine);
    let id =
        store_registry::with_kv_lock(&stores.kv, "host-working-set", |kv| kv.create_working_set());
    let ws = KvWorkingSet::new(0, engine, id, stores.kv_page_size).adapted(ctx.adapter);
    ctx.register_kv_working_set(&ws);
    Ok(ctx.ctx().table.push(ws)?.rep())
}

fn new_rs(ctx: &mut ProcessCtx) -> Result<u32> {
    let caps = crate::model::model().rs_caps();
    let geom = RsGeometry {
        state_size: caps.state_size,
        buffer_page_tokens: caps.buffer_page_size,
    };
    let engine = crate::planner::engine_of(ctx.id());
    let stores = store_registry::get(0, engine);
    let id = stores.rs.lock().unwrap().create_working_set(geom);
    let ws = RsWorkingSet::new(0, engine, id, geom);
    ctx.register_rs_working_set(&ws);
    Ok(ctx.ctx().table.push(ws)?.rep())
}

/// A working set made for `ctx` where it runs: what a handle no process has
/// touched yet becomes when one binds it.
pub(crate) fn materialize(ctx: &mut ProcessCtx) -> Result<u32> {
    let kv = new_kv(ctx)?;
    let rs = if crate::model::model().rs_caps().has_state() {
        Some(new_rs(ctx)?)
    } else {
        None
    };
    Ok(ctx
        .ctx()
        .table
        .push(WorkingSet {
            kv,
            rs,
            cursor: Arc::new(Mutex::new(Cursor::default())),
        })?
        .rep())
}

/// `ctx` takes a working set made elsewhere, as if it had made it.
pub(crate) fn adopt(
    ctx: &mut ProcessCtx,
    kv: KvWorkingSet,
    rs: Option<RsWorkingSet>,
    cursor: Cursor,
) -> Result<u32> {
    ctx.register_kv_working_set(&kv);
    let kv = ctx.ctx().table.push(kv)?.rep();
    let rs = match rs {
        Some(rs) => {
            ctx.register_rs_working_set(&rs);
            Some(ctx.ctx().table.push(rs)?.rep())
        }
        None => None,
    };
    Ok(ctx
        .ctx()
        .table
        .push(WorkingSet {
            kv,
            rs,
            cursor: Arc::new(Mutex::new(cursor)),
        })?
        .rep())
}

pub(crate) fn kv_of(ctx: &mut ProcessCtx, rep: u32) -> Result<KvWorkingSet> {
    let res: Resource<KvWorkingSet> = Resource::new_borrow(rep);
    Ok(ctx.ctx().table.get(&res)?.clone())
}

impl pie::inferlet::working_set::Host for ProcessCtx {}

impl pie::inferlet::working_set::HostWorkingSet for ProcessCtx {
    async fn new(&mut self) -> Result<Resource<WorkingSet>> {
        crate::inferlet::process::gate::residency_gate(self).await?;
        Ok(Resource::new_own(materialize(self)?))
    }

    async fn reserve(
        &mut self,
        this: Resource<WorkingSet>,
        end: u32,
    ) -> Result<Result<(), String>> {
        crate::inferlet::process::ensure_bind_admitted(self).await;
        crate::inferlet::process::gate::residency_gate(self).await?;
        let (kv_rep, cursor) = {
            let ws = self.ctx().table.get(&this)?;
            (ws.kv, ws.cursor.clone())
        };
        let kv = kv_of(self, kv_rep)?;
        if let Err(error) = grow_pages(&kv, end) {
            return Ok(Err(error));
        }
        let mut cursor = cursor.lock().unwrap();
        cursor.reserved = cursor.reserved.max(end);
        Ok(Ok(()))
    }

    async fn folded(&mut self, this: Resource<WorkingSet>) -> Result<u32> {
        let kv_rep = self.ctx().table.get(&this)?.kv;
        let kv = kv_of(self, kv_rep)?;
        let stores = store_registry::get(kv.model, kv.engine);
        let folded =
            store_registry::with_kv_lock(&stores.kv, "host-working-set", |s| s.folded(kv.id))?;
        Ok(u32::try_from(folded).unwrap_or(u32::MAX))
    }

    async fn fork(
        &mut self,
        this: Resource<WorkingSet>,
        on: Resource<Pipeline>,
    ) -> Result<Result<Resource<WorkingSet>, String>> {
        crate::inferlet::process::gate::residency_gate(self).await?;
        let (scope, failure, fires) = {
            let pipeline = self.ctx().table.get(&on)?;
            (
                pipeline.scope.clone(),
                pipeline.failure.clone(),
                pipeline.fires.clone(),
            )
        };
        if scope.is_closed() {
            return Ok(Err("pipeline is closed".to_string()));
        }
        let (kv_rep, rs_rep) = {
            let ws = self.ctx().table.get(&this)?;
            (ws.kv, ws.rs)
        };
        let kv = kv_of(self, kv_rep)?;
        let rs = match rs_rep {
            Some(rep) => {
                let res: Resource<RsWorkingSet> = Resource::new_borrow(rep);
                Some(self.ctx().table.get(&res)?.clone())
            }
            None => None,
        };
        let claimed = kv.claim_pipeline_scope(&scope).and_then(|()| match &rs {
            Some(rs) => rs.claim_pipeline_scope(&scope),
            None => Ok(()),
        });
        match claimed {
            Ok(()) => {}
            Err(crate::store::ScopeRefusal::Held(owner)) => {
                return Ok(Err(format!(
                    "working set is scoped to pipeline {owner:#x}, not supplied pipeline {:#x}",
                    scope.id()
                )));
            }
            Err(failed) => return Ok(Err(format!("working set {failed}"))),
        }
        // The child starts from the frozen length the fires on their way
        // leave, or the fork is refused: never from a bound.
        let stores = store_registry::get(kv.model, kv.engine);
        let at_rest = {
            let cell = self.ctx().table.get(&this)?.cursor.clone();
            let rs = rs.as_ref().map(|rs| rs.id);
            crate::pipeline::fire::cursor_at_rest(self, &fires, &failure, &kv, rs, &cell).await?
        };
        let cursor = match at_rest {
            Ok(cursor) => cursor,
            Err(why) => return Ok(Err(why)),
        };
        let kv_child =
            match store_registry::with_kv_lock(&stores.kv, "host-working-set", |s| s.fork(kv.id)) {
                Ok(id) => kv.forked(id),
                Err(error) => return Ok(Err(error.to_string())),
            };
        let rs_child = match rs {
            Some(rs) => {
                let forked = stores.rs.lock().unwrap().fork(rs.id);
                match forked {
                    Ok(id) => Some(RsWorkingSet::new(rs.model, rs.engine, id, rs.geom)),
                    Err(error) => {
                        kv_child.release();
                        return Ok(Err(error.to_string()));
                    }
                }
            }
            None => None,
        };
        self.register_kv_working_set(&kv_child);
        let kv_rep = self.ctx().table.push(kv_child)?.rep();
        let rs_rep = match rs_child {
            Some(child) => {
                self.register_rs_working_set(&child);
                Some(self.ctx().table.push(child)?.rep())
            }
            None => None,
        };
        Ok(Ok(self.ctx().table.push(WorkingSet {
            kv: kv_rep,
            rs: rs_rep,
            cursor: Arc::new(Mutex::new(cursor)),
        })?))
    }

    async fn share(
        &mut self,
        this: Resource<WorkingSet>,
        scope: pie::inferlet::working_set::ShareScope,
    ) -> Result<Result<(), String>> {
        use crate::policy::share::{ShareAs, ShareScope};
        use pie::inferlet::working_set::ShareScope as Wit;
        let kv_rep = self.ctx().table.get(&this)?.kv;
        let kv = kv_of(self, kv_rep)?;
        let adapter = (kv.adapter).and_then(|id| {
            Some(
                artifact::adapters::served()
                    .get(id as usize)?
                    .fitted
                    .identity,
            )
        });
        let ask = match self.keying() {
            Some(crate::inferlet::process::Keying::Asker(asker)) => ShareAs::Scope(
                match scope {
                    Wit::Session => ShareScope::Session,
                    Wit::Tenant => ShareScope::Tenant,
                    Wit::Group(name) => ShareScope::Group(name),
                },
                crate::policy::share::Asker {
                    adapter,
                    ..asker.clone()
                },
            ),
            Some(crate::inferlet::process::Keying::OnBehalf(domain)) => ShareAs::OnBehalf(*domain),
            None => {
                return Ok(Err(
                    "share: this process has no authenticated tenant".to_string()
                ));
            }
        };
        let stores = store_registry::get(kv.model, kv.engine);
        Ok(store_registry::with_kv_lock(
            &stores.kv,
            "host-working-set",
            |s| s.share(kv.id, ask),
        ))
    }

    async fn hold(
        &mut self,
        this: Resource<WorkingSet>,
        on: Resource<Pipeline>,
        prefix: Vec<pie::inferlet::working_set::Run>,
    ) -> Result<Result<u32, String>> {
        use crate::store::kv::hash::Rows;
        use pie::inferlet::working_set::Run;
        crate::inferlet::process::gate::residency_gate(self).await?;
        let program = self.program().unwrap_or_default().to_string();
        let mut rows = Rows::default();
        for run in prefix {
            match run {
                Run::Tokens(tokens) => rows.extend(&Rows::holding(&tokens, 0, &[])),
                Run::Heard(heard) => {
                    let clip = self.ctx().table.get(&heard.clip)?.digest();
                    let name = crate::pipeline::fire::heard_name(
                        &program,
                        &clip,
                        &heard.switches,
                        &heard.how,
                    );
                    rows.extend(&Rows::of_run(heard.rows, 0, name, 0));
                }
            }
        }
        let scope = {
            let pipeline = self.ctx().table.get(&on)?;
            pipeline.scope.clone()
        };
        if scope.is_closed() {
            return Ok(Err("pipeline is closed".to_string()));
        }
        let (kv_rep, rs_rep, cursor) = {
            let ws = self.ctx().table.get(&this)?;
            (ws.kv, ws.rs, ws.cursor.clone())
        };
        let kv = kv_of(self, kv_rep)?;
        let rs = match rs_rep {
            Some(rep) => {
                let res: Resource<RsWorkingSet> = Resource::new_borrow(rep);
                Some(self.ctx().table.get(&res)?.clone())
            }
            None => None,
        };
        let claimed = kv.claim_pipeline_scope(&scope).and_then(|()| match &rs {
            Some(rs) => rs.claim_pipeline_scope(&scope),
            None => Ok(()),
        });
        if let Err(refusal) = claimed {
            return Ok(Err(format!("hold: working set {refusal}")));
        }
        let rs = rs.map(|rs| rs.id);
        crate::pipeline::fire::hold_prefix(self, &kv, rs, &cursor, scope.scheduler_id(), &rows)
            .await
    }

    async fn drop(&mut self, this: Resource<WorkingSet>) -> Result<()> {
        crate::inferlet::process::gate::giving_back(self).await?;
        let ws = self.ctx().table.delete(this)?;
        let kv = self
            .ctx()
            .table
            .delete(Resource::<KvWorkingSet>::new_own(ws.kv))?;
        self.unregister_kv_working_set(kv.model, kv.engine, kv.id);
        kv.release();
        if let Some(rep) = ws.rs {
            let rs = self
                .ctx()
                .table
                .delete(Resource::<RsWorkingSet>::new_own(rep))?;
            self.unregister_rs_working_set(rs.model, rs.engine, rs.id);
            rs.release();
        }
        Ok(())
    }
}

pub(crate) fn grow_pages(kv: &KvWorkingSet, end: u32) -> Result<(), String> {
    let stores = store_registry::get(kv.model, kv.engine);
    let page = u64::from(stores.kv_page_size.max(1));
    let want = u64::from(end).div_ceil(page);
    store_registry::with_kv_lock(&stores.kv, "host-working-set", |s| {
        let have = s.page_len(kv.id)?;
        if want > have {
            s.reserve(kv.id, want - have)?;
        }
        Ok::<_, crate::store::kv::KvStoreError>(())
    })
    .map_err(|error| error.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A run-ahead fire's rows are accepted once the host takes what it
    /// published, oldest first; no more than the bound stand unaccepted,
    /// the oldest past it accepted unread and never taken back; a stop
    /// takes back the fires past its cut.
    #[test]
    fn acceptance_every_case() {
        let ring = Arc::new(Mutex::new(crate::pipeline::channel::ChannelCell::new(
            vec![1],
            eta_ir::types::Dtype::I32,
            8,
        )));
        let read = |index| HostRead {
            cell: Arc::downgrade(&ring),
            index,
        };
        let mut set = Cursor::default();
        assert_eq!(set.accepted(20, 4), 20, "nothing run ahead: all accepted");
        for (at, start) in (20..24).enumerate() {
            set.run_ahead(start, start + 1, vec![read(at as u64)]);
        }
        assert_eq!(set.accepted(24, 4), 20);
        ring.lock().unwrap().set_taken(2);
        assert_eq!(set.accepted(24, 4), 22, "two taken");
        // A fifth and sixth past the bound of four: the oldest goes unread.
        set.run_ahead(24, 25, vec![read(4)]);
        set.run_ahead(25, 26, vec![read(5)]);
        assert_eq!(set.accepted(26, 3), 23);
        assert_eq!(set.bound_accepted, 23);
        assert!(set.take_back(22).unwrap_err().contains("run-ahead bound"));
        set.take_back(24).unwrap();
        assert_eq!(set.accepted(24, 3), 23, "the fires past the cut are gone");
        ring.lock().unwrap().set_taken(4);
        assert_eq!(set.accepted(24, 3), 24);
        // A fire whose tokens the host places accepts everything before it.
        set.run_ahead(24, 25, vec![read(9)]);
        set.accept_all();
        assert_eq!(set.accepted(25, 3), 25);
    }

    /// What a set holds written, as a fire staged now may read it: never
    /// what it only reserved, nor what a failed fire may not have landed.
    #[test]
    fn readable_every_case() {
        let mut set = Cursor {
            reserved: 64,
            ..Cursor::default()
        };
        set.wrote(10);
        assert_eq!((set.readable(), set.readable_known()), (10, true));
        // A device-placed fire in flight: the host knows nothing past 10.
        let told = StagedRows::new(2);
        set.stage(told.clone());
        assert!(!set.readable_known());
        told.settle(Some(12));
        assert_eq!((set.readable(), set.readable_known()), (12, true));
        // One that told no end: its engine alone knows, and the set's lanes
        // are its engine's to hold from then on.
        let untold = StagedRows::new(2);
        set.stage(untold.clone());
        untold.settle(None);
        assert_eq!(set.readable(), 12, "nothing it only reserved");
        assert!(!set.readable_known());
        set.stage(StagedRows::new(1));
        assert!(set.untold && !set.readable_known(), "kept past the fire");
        // A failed host fire's rows count no more.
        set.wrote(20);
        set.unwrote(14);
        assert_eq!(set.readable(), 14);
    }
}
