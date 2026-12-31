use super::*;

pub(crate) struct TestLane {
    engine: usize,
    rx: tokio::sync::mpsc::UnboundedReceiver<SchedulerItem>,
    pub(crate) device_busy: bool,
    /// The chunks each ask for refused segments named
    /// (`ShardMutation::BackMore`), until taken.
    pub(crate) asked: Vec<u32>,
    /// What the next turns of a snapshot's save or load are answered, and the
    /// jobs told as ended.
    pub(crate) slot_turns: std::collections::VecDeque<Vec<u8>>,
    pub(crate) ended: Vec<u64>,
    /// The processes whose held fires the last take was asked back, each to
    /// be answered with how many went ([`crate::scheduler::give_back_held`]):
    /// unanswered by the next take, none did.
    pub(crate) give_backs: Vec<(ProcessId, tokio::sync::oneshot::Sender<usize>)>,
    /// What the next pins are refused with, one each; none: they land.
    pub(crate) pins_refused: std::collections::VecDeque<::engine::Error>,
    /// The shard its flushes and pins go to, and what they go through.
    pub(crate) shard: Option<(Arc<crate::store::vm::VmTracker>, ::shard::group::ShardGroup)>,
}

impl TestLane {
    pub(crate) fn install(engine: usize) -> Self {
        let (tx, rx) = tokio::sync::mpsc::unbounded_channel::<SchedulerItem>();
        let handle = SchedulerHandle {
            inner: Arc::new(SchedulerControl {
                tx,
                active_senders: AtomicUsize::new(0),
                shutdown_wait: Condvar::new(),
                shutdown_gate: Mutex::new(()),
                program_ids: Mutex::new(HashMap::new()),
                program_finished: Default::default(),
                accepting: AtomicBool::new(true),
                stats: Arc::new(SchedulerStats::default()),
                codegen_backend: None,
            }),
        };
        crate::scheduler::set_test_handle(engine, Some(handle));
        Self {
            engine,
            rx,
            device_busy: false,
            asked: Vec::new(),
            slot_turns: Default::default(),
            ended: Vec::new(),
            give_backs: Vec::new(),
            pins_refused: Default::default(),
            shard: None,
        }
    }

    /// Answers every pool and snapshot request made since the last take; any
    /// other item is dropped.
    pub(crate) fn take(&mut self) {
        self.give_backs.clear();
        while let Ok(item) = self.rx.try_recv() {
            match item {
                SchedulerItem::Pool {
                    op: PoolOp::ReadMemory(answer),
                    response,
                } => {
                    let _ = answer.send(self.device_busy);
                    let _ = response.send(Ok(()));
                }
                SchedulerItem::Pool {
                    op: PoolOp::PinVm(ops),
                    response,
                } => {
                    self.asked.extend(ops.iter().filter_map(|op| match op {
                        ::engine::wire::ShardMutation::BackMore { chunks } => Some(*chunks),
                        _ => None,
                    }));
                    let done = match (self.pins_refused.pop_front(), &mut self.shard) {
                        (Some(why), _) => Err(why),
                        (None, Some((tracker, shard))) => tracker.apply_vm_pins(shard, ops),
                        (None, None) => Ok(()),
                    };
                    let _ = response.send(done.map_err(Into::into));
                }
                SchedulerItem::Pool { response, .. } => {
                    let _ = response.send(Ok(()));
                }
                SchedulerItem::GiveBackHeld(pid, _, answer) => {
                    self.give_backs.push((pid, answer));
                }
                SchedulerItem::HostKv {
                    op: HostKvOp::EndSlots(job),
                    ..
                } => self.ended.push(job),
                SchedulerItem::HostKv { response, .. } => {
                    let _ = response.send(Ok(self.slot_turns.pop_front().unwrap_or_default()));
                }
                _ => {}
            }
        }
    }
}

impl Drop for TestLane {
    fn drop(&mut self) {
        crate::scheduler::set_test_handle(self.engine, None);
    }
}
