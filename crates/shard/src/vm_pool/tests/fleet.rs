//! A seeded fleet on the real pool: processes that allocate, fork, fold, park,
//! restore and close while the budget shrinks and grows. After every verb no
//! slot is held twice and none is lost; every process that waited for room
//! was granted it or ended by name.

use super::*;

const TOTAL: u32 = 24;
const HOST: u32 = 12;

struct Rng(u64);

impl Rng {
    fn below(&mut self, n: u32) -> u32 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = (self.0 ^ (self.0 >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        ((z ^ (z >> 31)) % u64::from(n.max(1))) as u32
    }
}

#[derive(Debug, Default)]
struct Process {
    kv: Vec<u32>,
    buffer: Vec<u32>,
    record: Option<u32>,
    parked: bool,
    /// What it asked and was refused: it waits.
    wants: Option<Want>,
}

#[derive(Debug, Clone, Copy)]
enum Want {
    Kv(u32),
    Buffer(u32),
    Record,
    /// A fork of its first kv page, and of its record where it has one.
    Fork,
    Restore,
}

struct Fleet {
    pool: VmPool,
    eng: MockPoolEngine,
    events: Vec<ShardEvent>,
    procs: BTreeMap<u32, Process>,
    next: u32,
    /// How each refused ask ended.
    granted: u32,
    ended: u32,
    asked: u32,
}

impl Fleet {
    fn new() -> Self {
        let (mut pool, eng) = record_pool(3, 4, TOTAL);
        pool.supports_tiers = true;
        pool.host_tier = TierPool::new(MemoryDomain::HostPinned, HOST);
        Self {
            pool,
            eng,
            events: Vec::new(),
            procs: BTreeMap::new(),
            next: 1,
            granted: 0,
            ended: 0,
            asked: 0,
        }
    }

    fn id(&mut self) -> u32 {
        self.next += 1;
        self.next
    }

    /// Gives `want` to `pid`, or the pool's refusal with nothing taken.
    fn give(&mut self, pid: u32, want: Want) -> Result<()> {
        let ids: Vec<u32> = (0..4).map(|_| self.id()).collect();
        let Fleet {
            pool,
            eng,
            events,
            procs,
            ..
        } = self;
        let proc = procs.get_mut(&pid).expect("a process of the fleet");
        match want {
            Want::Kv(n) => {
                let pages = &ids[..n as usize];
                pool.alloc_pages(eng, PageKind::Kv, pages, events)?;
                proc.kv.extend(pages);
            }
            Want::Buffer(n) => {
                let pages = &ids[..n as usize];
                pool.alloc_pages(eng, PageKind::RsBuffer, pages, events)?;
                proc.buffer.extend(pages);
            }
            Want::Record => {
                pool.alloc_record(eng, ids[0], events)?;
                proc.record = Some(ids[0]);
            }
            Want::Fork => {
                if let Some(&src) = proc.kv.first() {
                    pool.clone_pages(eng, PageKind::Kv, &[(src, ids[0])], events)?;
                    proc.kv.push(ids[0]);
                }
                if let Some(record) = proc.record {
                    pool.fork_record(eng, record, ids[1], events)?;
                    pool.free_records(&[record])?;
                    proc.record = Some(ids[1]);
                }
            }
            Want::Restore => {
                pool.pin_pages(eng, PageKind::Kv, &proc.kv, events)?;
                pool.pin_pages(eng, PageKind::RsBuffer, &proc.buffer, events)?;
                pool.pin_records(eng, proc.record.as_slice(), events)?;
                proc.parked = false;
            }
        }
        Ok(())
    }

    fn ask(&mut self, pid: u32, want: Want) {
        match self.give(pid, want) {
            Ok(()) => {}
            Err(Error::Exhausted { .. }) => {
                self.asked += 1;
                self.procs.get_mut(&pid).unwrap().wants = Some(want);
            }
            Err(why) => panic!("{want:?} refused, and not for room: {why}"),
        }
    }

    fn park(&mut self, pid: u32) {
        let (eng, events) = (&mut self.eng, &mut self.events);
        let proc = self.procs.get_mut(&pid).unwrap();
        let mode = UnpinMode::Preserve;
        for (kind, pages) in [(PageKind::Kv, &proc.kv), (PageKind::RsBuffer, &proc.buffer)] {
            self.pool
                .unpin_pages(eng, kind, pages, mode, events)
                .unwrap();
        }
        self.pool
            .unpin_records(eng, proc.record.as_slice(), mode, events)
            .unwrap();
        proc.parked = true;
    }

    fn fold(&mut self, pid: u32) {
        let folded = std::mem::take(&mut self.procs.get_mut(&pid).unwrap().buffer);
        self.pool.free_pages(PageKind::RsBuffer, &folded).unwrap();
    }

    fn close(&mut self, pid: u32) {
        let proc = self.procs.remove(&pid).unwrap();
        self.pool.free_pages(PageKind::Kv, &proc.kv).unwrap();
        let buffer = &proc.buffer;
        self.pool.free_pages(PageKind::RsBuffer, buffer).unwrap();
        self.pool.free_records(proc.record.as_slice()).unwrap();
    }

    fn budget(&mut self, chunks: u32) {
        let bytes = u64::from(chunks) * 2048;
        // Short of what is pinned, it stands as a debt and is told so.
        let shrunk = (self.pool).update_budget(&mut self.eng, Some(bytes), 0.0, &mut self.events);
        assert!(
            matches!(shrunk, Ok(()) | Err(Error::Exhausted { .. })),
            "{shrunk:?}"
        );
    }

    /// The oldest waiter is served first: residents are parked for it, the
    /// youngest first, and one no park makes room for ends by name.
    fn serve(&mut self) {
        while let Some((&pid, proc)) = self.procs.iter().find(|(_, proc)| proc.wants.is_some()) {
            let want = proc.wants.unwrap();
            // Parked while it waited, it comes back with what it asks.
            let back = match want {
                Want::Restore => Ok(()),
                _ if proc.parked => self.give(pid, Want::Restore),
                _ => Ok(()),
            };
            match back.and_then(|()| self.give(pid, want)) {
                Ok(()) => {
                    self.procs.get_mut(&pid).unwrap().wants = None;
                    self.granted += 1;
                }
                Err(Error::Exhausted { .. }) => {
                    let idle = |(at, proc): &(&u32, &Process)| **at != pid && !proc.parked;
                    match self.procs.iter().rev().find(idle).map(|(&at, _)| at) {
                        Some(victim) => self.park(victim),
                        None => {
                            self.close(pid);
                            self.ended += 1;
                        }
                    }
                }
                Err(why) => panic!("{want:?} refused, and not for room: {why}"),
            }
            self.check();
        }
    }

    /// Every slot the pool holds, by where it lies, held once; every chunk
    /// either free or open for what is held in it.
    fn check(&self) {
        let pool = &self.pool;
        // (tier, shape, slot)
        let mut held: BTreeSet<(u8, ShapeId, u32)> = BTreeSet::new();
        let mut hold = |tier: MemoryDomain, shape: ShapeId, slot: u32| {
            let tier = match tier {
                MemoryDomain::Device { .. } => 0,
                MemoryDomain::HostPinned => 1,
                MemoryDomain::LocalDisk => 2,
            };
            assert!(
                held.insert((tier, shape, slot)),
                "slot {slot} of {shape:?} in tier {tier} held twice"
            );
        };
        for proc in self.procs.values() {
            for (kind, pages) in [(PageKind::Kv, &proc.kv), (PageKind::RsBuffer, &proc.buffer)] {
                let shape = pool.shape_for_kind(kind).unwrap().id;
                for &page in pages {
                    match pool.page_get(kind, page) {
                        Some(PageState::Pinned { device_slot }) => {
                            hold(pool.device_domain, shape, device_slot);
                        }
                        Some(PageState::UnpinnedResident { device_slot, .. }) => {
                            assert!(proc.parked, "a running process's page is pinned");
                            hold(pool.device_domain, shape, device_slot);
                        }
                        Some(PageState::Swapped {
                            domain, tier_slot, ..
                        }) => {
                            assert!(proc.parked, "a running process's page is on the device");
                            hold(domain, shape, tier_slot);
                        }
                        None => panic!("{kind:?} page {page} is lost"),
                    }
                }
            }
            if let Some(record) = proc.record {
                let (domain, pieces) = match pool.records.get(&record) {
                    Some(
                        RecordState::Pinned { pieces }
                        | RecordState::UnpinnedResident { pieces, .. },
                    ) => (pool.device_domain, pieces),
                    Some(RecordState::Swapped { domain, pieces, .. }) => (*domain, pieces),
                    None => panic!("record {record} is lost"),
                };
                for (shape, slots) in pieces {
                    slots.iter().for_each(|&slot| hold(domain, *shape, slot));
                }
            }
        }
        for (tier, open, free, total) in [
            // (the null chunk is never handed out)
            (0, &pool.open_chunks, &pool.free_logical, TOTAL - 1),
            (1, &pool.host_tier.open, &pool.host_tier.free_chunks, HOST),
        ] {
            assert!(open.keys().all(|chunk| !free.contains(chunk)));
            assert_eq!(open.len() + free.len(), total as usize, "a chunk is lost");
            let taken: u32 = (open.values())
                .map(|chunk| chunk.slots_per_chunk - chunk.free_indices.len() as u32)
                .sum();
            let known = held.iter().filter(|(at, ..)| *at == tier).count();
            assert_eq!(taken as usize, known, "a slot no process holds in {tier}");
        }
    }

    fn step(&mut self, rng: &mut Rng) {
        let running: Vec<u32> = (self.procs.iter())
            .filter(|(_, proc)| !proc.parked)
            .map(|(&pid, _)| pid)
            .collect();
        let parked: Vec<u32> = (self.procs.iter())
            .filter(|(_, proc)| proc.parked)
            .map(|(&pid, _)| pid)
            .collect();
        let pick = |of: &[u32], rng: &mut Rng| {
            (!of.is_empty()).then(|| of[rng.below(of.len() as u32) as usize])
        };
        match rng.below(10) {
            0 | 1 => {
                let pid = self.id();
                self.procs.insert(pid, Process::default());
                self.ask(pid, Want::Record);
            }
            2..=4 => {
                if let Some(pid) = pick(&running, rng) {
                    let n = 1 + rng.below(4);
                    self.ask(pid, Want::Kv(n));
                }
            }
            5 => {
                if let Some(pid) = pick(&running, rng) {
                    match self.procs[&pid].buffer.is_empty() {
                        true => self.ask(pid, Want::Buffer(1 + rng.below(3))),
                        false => self.fold(pid),
                    }
                }
            }
            6 => {
                if let Some(pid) = pick(&running, rng) {
                    self.ask(pid, Want::Fork);
                }
            }
            7 => {
                if let Some(pid) = pick(&running, rng) {
                    self.park(pid);
                }
            }
            8 => {
                if let Some(pid) = pick(&parked, rng) {
                    self.ask(pid, Want::Restore);
                }
            }
            _ => {
                if let Some(pid) = pick(&[running, parked].concat(), rng) {
                    self.close(pid);
                }
            }
        }
        self.check();
        self.serve();
    }
}

#[test]
fn a_fleet_under_a_shrinking_budget_loses_no_chunk_and_strands_no_one() {
    let (mut asked, mut granted, mut ended) = (0, 0, 0);
    for seed in 0..300 {
        let (mut fleet, mut rng) = (Fleet::new(), Rng(seed));
        for round in 0..160 {
            if round % 20 == 19 {
                // Down in steps, and once back up.
                let left = TOTAL - (round / 20) * 2;
                fleet.budget(if round == 99 { TOTAL } else { left });
                fleet.check();
            }
            fleet.step(&mut rng);
        }
        while let Some(&pid) = fleet.procs.keys().next() {
            fleet.close(pid);
        }
        fleet.check();
        assert_eq!(fleet.asked, fleet.granted + fleet.ended, "seed {seed}");
        assert!(fleet.pool.open_chunks.is_empty(), "seed {seed}");
        asked += fleet.asked;
        granted += fleet.granted;
        ended += fleet.ended;
    }
    // The generator reaches what it is there for.
    assert!(
        asked > 0 && granted > 0 && ended > 0,
        "{asked} {granted} {ended}"
    );
}
