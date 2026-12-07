use super::*;

pub(super) fn direct_domain(
    engine: usize,
    stores: &store_registry::Stores,
) -> Option<MemoryDomain> {
    (stores.host.is_none()
        && (stores.shared.is_some() || stores.kv.lock().host_swap_capacity() == 0))
        .then(|| scheduler::device_domain(engine))
}

pub(super) fn page_location(backing: KvPageBacking, device: MemoryDomain) -> (MemoryDomain, u32) {
    match backing {
        KvPageBacking::Resident(page) => (device, page.0),
        KvPageBacking::Swapped(slot) => (MemoryDomain::HostPinned, slot.0),
        KvPageBacking::OnDisk(slot) => (MemoryDomain::LocalDisk, slot.0),
    }
}

pub(super) fn alloc_slots(
    stores: &store_registry::Stores,
    n: usize,
) -> Result<Vec<u32>, HandleError> {
    let tier = tier_list(stores).is_some();
    store_registry::with_kv_lock(&stores.kv, "snapshot-host", |kv| {
        if tier {
            kv.alloc_tier_slots(n)
        } else {
            kv.alloc_host_slots(n)
        }
    })
    .map(|slots| slots.into_iter().map(|slot| slot.0).collect())
    .ok_or_else(|| HandleError::quota(format!("the host has no room for {n} kv pages")))
}

/// A shared pool's kv list shape, whose host slots are host tier slots
/// read and written by their refs (CONTRACT-BC 22); `None` for today's
/// pools.
pub(super) fn tier_list(stores: &store_registry::Stores) -> Option<::engine::chunk::ShapeId> {
    let shared = stores.shared.as_ref()?;
    shared.lock().unwrap().list().map(|list| list.id)
}

/// [`read_pages`] on a shared pool: each page not on the host is copied
/// into a host tier slot first (from the device, or from disk), shape by
/// shape as `copy_slots` moves them, and every page's slot is read there.
async fn read_tier_pages(
    engine: usize,
    stores: &store_registry::Stores,
    list: ::engine::chunk::ShapeId,
    backings: &[KvPageBacking],
) -> Result<Vec<u8>, HandleError> {
    let off = backings
        .iter()
        .filter(|backing| !matches!(backing, KvPageBacking::Swapped(_)))
        .count();
    let scratch = alloc_slots(stores, off)?;
    let mut free = scratch.iter().copied();
    let (mut refs, mut device, mut disk) = (Vec::new(), Vec::new(), Vec::new());
    for backing in backings {
        let slot = match *backing {
            KvPageBacking::Swapped(slot) => slot.0,
            KvPageBacking::Resident(page) => {
                let slot = free.next().expect("a slot for each off the host");
                device.push((page.0, slot));
                slot
            }
            KvPageBacking::OnDisk(page) => {
                let slot = free.next().expect("a slot for each off the host");
                disk.push((page.0, slot));
                slot
            }
        };
        refs.push(slot);
    }
    let read = async {
        for (pairs, source) in [
            (device, None),
            (disk, Some(::engine::MemoryDomain::LocalDisk)),
        ] {
            if pairs.is_empty() {
                continue;
            }
            let (from, to) = pairs.into_iter().unzip();
            let copy = TierMove {
                kind: TierKind::KvSlots(list),
                tier: ::engine::MemoryDomain::HostPinned,
                out: true,
                device: from,
                slots: to,
                source,
            };
            let completion = scheduler::copy_tier_tracked(engine, &copy)
                .map_err(|error| failed("copying pages to the host", error))?;
            completion
                .wait()
                .await
                .map_err(|error| failed("copying pages to the host", error))?;
        }
        scheduler::read_tier_slots(engine, vec![(list, refs)])
            .await
            .map_err(|error| failed("reading pages", error))
    }
    .await;
    free_slots(stores, scratch);
    read
}

fn free_slots(stores: &store_registry::Stores, slots: Vec<u32>) {
    store_registry::with_kv_lock(&stores.kv, "snapshot-host", |kv| {
        kv.free_host_slots(slots.into_iter().map(HostKvSlotId).collect())
    });
}

/// Reads `page`'s run of backings out, a kind at a time, in their order.
pub(super) async fn read_pages(
    engine: usize,
    stores: &store_registry::Stores,
    backings: &[KvPageBacking],
) -> Result<Vec<u8>, HandleError> {
    if let Some(list) = tier_list(stores) {
        if let Some(device) = direct_domain(engine, stores) {
            let mut bytes = Vec::new();
            for run in
                backings.chunk_by(|a, b| page_location(*a, device).0 == page_location(*b, device).0)
            {
                let domain = page_location(run[0], device).0;
                let slots = run
                    .iter()
                    .map(|&page| page_location(page, device).1)
                    .collect();
                bytes.extend(
                    scheduler::read_slots_at(engine, domain, vec![(list, slots)])
                        .await
                        .map_err(|error| failed("reading pages", error))?,
                );
            }
            return Ok(bytes);
        }
        return read_tier_pages(engine, stores, list, backings).await;
    }
    let scratch = alloc_slots(stores, backings.len())?;
    let read = async {
        let mut out: Vec<Vec<u8>> = vec![Vec::new(); backings.len()];
        let swapped: Vec<(usize, u32)> = backings
            .iter()
            .enumerate()
            .filter_map(|(at, backing)| match backing {
                KvPageBacking::Swapped(slot) => Some((at, slot.0)),
                _ => None,
            })
            .collect();
        let mut pieces: Vec<(Vec<usize>, Vec<u8>)> = Vec::new();
        if !swapped.is_empty() {
            let slots = swapped.iter().map(|&(_, slot)| slot).collect();
            let bytes = scheduler::read_host_kv(engine, slots).await;
            pieces.push((
                swapped.iter().map(|&(at, _)| at).collect(),
                bytes.map_err(|error| failed("reading host pages", error))?,
            ));
        }
        for tier in [true, false] {
            let run: Vec<(usize, u32)> = backings
                .iter()
                .enumerate()
                .filter_map(|(at, backing)| match (backing, tier) {
                    (KvPageBacking::Resident(id), true) => Some((at, id.0)),
                    (KvPageBacking::OnDisk(slot), false) => Some((at, slot.0)),
                    _ => None,
                })
                .collect();
            if run.is_empty() {
                continue;
            }
            let domain = if tier {
                scheduler::device_domain(engine)
            } else {
                ::engine::MemoryDomain::LocalDisk
            };
            let pages = run.iter().map(|&(_, page)| page).collect();
            let slots = scratch[..run.len()].to_vec();
            let bytes = scheduler::read_tier_kv(engine, domain, pages, slots).await;
            pieces.push((
                run.iter().map(|&(at, _)| at).collect(),
                bytes.map_err(|error| failed("reading pages", error))?,
            ));
        }
        for (indexes, bytes) in pieces {
            let each = bytes.len() / indexes.len().max(1);
            for (chunk, at) in bytes.chunks(each.max(1)).zip(indexes) {
                out[at] = chunk.to_vec();
            }
        }
        Ok::<_, HandleError>(out.concat())
    }
    .await;
    free_slots(stores, scratch);
    read
}

/// A set's recurrent state's bytes, and what the manifest says of it.
pub(super) async fn read_state(
    engine: usize,
    rs: &RsWorkingSet,
    set: &RsExport,
) -> Result<(SavedState, Vec<u8>), HandleError> {
    let stores = store_registry::get(rs.model, rs.engine);
    let held: Vec<RsSlotId> = set.folded.iter().copied().collect();
    // A ring + buffer set's buffer is its window buffer's unfolded slots,
    // its rings in its record.
    let table = &set.buffer;
    let pages: Vec<RsSlotId> = table
        .iter()
        .chain(&set.wbuffer)
        .flatten()
        .copied()
        .collect();
    if !stores.rs.lock().unwrap().is_shared() {
        return Err(HandleError::invalid(
            "a state outside a shared pool is not saved to the host",
        ));
    }
    let bytes = read_tier_state(engine, &stores, &held, &pages).await?;
    Ok((
        SavedState {
            state_size: rs.geom.state_size,
            buffer_page_tokens: rs.geom.buffer_page_tokens,
            folded: set.folded.is_some(),
            buffer: table.iter().map(Option::is_some).collect(),
            base: set.base,
            frozen: set.frozen,
            bytes: bytes.len() as u64,
            window_state: crate::model::model().rs_caps().window_state,
            window_buffer: set.wbuffer.iter().map(Option::is_some).collect(),
            window_base: set.wbase,
        },
        bytes,
    ))
}

/// The bytes of a set's state on a shared pool (CONTRACT-BC 22): `held`
/// records, then `pages` rs list or window slots, read directly without a host
/// tier (or from disk), otherwise through temporary host slots. The bytes
/// follow [`RsStore::tier_refs`] order.
///
/// [`RsStore::tier_refs`]: crate::store::rs::RsStore::tier_refs
async fn read_tier_state(
    engine: usize,
    stores: &store_registry::Stores,
    held: &[RsSlotId],
    pages: &[RsSlotId],
) -> Result<Vec<u8>, HandleError> {
    if let Some(device) = direct_domain(engine, stores) {
        let runs = {
            let store = stores.rs.lock().unwrap();
            let rows: Vec<_> = held.iter().chain(pages).copied().collect();
            rows.chunk_by(|a, b| store.on_disk(*a) == store.on_disk(*b))
                .map(|run| {
                    let domain = if store.on_disk(run[0]) {
                        MemoryDomain::LocalDisk
                    } else {
                        device
                    };
                    (domain, store.tier_refs(run))
                })
                .collect::<Vec<_>>()
        };
        let mut bytes = Vec::new();
        for (domain, refs) in runs {
            bytes.extend(
                scheduler::read_slots_at(engine, domain, refs)
                    .await
                    .map_err(|error| failed("reading recurrent state", error))?,
            );
        }
        return Ok(bytes);
    }
    let (copies, refs, scratch) = {
        let mut store = stores.rs.lock().unwrap();
        // Parked on the disk tier: read back with its process's restore.
        if held.iter().chain(pages).any(|&id| store.on_disk(id)) {
            return Err(HandleError::quota(
                "this recurrent state is parked on disk; it is read once its process is restored",
            ));
        }
        let off = |ids: &[RsSlotId], store: &crate::store::rs::RsStore| {
            ids.iter().filter(|&&id| !store.on_host(id)).count()
        };
        let (slots, buffer) = (off(held, &store), off(pages, &store));
        let scratch = store.take_host(slots, buffer).ok_or_else(|| {
            HandleError::quota("the host has no room to read this recurrent state out")
        })?;
        // Off the host, in order: records take the records `take_host`
        // gave first, list slots the slots after.
        let mut free = scratch.iter().copied();
        let mut moves = Vec::new();
        let rows: Vec<RsSlotId> = held
            .iter()
            .chain(pages)
            .map(|&id| {
                if store.on_host(id) {
                    id
                } else {
                    let row = free.next().expect("one row for each off the host");
                    moves.push((id, row));
                    row
                }
            })
            .collect();
        (store.tier_copies(&moves), store.tier_refs(&rows), scratch)
    };
    let read = async {
        for (shape, pairs) in copies {
            let (device, slots) = pairs.into_iter().unzip();
            let copy = TierMove {
                kind: TierKind::RsSlots(shape),
                tier: ::engine::MemoryDomain::HostPinned,
                out: true,
                device,
                slots,
                source: None,
            };
            let completion = scheduler::copy_tier_tracked(engine, &copy)
                .map_err(|error| failed("copying state to the host", error))?;
            completion
                .wait()
                .await
                .map_err(|error| failed("copying state to the host", error))?;
        }
        scheduler::read_tier_slots(engine, refs)
            .await
            .map_err(|error| failed("reading recurrent state", error))
    }
    .await;
    stores.rs.lock().unwrap().give_host(scratch);
    read
}

#[cfg(test)]
#[test]
fn snapshot_path_depends_on_the_host_tier() {
    use crate::scheduler::worker::test_lane::TestLane;
    use crate::store::shared::{SharedPool, Tiers};
    use ::engine::DeviceReach;
    use ::engine::chunk::*;
    use std::sync::{Arc, Mutex};

    let engine = 0;
    let _lane = TestLane::install(engine);
    let device = MemoryDomain::Device {
        ordinal: 0,
        reach: DeviceReach::Peer,
    };
    let kind = SlotKind::List {
        tokens: 16,
        rate: 1,
        window: None,
    };
    let mut facts = ChunkFacts {
        chunk_bytes: 4096,
        total_chunks: 2,
        segment_chunks: 2,
        segments: SegmentFacts {
            committed: 1,
            max: 1,
            growth: Growth::Fixed,
        },
        reserved: vec![ReservedRun {
            what: Reserved::Null,
            first: 0,
            chunks: 1,
        }],
        shapes: vec![SlotShape {
            id: ShapeId(0),
            kind,
            slot_bytes: 4096,
            slots_per_chunk: 1,
            sets_per_working_set: kind.sets_per_working_set(),
            rows: Vec::new(),
            pinned: None,
            role: SlotRole::State,
        }],
        ..ChunkFacts::default()
    };
    let shared = Arc::new(Mutex::new(SharedPool::new(&facts, 16).unwrap()));
    let stores = store_registry::shared_stores(&shared, &Tiers::of(&facts).unwrap(), 16, 16);
    assert_eq!(direct_domain(engine, &stores), Some(device));

    facts.host_chunks = 1;
    let stores = store_registry::shared_stores(&shared, &Tiers::of(&facts).unwrap(), 16, 16);
    assert_eq!(direct_domain(engine, &stores), None);
    let slots = alloc_slots(&stores, 1).unwrap();
    assert_eq!(stores.kv.lock().host_swap_available(), 0);
    assert_eq!(direct_domain(engine, &stores), None);
    free_slots(&stores, slots);
}
