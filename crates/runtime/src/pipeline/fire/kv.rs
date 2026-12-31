use crate::store::kv::page_table::{PhysicalKvPageId, WorkingSetId};
use crate::store::kv::write::PageCommit;
use crate::store::kv::{KvStore, KvStoreError};

pub struct KvTxn {
    seq: u64,
}

pub type PageCopies = (Vec<u32>, Vec<u32>);

pub type CopiedBeforeWrite = (PageCopies, Option<KvTxn>);

/// A fire never writes a sealed page: sealed pages are frozen.
fn copied_before_write(
    store: &mut KvStore,
    ws: WorkingSetId,
    written: std::ops::Range<u64>,
) -> Result<Vec<u64>, KvStoreError> {
    let mapped = store.mapped_len(ws)?;
    let mut pages = Vec::new();
    for index in written.start..written.end.min(mapped) {
        if !store.privately_writable(ws, index)? {
            pages.push(index);
        }
    }
    Ok(pages)
}

pub fn written_demand(
    store: &mut KvStore,
    ws: WorkingSetId,
    written: std::ops::Range<u64>,
) -> Result<usize, KvStoreError> {
    let pages = copied_before_write(store, ws, written)?;
    if pages.is_empty() {
        return Ok(0);
    }
    store.write_demand(ws, &pages)
}

/// A copy keeps its hashes: its frozen slots hold what they held.
pub fn realize_written_reserved(
    store: &mut KvStore,
    ws: WorkingSetId,
    written: std::ops::Range<u64>,
    granted: &mut Vec<PhysicalKvPageId>,
) -> Result<CopiedBeforeWrite, KvStoreError> {
    let pages = copied_before_write(store, ws, written)?;
    if pages.is_empty() {
        return Ok(((Vec::new(), Vec::new()), None));
    }
    let prepared = store.prepare_write_reserved(ws, &pages, granted)?;
    let commits = prepared
        .targets()
        .iter()
        .map(|target| {
            let index = target.index();
            Ok(PageCommit {
                token_hashes: store.page_token_hashes(ws, index)?,
                page_hash: store.page_hash_at(ws, index)?,
            })
        })
        .collect::<Result<Vec<_>, KvStoreError>>()?;
    let copies = prepared
        .copy_plan()
        .map(|(src, dst)| (src.0, dst.0))
        .unzip();
    let seq = store.publish_prepared(prepared, &commits)?;
    Ok((copies, Some(KvTxn { seq })))
}

pub fn prepare_explicit_reserved(
    store: &mut KvStore,
    ws: WorkingSetId,
    write_indexes: &[u64],
    granted: &mut Vec<PhysicalKvPageId>,
) -> Result<(PageCopies, KvTxn), KvStoreError> {
    let prepared = store.prepare_write_reserved(ws, write_indexes, granted)?;
    let copies = prepared
        .copy_plan()
        .map(|(src, dst)| (src.0, dst.0))
        .unzip();
    let commits: Vec<PageCommit> = prepared
        .targets()
        .iter()
        .map(|_| PageCommit {
            token_hashes: Vec::new(),
            page_hash: None,
        })
        .collect();
    let seq = store.publish_prepared(prepared, &commits)?;
    Ok((copies, KvTxn { seq }))
}

/// The epoch a fire holds from its submission until it retires.
pub fn begin_fire(store: &mut KvStore) -> KvTxn {
    KvTxn {
        seq: store.begin_fire(),
    }
}

pub fn settle(store: &mut KvStore, txn: KvTxn) {
    // What the fire wrote seals: pages may join the cache.
    store.note_cached();
    store.settle(txn.seq);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::store::vm::VmTracker;
    use engine::wire::PageKind::Kv;
    use std::sync::Arc;

    fn nonce() -> [u8; 32] {
        [7u8; 32]
    }

    /// A fire copies the shared page of a fork's buffer it writes first,
    /// and the frozen page they share stays shared.
    #[test]
    fn a_fire_copies_the_shared_page_it_writes() {
        let mut store = KvStore::new(8, nonce());
        store.set_page_size(4);
        let parent = store.create_working_set();
        // Slots 0..4 frozen and sealed, 4..8 the buffer.
        prefill(&mut store, parent, &(1..=8).collect::<Vec<_>>(), 4);
        let parent_head = store.lookup(parent, 0).unwrap();
        let parent_tail = store.lookup(parent, 1).unwrap();

        let child = store.fork(parent).unwrap();
        assert_eq!(
            store.folded(child).unwrap(),
            4,
            "a fork keeps the frozen prefix"
        );
        assert_eq!(written_demand(&mut store, child, 1..2).unwrap(), 1);
        let mut granted = store.reserve_device_pages(1).unwrap();
        let ((copy_src, copy_dst), txn) =
            realize_written_reserved(&mut store, child, 1..2, &mut granted).unwrap();
        assert_eq!(copy_src, vec![parent_tail.0]);
        assert_eq!(copy_dst.len(), 1);
        assert_ne!(store.lookup(child, 1).unwrap(), parent_tail);
        assert_eq!(store.lookup(parent, 1).unwrap(), parent_tail);
        assert_eq!(store.lookup(child, 0).unwrap(), parent_head);
        // The parent writes on in its own page, the copy made or not.
        assert_eq!(written_demand(&mut store, parent, 1..2).unwrap(), 0);
        settle(&mut store, txn.unwrap());
        assert_eq!(written_demand(&mut store, child, 1..2).unwrap(), 0);
    }

    /// The page a fire copies is given out again only once that fire has
    /// landed, though the set it was forked from is let go before, or parked.
    #[test]
    fn a_page_a_fire_copies_is_held_until_the_fire_lands() {
        for parked in [false, true] {
            let mut store = KvStore::new_with_swap(8, 8, 0, nonce());
            store.set_page_size(4);
            let parent = store.create_working_set();
            prefill(&mut store, parent, &(1..=8).collect::<Vec<_>>(), 4);
            let child = store.fork(parent).unwrap();
            let mut granted = store.reserve_device_pages(1).unwrap();
            let (_, txn) = realize_written_reserved(&mut store, child, 1..2, &mut granted).unwrap();
            assert_eq!(store.available_pages(), 5);

            if parked {
                let sets = std::collections::HashSet::from([parent]);
                let moved = store.prepare_suspend(&sets, |_| 0).unwrap();
                let moved = moved.expect("the page only it holds");
                assert_eq!(store.commit_suspend(moved).unwrap(), 1);
            } else {
                store.release_working_set(parent, store.retired_through());
            }
            store.retire_idle();
            assert_eq!(store.available_pages(), 5, "its copy is still to be made");
            settle(&mut store, txn.unwrap());
            assert_eq!(store.available_pages(), 6, "the copy is made");
        }
    }

    /// A page only the cache still holds while a fire is to copy it: the
    /// shard may not drop it, nor its number go to another, until the fire
    /// lands. Then it is idle as any.
    #[test]
    fn a_cached_page_a_fire_copies_stays_until_the_fire_lands() {
        for reclaimed in [false, true] {
            let mut store = KvStore::new(8, nonce());
            store.set_page_size(4);
            let (tracker, page, txn) = copied_of_the_cache(&mut store);
            assert!(!tracker.stands_idle(Kv, page), "its copy is to be made");
            let free = store.available_pages();
            if reclaimed {
                store.reclaim_cache(1, |_| 0);
                store.on_vm_evicted_pages(&[page]);
                assert_eq!(store.available_pages(), free, "its copy is to be made");
            }
            settle(&mut store, txn);
            if reclaimed {
                assert_eq!(store.available_pages(), free + 1, "the copy is made");
            } else {
                assert!(tracker.stands_idle(Kv, page), "the copy is made");
            }
        }
    }

    /// A fire that never goes out lets go of the page it was to copy, and one
    /// whose lane is refused as it resolves, not sooner: its step may still
    /// make the copy.
    #[test]
    fn a_fire_refused_lets_go_of_the_page_it_copies() {
        for submitted in [false, true] {
            let model = crate::store::registry::register_model(4, &[8], &[1]);
            let stores = crate::store::registry::get(model, 0);
            let (tracker, page, txn) = copied_of_the_cache(&mut stores.kv.lock());
            let mut epoch = super::super::KvTxnGuard::new(model, 0, Some(txn));
            let completion = crate::engine::WorkItemCompletion::new(1, 0);
            if submitted {
                epoch.retire_on(&completion);
            }
            assert!(!tracker.stands_idle(Kv, page));
            drop(epoch);
            if submitted {
                assert!(!tracker.stands_idle(Kv, page), "its step may still copy");
                completion.reject_unsubmitted("engine: lane 1 refused");
            }
            // (a submitted fire's epoch settles on a thread of its own)
            let end = std::time::Instant::now() + std::time::Duration::from_secs(10);
            while !tracker.stands_idle(Kv, page) {
                assert!(std::time::Instant::now() < end, "the page is let go");
                std::thread::yield_now();
            }
        }
    }

    /// A fork never ends inside a page sealed whole, to write on in a copy
    /// that the page's key would name too.
    #[test]
    fn a_fork_is_not_cut_inside_a_sealed_page() {
        let mut store = KvStore::new(8, nonce());
        store.set_page_size(4);
        let parent = store.create_shared_working_set();
        prefill(&mut store, parent, &[7; 4], 4);
        let slots = store.slot_hashes(parent, 0, &[7; 4], 4).unwrap().unwrap();
        store.seal_rows(parent, 0, &slots, 4, &[]).unwrap();
        let child = store.fork(parent).unwrap();
        assert!(store.truncate(child, 2).is_err());
        assert_eq!(
            store.lookup(child, 0).unwrap(),
            store.lookup(parent, 0).unwrap()
        );
    }

    /// A set suspended to the shard's own tiers leaves there the page a fork
    /// is to copy, which no other set names any more.
    #[test]
    fn a_page_a_fire_copies_is_not_suspended_with_its_set() {
        let mut store = KvStore::new(8, nonce());
        store.set_page_size(4);
        let (tracker, parent, page, txn) = copied_of_a_set(&mut store);
        let sets = std::collections::HashSet::from([parent]);
        assert_eq!(store.vm_suspend(&sets), 0, "its copy is to be made");
        assert!(!tracker.stands_idle(Kv, page));
        settle(&mut store, txn);
        assert_eq!(store.vm_suspend(&sets), 1, "the copy is made");
        assert!(tracker.stands_idle(Kv, page));
    }

    /// A page only the cache holds, and the fire of a fork that copies it.
    fn copied_of_the_cache(store: &mut KvStore) -> (Arc<VmTracker>, u32, KvTxn) {
        let (tracker, parent, page, txn) = copied_of_a_set(store);
        store.keep_checkpoint(parent, 1, None);
        store.release_working_set(parent, store.retired_through());
        (tracker, page, txn)
    }

    /// A set, its one page, and the fire of a fork that copies it.
    fn copied_of_a_set(store: &mut KvStore) -> (Arc<VmTracker>, WorkingSetId, u32, KvTxn) {
        let tracker = Arc::new(VmTracker::new(16));
        store.attach_vm_tracker(Arc::clone(&tracker));
        let parent = store.create_shared_working_set();
        prefill(store, parent, &[7; 4], 4);
        let slots = store.slot_hashes(parent, 0, &[7; 4], 4).unwrap().unwrap();
        store.seal_rows(parent, 0, &slots, 4, &[]).unwrap();
        let page = store.lookup(parent, 0).unwrap();
        let child = store.fork(parent).unwrap();
        let mut granted = store.reserve_device_pages(1).unwrap();
        let ((from, _), txn) = realize_written_reserved(store, child, 0..1, &mut granted).unwrap();
        assert_eq!(from, [page.0]);
        (tracker, parent, page.0, txn.unwrap())
    }

    fn prefill(store: &mut KvStore, ws: WorkingSetId, tokens: &[u32], page: u32) {
        let pages = (tokens.len() as u64).div_ceil(u64::from(page));
        store.reserve(ws, pages).unwrap();
        let mut granted = store.reserve_device_pages(pages as usize).unwrap();
        store
            .ensure_backed_reserved(ws, pages, &mut granted)
            .unwrap();
        store.log_rows(ws, 0, &tokens.into()).unwrap();
        assert_eq!(store.fold(ws, u64::from(page), false).unwrap(), 1);
    }
}
