//! Equal content is kept once: repeating the same loads and writes ends where
//! the first did.

use super::*;

const CAPACITY: u32 = 64;

fn used(store: &KvStore) -> usize {
    CAPACITY as usize - store.available_pages()
}

/// Rows written after the `start` rows `ws` holds, as a pass writes them:
/// what the cache holds of them mapped in, the rest computed and sealed.
fn write_after(store: &mut KvStore, ws: WorkingSetId, start: u64, rows: &[u32]) {
    store.log_rows(ws, start, rows).unwrap();
    let keys = keys_ahead(store, ws, start, rows);
    let run = store.cached_run(&keys);
    let held = start / 16 + store.attach_run(ws, &run, keys.len() as u64).unwrap();
    if held < keys.len() as u64 {
        commit_opaque(store, ws, keys.len() as u64 - held);
        seal(store, ws, held * 16, &rows[(held * 16 - start) as usize..]);
    }
}

fn closed(store: &mut KvStore, ws: WorkingSetId) {
    store.release_working_set(ws, store.current_epoch());
    store.retire_idle();
}

#[test]
fn a_snapshot_loaded_twice_with_the_same_rows_after_keeps_one_copy() {
    let mut store = KvStore::new(CAPACITY, h(60));
    store.set_keeps(true);
    let tokens = prompt(6, 4);
    let (saved, after) = tokens.split_at(32);
    let ws = store.create_shared_working_set();
    write_after(&mut store, ws, 0, saved);
    let (pin, set) = store.export(ws).unwrap();
    store.release_reader(pin);
    closed(&mut store, ws);
    assert_eq!(used(&store), 2, "the saved set's pages, kept");

    let holder = ProcessId::from_u128(60);
    let mut each = Vec::new();
    for _ in 0..2 {
        let loaded = store.reserve_device_pages(2).unwrap();
        let backings = loaded.into_iter().map(KvPageBacking::Resident).collect();
        let ws = store.import(set.clone(), backings, "test", holder).unwrap();
        write_after(&mut store, ws, 32, after);
        closed(&mut store, ws);
        each.push(used(&store));
    }
    assert_eq!(each, [4, 4], "one copy loaded and written after");
}

#[test]
fn a_fork_kept_at_the_same_save_point_again_keeps_one_copy() {
    let mut store = KvStore::new(CAPACITY, h(61));
    store.set_keeps(true);
    let tokens = prompt(7, 33);
    // A set that shares nothing keeps only what a save point asks.
    let base = store.create_working_set();
    commit_opaque(&mut store, base, 32);
    store.log_rows(base, 0, &tokens[..511]).unwrap();
    seal(&mut store, base, 0, &tokens[..511]);
    let owner = ProcessId::from_u128(61);
    let mut each = Vec::new();
    for _ in 0..4 {
        let fork = store.fork(base).unwrap();
        store.reserve(fork, 1).unwrap();
        let prepared = prepare_write(&mut store, fork, &[31, 32]);
        let commits = [pc(0), pc(0)].map(|commit| PageCommit {
            page_hash: None,
            ..commit
        });
        publish_prepared(&mut store, prepared, &commits);
        store.log_rows(fork, 511, &tokens[511..521]).unwrap();
        // The copy of the page it wrote into seals from that page's start.
        seal(&mut store, fork, 496, &tokens[496..521]);
        store.keep_checkpoint(fork, 32, Some(owner));
        closed(&mut store, fork);
        each.push(used(&store));
    }
    assert_eq!(each, [33; 4], "the base's 32 pages and one kept save point");
}

#[test]
fn a_load_holds_kept_pages_pinned_only_while_a_set_reads_them() {
    let mut store = KvStore::new(CAPACITY, h(62));
    let tracker = std::sync::Arc::new(crate::store::vm::VmTracker::new(64));
    store.attach_vm_tracker(tracker.clone());
    store.set_keeps(true);
    let ws = store.create_shared_working_set();
    write_after(&mut store, ws, 0, &prompt(8, 1));
    let kept = store.lookup(ws, 0).unwrap();
    let (pin, set) = store.export(ws).unwrap();
    store.release_reader(pin);
    closed(&mut store, ws);
    let keys: Vec<_> = set.pages.iter().map_while(|page| page.key).collect();
    for (tenant, pin) in [("other", true), ("test", true), ("test", false)] {
        let shares = tenant == "test" && pin; // nor another tenant's nor one not pinned
        assert!(!pin || store.repin_kept(&keys).is_empty());
        let fresh = store.reserve_device_pages(1).unwrap();
        let backings = vec![KvPageBacking::Resident(fresh[0])];
        let loaded = store.import(set.clone(), backings, tenant, ProcessId::from_u128(62));
        store.unpin_kept(&keys);
        let loaded = loaded.unwrap();
        assert_eq!(store.lookup(loaded, 0).unwrap() == kept, shares);
        assert_eq!(tracker.pinned_kv(kept.0), shares, "pinned while read");
        closed(&mut store, loaded);
        assert!(!tracker.pinned_kv(kept.0), "closed, it may be discarded");
    }
}
