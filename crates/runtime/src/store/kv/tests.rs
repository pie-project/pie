use std::collections::HashSet;

use super::KvStore;
use super::hash::Hash256;
use super::page_table::{
    KvPageBacking, KvPageTable, PhysicalKvPageId, PublishedPage, WorkingSetId,
};
use super::write::{KvPreparedWrite, PageCommit};
use crate::inferlet::process::ProcessId;
use crate::policy::retention::Keys;

mod kept_once;

/// Keys that let every entry go: the runtime's to drop as its room is wanted.
fn floor(_: Option<ProcessId>) -> i64 {
    crate::policy::retention::DEFAULT_KEY
}

fn h(seed: u32) -> Hash256 {
    let mut out = [0u8; 32];
    out[..4].copy_from_slice(&seed.to_le_bytes());
    out
}

fn page(id: u32) -> PublishedPage {
    PublishedPage {
        id: PhysicalKvPageId(id),
        token_hashes: Vec::new(),
        page_hash: Some(h(id)),
    }
}

fn pages(range: std::ops::Range<u32>) -> Vec<PublishedPage> {
    range.map(page).collect()
}

fn publish(table: &mut KvPageTable, ws: WorkingSetId, range: std::ops::Range<u32>) {
    let count = (range.end - range.start) as u64;
    table.reserve(ws, count).unwrap();
    table.publish_appended(ws, pages(range)).unwrap();
}

fn ids(table: &KvPageTable, ws: WorkingSetId) -> Vec<u32> {
    table.flatten(ws).unwrap().iter().map(|p| p.0).collect()
}

fn sorted(mut v: Vec<PhysicalKvPageId>) -> Vec<u32> {
    v.sort();
    v.into_iter().map(|p| p.0).collect()
}

#[test]
fn tests_every_case() {
    fork_shares_prefix_and_diverges_into_children();
    release_reclaims_exclusive_suffix_but_keeps_shared_prefix();
    a_suspend_past_host_swap_spills_to_disk_and_restores_whole();
    a_page_seals_under_a_key_that_names_its_prefix();
    a_working_set_maps_in_what_another_sealed();
    idle_cache_goes_to_the_host_and_comes_back_on_a_hit();
    an_exited_owner_holds_its_kv_until_its_working_set_is_released();
    new_weights_find_no_page_the_old_ones_sealed();
}

/// A reload in place rekeys the cache: what the old weights sealed is
/// dropped, and the same tokens key otherwise under the new ones.
fn new_weights_find_no_page_the_old_ones_sealed() {
    let mut store = KvStore::new(16, h(41));
    let tokens: Vec<u32> = (0..40).map(|t| 1300 + t).collect();
    let owner = ProcessId::from_u128(41);
    sealed_and_gone(&mut store, &tokens, owner);
    let reader = store.create_shared_working_set();
    let old = keys_ahead(&store, reader, 0, &tokens);
    assert_eq!(store.cached_run(&old).len(), 2);
    assert_eq!(store.live_working_sets(), 1);
    store.release_working_set(reader, store.current_epoch());
    assert_eq!(store.live_working_sets(), 0);

    assert_eq!(store.rekey(h(42)), 2, "the two kept pages go back");
    assert_eq!(store.available_pages(), 16);
    assert!(store.cached_working_sets().is_empty());
    assert!(store.cached_run(&old).is_empty());
    let reader = store.create_shared_working_set();
    let new = keys_ahead(&store, reader, 0, &tokens);
    assert_ne!(
        new, old,
        "the same tokens key otherwise under the new weights"
    );
    assert!(store.cached_run(&new).is_empty());
    store.release_working_set(reader, store.current_epoch());

    sealed_and_gone(&mut store, &tokens, owner);
    assert_eq!(store.cached_run(&new).len(), 2);
    assert!(store.cached_run(&old).is_empty());
}

/// Retention entries as `(owner, upto, key)`; a position no entry covers is 0.
#[derive(Clone, Default)]
struct Steps {
    entries: Vec<(ProcessId, Option<u64>, i64)>,
}

impl Keys for Steps {
    fn key_at(&self, owner: Option<ProcessId>, at: u64) -> i64 {
        self.entries
            .iter()
            .filter(|(of, upto, _)| Some(*of) == owner && upto.is_none_or(|upto| at < upto))
            .map(|&(_, _, key)| key)
            .max()
            .unwrap_or(0)
    }

    fn steps(&self, owner: ProcessId) -> Vec<u64> {
        self.entries
            .iter()
            .filter(|(of, _, _)| *of == owner)
            .filter_map(|&(_, upto, _)| upto)
            .collect()
    }
}

fn fork_shares_prefix_and_diverges_into_children() {
    let mut t = KvPageTable::new();
    let a = t.create_working_set();
    publish(&mut t, a, 0..5);
    let b = t.fork(a).unwrap();
    publish(&mut t, a, 5..7);
    publish(&mut t, b, 100..102);
    assert_eq!(ids(&t, a), vec![0, 1, 2, 3, 4, 5, 6]);
    assert_eq!(ids(&t, b), vec![0, 1, 2, 3, 4, 100, 101]);
    assert_eq!(t.node_count(), 3);
    let root_of_a = t.node_parent(t.terminal(a).unwrap().unwrap()).unwrap();
    let root_of_b = t.node_parent(t.terminal(b).unwrap().unwrap()).unwrap();
    assert_eq!(root_of_a, root_of_b);
}

fn release_reclaims_exclusive_suffix_but_keeps_shared_prefix() {
    let mut t = KvPageTable::new();
    let a = t.create_working_set();
    publish(&mut t, a, 0..5);
    let c = t.fork(a).unwrap();
    publish(&mut t, a, 5..10); // a's exclusive suffix
    let freed = t.release_working_set(a);
    assert_eq!(sorted(freed), vec![5, 6, 7, 8, 9]);
    assert_eq!(ids(&t, c), vec![0, 1, 2, 3, 4]);
    let freed = t.release_working_set(c);
    assert_eq!(sorted(freed), vec![0, 1, 2, 3, 4]);
    assert_eq!(t.node_count(), 0);
}

fn pc(seed: u32) -> PageCommit {
    PageCommit {
        token_hashes: Vec::new(),
        page_hash: Some(h(seed)),
    }
}

fn prepare_write(store: &mut KvStore, ws: WorkingSetId, indexes: &[u64]) -> KvPreparedWrite {
    let need = store.write_demand(ws, indexes).unwrap();
    let mut granted = store.reserve_device_pages(need).unwrap();
    store
        .prepare_write_reserved(ws, indexes, &mut granted)
        .unwrap()
}

fn publish_prepared(store: &mut KvStore, prepared: KvPreparedWrite, commits: &[PageCommit]) {
    let seq = store.publish_prepared(prepared, commits).unwrap();
    store.settle(seq);
}

fn commit_fresh(
    store: &mut KvStore,
    ws: WorkingSetId,
    n: u64,
    epoch: u64,
) -> Vec<PhysicalKvPageId> {
    let start = store.page_len(ws).unwrap();
    store.reserve(ws, n).unwrap();
    let indexes: Vec<u64> = (start..start + n).collect();
    let prepared = prepare_write(store, ws, &indexes);
    let ids: Vec<PhysicalKvPageId> = prepared.targets().iter().map(|t| t.dst()).collect();
    let commits: Vec<PageCommit> = (0..n as u32).map(|i| pc(1000 + i)).collect();
    let _ = epoch;
    publish_prepared(store, prepared, &commits);
    ids
}

fn prompt(seed: u32, pages: u64) -> Vec<u32> {
    (0..pages as u32 * 16).map(|t| seed * 10_000 + t).collect()
}

fn sealed(store: &mut KvStore, ws: WorkingSetId, tokens: &[u32]) {
    commit_opaque(store, ws, tokens.len() as u64 / 16);
    seal(store, ws, 0, tokens);
}

fn kept_and_gone(store: &mut KvStore, seed: u32, pages: u64, owner: ProcessId) -> Vec<u32> {
    let tokens = prompt(seed, pages);
    let ws = store.create_shared_working_set();
    sealed(store, ws, &tokens);
    store.keep_checkpoint(ws, pages, Some(owner));
    store.release_working_set(ws, store.current_epoch());
    store.retire_idle();
    tokens
}

/// Conversations that open with one template page and each sealed their own
/// copy of it, as a model resumed from checkpoints of its state alone does:
/// every one still kept is found whole, however many came after it, and
/// one dropped is found no more.
#[test]
fn every_kept_prefix_is_found_past_a_page_all_share() {
    let mut store = KvStore::new(64, h(43));
    let conversation = |seed: u32| [prompt(1, 1), prompt(100 + seed, 2)].concat();
    for seed in 0..10 {
        sealed_and_gone(
            &mut store,
            &conversation(seed),
            ProcessId::from_u128(u128::from(seed) + 1),
        );
    }
    for seed in 0..10 {
        assert_eq!(on_device(&mut store, &conversation(seed)), 3, "{seed}");
    }
    // One that leaves a kept run partway is found as far as it agrees.
    let branched = [&conversation(4)[..32], &prompt(200, 1)].concat();
    assert_eq!(on_device(&mut store, &branched), 2);

    let kept = store.cached_working_sets().len();
    assert!(store.reclaim_cache(3, floor) >= 3);
    assert!(store.cached_working_sets().len() < kept);
    let found = |store: &mut KvStore, seed| on_device(store, &conversation(seed));
    assert!(found(&mut store, 0) < 3, "the oldest was dropped");
    assert_eq!(found(&mut store, 9), 3);
}

fn on_device(store: &mut KvStore, tokens: &[u32]) -> usize {
    let probe = store.create_shared_working_set();
    let keys = keys_ahead(store, probe, 0, tokens);
    store.release_working_set(probe, store.current_epoch());
    let run = store.cached_run(&keys);
    store.table.resident_run(&run)
}

fn a_suspend_past_host_swap_spills_to_disk_and_restores_whole() {
    let mut store = KvStore::new_with_swap(4, 1, 2, h(42));
    let ws = store.create_shared_working_set();
    let before = commit_fresh(&mut store, ws, 3, 1);
    let sets = HashSet::from([ws]);
    let Some(txn) = store.prepare_suspend(&sets, floor).unwrap() else {
        panic!("three private resident pages suspend");
    };
    let tiers: Vec<_> = txn
        .copy_plans()
        .iter()
        .map(|(tier, gpu, _)| (*tier, gpu.len()))
        .collect();
    use ::engine::transfer::MemoryDomain::{HostPinned, LocalDisk};
    assert_eq!(tiers, [(HostPinned, 1), (LocalDisk, 2)]);
    assert_eq!(store.commit_suspend(txn).unwrap(), 3);
    assert_eq!(
        (
            store.host_swap_available(),
            store.disk_swap_available(floor)
        ),
        (0, 0)
    );
    store.retire_idle();

    let mut granted = store.reserve_device_pages(3).unwrap();
    let txn = store.prepare_restore(&sets, &mut granted).unwrap();
    assert_eq!(store.commit_restore(txn).unwrap(), 3);
    assert_eq!(
        (
            store.host_swap_available(),
            store.disk_swap_available(floor)
        ),
        (1, 2)
    );
    assert_eq!(
        (0..3).filter(|&i| store.lookup(ws, i).is_ok()).count(),
        before.len()
    );
}

fn seal(store: &mut KvStore, ws: WorkingSetId, start: u64, tokens: &[u32]) -> u32 {
    match store.slot_hashes(ws, start, tokens, 16).unwrap() {
        Some(slots) => store.seal_rows(ws, start, &slots, 16).unwrap(),
        None => 0,
    }
}

fn keys_ahead(store: &KvStore, ws: WorkingSetId, start: u64, tokens: &[u32]) -> Vec<Hash256> {
    let slots = store.slot_hashes(ws, start, tokens, 16).unwrap().unwrap();
    store.page_keys(ws, start, &slots, 16).unwrap().unwrap()
}

#[test]
fn a_logged_partial_or_decode_prefix_keys_the_same_as_one_pass() {
    use crate::policy::share::tenant_of;
    let mut store = KvStore::new(32, h(15));
    store.set_page_size(16);
    let tokens: Vec<u32> = (0..64).collect();
    let fresh = store.create_working_set();
    store.share(fresh, tenant_of("a")).unwrap();
    let expected = keys_ahead(&store, fresh, 0, &tokens);
    for (scope, shares) in [(Some("a"), true), (Some("b"), false), (None, false)] {
        let ws = store.create_working_set();
        if let Some(tenant) = scope {
            store.share(ws, tenant_of(tenant)).unwrap();
        }
        commit_opaque(&mut store, ws, 4);
        store.log_rows(ws, 0, &tokens[..20]).unwrap();
        store.fold(ws, 20, false).unwrap();
        for start in [20, 48, 53] {
            store.log_rows(ws, 20, &tokens[20..start]).unwrap();
            store.fold(ws, start as u64, true).unwrap();
            let keys = keys_ahead(&store, ws, start as u64, &tokens[start..]);
            assert_eq!(keys == expected, shares);
            assert_eq!(store.table.sealed_prefix(ws).unwrap(), 1);
        }
        let seq = store.log_begin(ws, 50).unwrap();
        assert!(store.chain_root(ws, 53, 16).unwrap().is_none());
        store.log_end(ws, seq, None).unwrap();
        store.truncate(ws, 50).unwrap();
        let mut changed = tokens.clone();
        changed[50] += 1;
        store.log_rows(ws, 50, &changed[50..53]).unwrap();
        store.fold(ws, 53, true).unwrap();
        let keys = keys_ahead(&store, ws, 53, &changed[53..]);
        let from_zero = keys_ahead(&store, ws, 0, &changed);
        assert_eq!(keys, from_zero);
        assert_ne!(keys, expected);
    }
}

fn commit_opaque(store: &mut KvStore, ws: WorkingSetId, n: u64) {
    let start = store.page_len(ws).unwrap();
    store.reserve(ws, n).unwrap();
    let indexes: Vec<u64> = (start..start + n).collect();
    let prepared = prepare_write(store, ws, &indexes);
    let commits: Vec<PageCommit> = (0..n)
        .map(|_| PageCommit {
            token_hashes: Vec::new(),
            page_hash: None,
        })
        .collect();
    publish_prepared(store, prepared, &commits);
}

fn a_page_seals_under_a_key_that_names_its_prefix() {
    let mut store = KvStore::new(16, h(15));
    let tokens: Vec<u32> = (0..40).map(|t| 500 + t).collect();
    let fresh = |store: &mut KvStore| {
        let ws = store.create_shared_working_set();
        commit_opaque(store, ws, 3);
        ws
    };
    let keys = |store: &KvStore, ws| {
        (0..3)
            .map(|index| store.page_hash_at(ws, index).unwrap())
            .collect::<Vec<_>>()
    };
    let whole = fresh(&mut store);
    assert_eq!(seal(&mut store, whole, 0, &tokens), 2);
    let [first, second, partial] = keys(&store, whole)[..] else {
        unreachable!()
    };
    assert!(first.is_some() && second.is_some() && partial.is_none());
    assert_eq!(store.sealed_in(whole, 0..3).unwrap(), [0, 1]);

    let cut = fresh(&mut store);
    assert_eq!(seal(&mut store, cut, 0, &tokens[..20]), 1);
    assert_eq!(seal(&mut store, cut, 20, &tokens[20..]), 1);
    assert_eq!(
        keys(&store, cut),
        keys(&store, whole),
        "cut fires seal the same keys"
    );

    let other = fresh(&mut store);
    let mut changed = tokens.clone();
    changed[3] += 1;
    seal(&mut store, other, 0, &changed);
    assert_ne!(
        keys(&store, other)[1],
        keys(&store, whole)[1],
        "a page names its prefix"
    );

    // A slot before the rows that is not hashed keys nothing after it.
    let opaque = fresh(&mut store);
    assert_eq!(seal(&mut store, opaque, 16, &tokens[16..32]), 0);
}

/// What a released set leaves idle is counted by the next to ask, though a
/// count was taken a moment before: a pool said to be full past its work has
/// new work held back from it.
#[test]
fn a_set_released_is_counted_reclaimable_at_once() {
    let mut store = KvStore::new(8, [7u8; 32]);
    store.set_keeps(true);
    let asked = |store: &KvStore| {
        // Past what the last count's own walk makes it stand.
        std::thread::sleep(std::time::Duration::from_millis(5));
        store.reclaimable_cache_pages()
    };
    assert_eq!(asked(&store), 0);
    kept_and_gone(&mut store, 1, 3, ProcessId::new_v4());
    assert_eq!(asked(&store), 3);
}

fn sealed_and_gone(store: &mut KvStore, tokens: &[u32], owner: ProcessId) {
    store.set_keeps(true);
    let ws = store.create_shared_working_set();
    store.set_owner(ws, owner).unwrap();
    commit_opaque(store, ws, (tokens.len() as u64).div_ceil(16));
    seal(store, ws, 0, tokens);
    store.release_working_set(ws, store.current_epoch());
    store.retire_idle();
}

fn a_working_set_maps_in_what_another_sealed() {
    let mut store = KvStore::new(16, h(20));
    let tokens: Vec<u32> = (0..64).map(|t| 400 + t).collect();
    sealed_and_gone(&mut store, &tokens, ProcessId::from_u128(8));
    let held = 16 - store.available_pages() as u64;
    assert_eq!(held, 4);

    let ws = store.create_shared_working_set();
    store.reserve(ws, 5).unwrap();
    let keys = keys_ahead(&store, ws, 0, &tokens);
    let run = store.cached_run(&keys);
    assert_eq!(run.len(), 4);
    assert_eq!(
        store.attach_run(ws, &run, 3).unwrap(),
        3,
        "short of the limit"
    );
    assert_eq!(store.mapped_len(ws).unwrap(), 3);
    assert_eq!(store.page_len(ws).unwrap(), 5, "the reservation stays");
    assert_eq!(store.available_pages(), 12, "nothing allocated");
    let theirs: Vec<_> = run[..3]
        .iter()
        .zip(&keys)
        .map(|(&at, &key)| store.sealed_page_at(at, key).unwrap())
        .collect();
    assert_eq!(store.flat_table(ws).unwrap(), theirs.as_slice());
    // What follows chains on what was mapped in, as on the sealer's.
    let keys_after = keys_ahead(&store, ws, 48, &tokens[48..]);
    assert_eq!(keys_after, keys);
    // Mapping freezes nothing: the set has folded what its passes state.
    assert_eq!(store.folded(ws).unwrap(), 0);
    assert!(store.folded_exact(ws).unwrap());
    // A write into a mapped-in page copies it, and every mapped page
    // after it.
    assert!(!store.privately_writable(ws, 2).unwrap());
    assert_eq!(store.write_demand(ws, &[2]).unwrap(), 1);
    assert_eq!(store.write_demand(ws, &[1]).unwrap(), 2);
    assert_eq!(store.write_demand(ws, &[3]).unwrap(), 1, "a fresh page");
}

fn idle_cache_goes_to_the_host_and_comes_back_on_a_hit() {
    let mut store = KvStore::new_with_swap(8, 8, 0, h(31));
    let owner = ProcessId::from_u128(21);
    let tokens = kept_and_gone(&mut store, 12, 3, owner);
    let txn = store
        .prepare_demote(8, |_| 1)
        .unwrap()
        .expect("three cache-only pages");
    assert_eq!(txn.page_count(), 3);
    assert_eq!(
        store.reclaim_cache(1, |_| 0),
        0,
        "a group in a move is not dropped"
    );
    assert_eq!(store.commit_suspend(txn).unwrap(), 3);
    store.retire_idle();
    assert_eq!(store.available_pages(), 8);
    assert_eq!(on_device(&mut store, &tokens), 0);
    assert_eq!(
        store.reclaim_cache(1, |_| 0),
        0,
        "nothing on the device to free"
    );

    // A hit: the run in any tier comes up, held until it is mapped in.
    let reader = store.create_shared_working_set();
    let keys = keys_ahead(&store, reader, 0, &tokens);
    let run = store.cached_run_any_tier(&keys);
    assert_eq!((run.len(), store.below_device(&run)), (3, 3));
    let mut granted = store.reserve_device_pages(3).unwrap();
    let txn = store
        .prepare_promote(&run, &mut granted)
        .unwrap()
        .expect("pages below the device");
    let pin = store.commit_promote(txn).unwrap();
    assert_eq!(on_device(&mut store, &tokens), 3);
    let run = store.cached_run(&keys);
    assert_eq!(store.attach_run(reader, &run, 3).unwrap(), 3);
    store.release_reader(pin);
    store.release_working_set(reader, store.current_epoch());
    store.retire_idle();
    assert_eq!(store.reclaim_cache(1, |_| 0), 3);
    assert_eq!(store.available_pages(), 8);
}

/// A process's last fire settles after it exits, and only then is what it
/// leaves cached: until its working set is released the store still holds
/// its KV, so its rows are not reaped as a gone set's (a keep the policy
/// stated would be lost, and the cache it becomes keyed by default).
fn an_exited_owner_holds_its_kv_until_its_working_set_is_released() {
    let mut store = KvStore::new(8, h(35));
    store.set_keeps(true);
    let (owner, other) = (ProcessId::from_u128(25), ProcessId::from_u128(26));
    let tokens: Vec<u32> = (0..32).map(|t| 500 + t).collect();
    let ws = store.create_shared_working_set();
    store.set_owner(ws, owner).unwrap();
    commit_opaque(&mut store, ws, 2);
    seal(&mut store, ws, 0, &tokens);
    assert!(!store.owns_cache(owner), "nothing cached yet");
    assert!(store.holds_kv_of(owner), "its working set is still here");
    assert!(!store.holds_kv_of(other));
    store.release_working_set(ws, store.current_epoch());
    store.retire_idle();
    assert!(
        store.owns_cache(owner) && store.holds_kv_of(owner),
        "now cached"
    );
    assert_eq!(
        store.discard_cache(owner, crate::policy::By::Policy),
        2,
        "both pages"
    );
    assert!(!store.holds_kv_of(owner), "gone");
}

fn promoted(store: &mut KvStore, run: &[super::TriePageLocation]) {
    let mut granted = store.reserve_device_pages(store.below_device(run)).unwrap();
    let txn = store
        .prepare_promote(run, &mut granted)
        .unwrap()
        .expect("a promotion");
    let pin = store.commit_promote(txn).unwrap();
    store.release_reader(pin);
}

#[test]
/// A run a hit brought back from disk is on the device with its copies kept;
/// when the device wants their room its pages settle on them with nothing
/// copied, a restart finds them, and swap takes their slots when it must.
fn a_persisted_run_settles_on_disk_and_outlives_hits_and_restarts() {
    use super::hash::{chain_slots, page_hash};
    let seed = h(52);
    let tokens: Vec<Vec<Option<Hash256>>> =
        chain_slots(&seed, None, 0, &(300..312).collect::<Vec<_>>())
            .chunks(4)
            .map(|page| page.iter().map(|h| Some(*h)).collect())
            .collect();
    let keys: Vec<Hash256> = tokens.iter().map(|page| page_hash(page)).collect();
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("g0.journal");
    let store_for = || {
        let mut store = KvStore::new_with_swap(8, 0, 8, seed);
        store.set_page_size(4);
        store.set_keeps(true);
        store
    };

    let mut store = store_for();
    assert_eq!(store.keep_disk(&path, true).unwrap(), 0);
    let gpu = store.pool.try_alloc_n(3).unwrap();
    assert!(store.import_cached_at(
        &[],
        tokens.clone(),
        keys.clone(),
        gpu.into_iter().map(KvPageBacking::Resident).collect(),
    ));

    let txn = store
        .prepare_demote(8, |_| 0)
        .unwrap()
        .expect("three pages to copy");
    assert_eq!(txn.page_count(), 3);
    assert!(
        store.prepare_demote(8, |_| 0).unwrap().is_none(),
        "pages in a copy are copied once"
    );
    assert_eq!(store.commit_suspend(txn).unwrap(), 3);
    store.retire_idle();
    assert_eq!(store.persisted_pages(), 3);
    assert_eq!(store.disk_pool.available(), 5);
    let run = store.cached_run_any_tier(&keys);
    promoted(&mut store, &run);
    assert_eq!(store.persisted_pages(), 3, "a hit keeps the copies");
    assert!(
        store.prepare_demote(8, |_| 0).unwrap().is_none(),
        "copied already"
    );
    let run = store.cached_run_any_tier(&keys);
    assert_eq!(store.below_device(&run), 0, "the pages are on the device");

    assert_eq!(
        store.reclaim_cache(1, Steps::default()),
        1,
        "settled as far as is short"
    );
    assert_eq!(store.reclaim_cache(3, Steps::default()), 2);
    let run = store.cached_run_any_tier(&keys);
    assert_eq!(run.len(), 3, "the entry stays");
    assert_eq!(store.below_device(&run), 3, "settled on its copies");
    assert_eq!(store.disk_pool.available(), 5, "with nothing copied");
    assert_eq!(
        store.reclaim_cache(1, Steps::default()),
        0,
        "what is on disk alone frees no device page"
    );

    promoted(&mut store, &run);
    let run = store.cached_run_any_tier(&keys);
    assert_eq!(store.below_device(&run), 0, "a hit brings it back");
    assert_eq!(store.persisted_pages(), 3, "and keeps its copies");
    assert_eq!(store.disk_pool.available(), 5);
    drop(store);

    let mut store = store_for();
    assert_eq!(
        store.keep_disk(&path, true).unwrap(),
        3,
        "a restart finds it"
    );
    assert_eq!(store.make_swap_room(8, &floor), 8, "swap wins");
    assert_eq!(store.persisted_pages(), 0);
    drop(store);
    assert_eq!(store_for().keep_disk(&path, true).unwrap(), 0);
}

/// Sets fork, attach, grow, rewrite, are cut back and let go under fires in
/// flight, cache is kept, pinned, imported and reclaimed, at random: no page
/// is free while a fire that reads it is in flight (the model keeps each
/// fire's pages as it was handed out), and all of it comes back.
#[test]
fn no_page_is_free_while_a_fire_that_reads_it_is_in_flight() {
    const POOL: usize = 64;
    struct Kept;
    impl Keys for Kept {
        fn key_at(&self, _owner: Option<ProcessId>, at: u64) -> i64 {
            i64::from(at < 32)
        }
        // Keys that never change: the order is kept between reclaims.
        fn revision(&self) -> Option<u64> {
            Some(1)
        }
        fn changed_since(&self, _revision: u64) -> Option<Vec<ProcessId>> {
            Some(Vec::new())
        }
    }
    struct Fire {
        epoch: u64,
        reads: HashSet<PhysicalKvPageId>,
        pin: Option<super::ReaderPin>,
    }
    let mut did = [0u32; 11];
    for seed in 1..=8u64 {
        let mut at = seed;
        let mut below = move |n: usize| {
            at = at.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            (at >> 33) as usize % n
        };
        let mut store = KvStore::new(POOL as u32, h(70 + seed as u32));
        store.set_page_size(16);
        store.set_keeps(true);
        // Each set and the tokens of its pages, along one of three prompts.
        let mut sets: Vec<(WorkingSetId, Vec<u32>)> = Vec::new();
        let mut fires: Vec<Fire> = Vec::new();
        let mut fresh = 0u32;
        for step in 0..1500 {
            let op = below(did.len());
            let pick = below(sets.len().max(1));
            let room = store.available_pages();
            match op {
                // A new set on what is cached of a prompt.
                0 if sets.len() < 6 => {
                    let tokens = prompt(below(3) as u32, 6);
                    let ws = store.create_shared_working_set();
                    let keys = keys_ahead(&store, ws, 0, &tokens);
                    let run = store.cached_run(&keys);
                    let limit = 1 + below(6) as u64;
                    let held = store.attach_run(ws, &run, limit).unwrap() as usize;
                    sets.push((ws, tokens[..held * 16].to_vec()));
                }
                // Grows by a page or two along its prompt, or past it.
                1 if pick < sets.len() && room >= 2 && sets[pick].1.len() < 8 * 16 => {
                    let (ws, tokens) = &mut sets[pick];
                    let start = tokens.len();
                    let n = 1 + below(2);
                    let of = tokens
                        .first()
                        .map_or_else(|| below(3) as u32, |t| t / 10_000);
                    for page in start / 16..start / 16 + n {
                        let along = prompt(of, 6);
                        if below(4) > 0 && along.get(..start) == Some(&tokens[..start]) && page < 6
                        {
                            tokens.extend(&along[page * 16..(page + 1) * 16]);
                        } else {
                            fresh += 1;
                            tokens.extend((0..16).map(|t| 1_000_000 + fresh * 16 + t));
                        }
                    }
                    let first = start as u64 / 16;
                    let reserved = store.page_len(*ws).unwrap();
                    store
                        .reserve(*ws, (first + n as u64).saturating_sub(reserved))
                        .unwrap();
                    let indexes: Vec<u64> = (first..first + n as u64).collect();
                    let prepared = prepare_write(&mut store, *ws, &indexes);
                    let commits: Vec<PageCommit> = indexes
                        .iter()
                        .map(|_| PageCommit {
                            token_hashes: Vec::new(),
                            page_hash: None,
                        })
                        .collect();
                    publish_prepared(&mut store, prepared, &commits);
                    if below(4) > 0 {
                        seal(&mut store, *ws, start as u64, &tokens[start..]);
                    }
                }
                2 if sets.len() > 1 && fires.len() < 4 => {
                    let mut reads = HashSet::new();
                    for (ws, _) in &sets {
                        if below(2) == 0 {
                            reads.extend(store.flat_table(*ws).unwrap().iter().copied());
                        }
                    }
                    let epoch = store.begin_fire();
                    fires.push(Fire {
                        epoch,
                        reads,
                        pin: None,
                    });
                }
                3 if !fires.is_empty() => {
                    let fire = fires.swap_remove(below(fires.len()));
                    if let Some(pin) = fire.pin {
                        store.release_reader(pin);
                    }
                    store.settle(fire.epoch);
                }
                4 if pick < sets.len() && sets.len() < 6 => {
                    let (ws, tokens) = sets[pick].clone();
                    sets.push((store.fork(ws).unwrap(), tokens));
                }
                5 if pick < sets.len() && !sets[pick].1.is_empty() => {
                    let (ws, tokens) = &mut sets[pick];
                    tokens.truncate(below(tokens.len() / 16) * 16);
                    let freed = store.table.truncate(*ws, tokens.len() as u64, 16).unwrap();
                    store.recycle_backings(freed, store.current_epoch());
                    store.refresh_flat(*ws);
                }
                6 if pick < sets.len() => {
                    let (ws, _) = sets.swap_remove(pick);
                    store.release_working_set(ws, store.current_epoch());
                }
                // A prefix of it kept, a selection of its pages.
                7 if pick < sets.len() && !sets[pick].1.is_empty() => {
                    let (ws, tokens) = &sets[pick];
                    let pages = 1 + below(tokens.len() / 16) as u64;
                    store.keep_checkpoint(*ws, pages, Some(ProcessId::from_u128(below(3) as u128)));
                }
                8 => {
                    store.reclaim_cache(1 + below(12), Kept);
                    store.retire_idle();
                }
                // A fire reads a pinned run, let go as it is in flight.
                9 if fires.len() < 4 => {
                    let probe = store.create_shared_working_set();
                    let keys = keys_ahead(&store, probe, 0, &prompt(below(3) as u32, 6));
                    store.release_working_set(probe, store.current_epoch());
                    let run = store.cached_run(&keys);
                    if let Some((pin, ids)) = store.pin_resident(&run) {
                        let reads = ids.into_iter().collect();
                        let epoch = store.begin_fire();
                        let pin = if below(2) == 0 {
                            store.release_reader(pin);
                            None
                        } else {
                            Some(pin)
                        };
                        fires.push(Fire { epoch, reads, pin });
                    }
                }
                // Pages filed, their bytes read in, or a page written over.
                10 if room >= 2 && below(2) == 0 => {
                    use super::hash::{chain_slots, page_hash};
                    fresh += 1;
                    let rows: Vec<u32> = (0..32).map(|t| 2_000_000 + fresh * 32 + t).collect();
                    let slots: Vec<Vec<Option<Hash256>>> = chain_slots(&h(9), None, 0, &rows)
                        .chunks(16)
                        .map(|page| page.iter().map(|hash| Some(*hash)).collect())
                        .collect();
                    let keys = slots.iter().map(|page| page_hash(page)).collect();
                    let pages = store.reserve_device_pages(2).unwrap();
                    let backings = pages.into_iter().map(KvPageBacking::Resident).collect();
                    assert!(store.import_cached_at(&[], slots, keys, backings));
                }
                10 if pick < sets.len() && !sets[pick].1.is_empty() && room >= 1 => {
                    let (ws, tokens) = &mut sets[pick];
                    let last = tokens.len() / 16 - 1;
                    let prepared = prepare_write(&mut store, *ws, &[last as u64]);
                    let commits = [PageCommit {
                        token_hashes: Vec::new(),
                        page_hash: None,
                    }];
                    publish_prepared(&mut store, prepared, &commits);
                    fresh += 1;
                    tokens.truncate(last * 16);
                    tokens.extend((0..16).map(|t| 1_000_000 + fresh * 16 + t));
                }
                _ => continue,
            }
            did[op] += 1;
            let free = store.reserve_device_pages(store.available_pages()).unwrap();
            for id in &free {
                for fire in &fires {
                    assert!(
                        !fire.reads.contains(id),
                        "seed {seed} step {step} op {op}: {id:?} free, read by the fire at {}",
                        fire.epoch
                    );
                }
            }
            store.release_device_reservation(free);
        }
        for fire in fires {
            if let Some(pin) = fire.pin {
                store.release_reader(pin);
            }
            store.settle(fire.epoch);
        }
        for (ws, _) in sets {
            store.release_working_set(ws, store.current_epoch());
        }
        // What was filed last waits on the epoch after it.
        let last = store.begin_fire();
        store.settle(last);
        while store.reclaim_cache(POOL, Kept) > 0 {}
        store.retire_idle();
        assert_eq!(
            store.available_pages(),
            POOL,
            "seed {seed}: all of it comes back"
        );
    }
    assert!(did.iter().all(|&n| n > 200), "every move made: {did:?}");
}
