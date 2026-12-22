//! A released set keeps the copy a lookup finds: equal pages kept again hold nothing more.

use super::*;

#[test]
fn more_equal_copies_than_an_index_holds_keep_one_round_after_round() {
    let mut store = KvStore::new(16, h(80));
    store.set_keeps(true);
    let tokens = prompt(80, 2);
    for _ in 0..3 {
        let sets: Vec<_> = (0..4).map(|_| store.create_shared_working_set()).collect();
        sets.iter().for_each(|&ws| sealed(&mut store, ws, &tokens));
        let keys = keys_ahead(&store, sets[0], 0, &tokens);
        sets.into_iter()
            .for_each(|ws| store.release_working_set(ws, store.current_epoch()));
        assert_eq!(store.available_pages(), 14, "one copy kept");
        assert_eq!(store.cached_run_any_tier(&keys).len(), 2, "and found");
    }
}

#[test]
fn a_head_kept_apart_is_the_copy_a_prompt_finds_on_any_tier() {
    let mut store = KvStore::new_with_swap(8, 8, 0, h(82));
    store.set_page_size(16);
    let owner = ProcessId::from_u128(82);
    let tokens = prompt(82, 4);
    let probe = store.create_shared_working_set();
    let keys = keys_ahead(&store, probe, 0, &tokens);
    sealed_and_gone(&mut store, &tokens[..32], owner);
    let txn = store.prepare_demote(8, |_| 1).unwrap().unwrap();
    store.commit_suspend(txn).unwrap();
    // Sealed apart on the device with two more; the first two split off as the host copy.
    sealed_and_gone(&mut store, &tokens, owner);
    let entries = vec![(owner, Some(32), 1)];
    store.reclaim_cache(2, Steps { entries });
    store.retire_idle();
    assert_eq!(store.available_pages(), 8, "the whole device copy goes");
    assert_eq!(store.cached_run_any_tier(&keys).len(), 2, "host head found");
}
