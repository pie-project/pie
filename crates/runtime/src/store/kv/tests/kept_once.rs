//! A released set keeps the copy a lookup finds: equal pages kept again hold nothing more.

use super::*;

#[test]
fn every_kept_copy_of_a_first_page_stays_found_round_after_round() {
    let mut store = KvStore::new(64, h(80));
    let branch = |i: u32| [prompt(80, 1), prompt(90 + i, 1)].concat();
    let probe = store.create_shared_working_set();
    for _ in 0..3 {
        (0..6).for_each(|i| sealed_and_gone(&mut store, &branch(i), ProcessId::from_u128(80)));
        assert_eq!(store.available_pages(), 52, "six copies kept, once");
        for i in 0..6 {
            let keys = keys_ahead(&store, probe, 0, &branch(i));
            assert_eq!(store.cached_run_any_tier(&keys).len(), 2, "copy {i} found");
        }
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
