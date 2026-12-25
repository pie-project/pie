//! Equal pages kept again take over the entry that holds them: nothing more is held.

use super::*;

#[test]
fn every_kept_copy_of_a_first_page_stays_found_round_after_round() {
    let mut store = KvStore::new(64, h(80));
    let branch = |i: u32| [prompt(80, 1), prompt(90 + i, 1)].concat();
    let probe = store.create_shared_working_set();
    for _ in 0..3 {
        (0..6).for_each(|i| sealed_and_gone(&mut store, &branch(i), ProcessId::from_u128(80)));
        assert_eq!(store.available_pages(), 52, "six copies kept, once");
        assert_eq!(store.cache.len(), 6, "one entry each");
        for i in 0..6 {
            let keys = keys_ahead(&store, probe, 0, &branch(i));
            assert_eq!(store.cached_run_any_tier(&keys).len(), 2, "copy {i} found");
        }
    }
}

#[test]
fn an_entry_with_a_stronger_row_stands_when_equal_pages_are_kept() {
    use crate::policy::retention::{Installed, Table, install};
    let _lock = crate::policy::schedule::TEST_LOCK.blocking_write();
    let (a, c) = (ProcessId::from_u128(0xa2048), ProcessId::from_u128(0xc2048));
    install(Some(Table::new([(a, vec![(None, 1 << 40)])].into(), None)));
    let mut store = KvStore::new(16, h(84));
    sealed_and_gone(&mut store, &prompt(84, 2), a);
    sealed_and_gone(&mut store, &prompt(84, 2), c);
    let owners: Vec<_> = store.cache.values().map(|entry| entry.owner).collect();
    let key = Installed.key_at(owners[0], 0);
    install(None);
    assert_eq!((owners, key), (vec![Some(a)], 1 << 40), "A's entry stands");
}
