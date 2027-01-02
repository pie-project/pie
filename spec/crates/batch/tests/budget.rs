use batch::Capacity;

#[test]
fn reclaimable_space_is_still_resident() {
    let gib = 1 << 30;
    let mut account = Capacity {
        device: 1,
        committed_bytes: 10 * gib,
        limit_bytes: 12 * gib,
        releasable_bytes: 3 * gib,
        release_unit_bytes: gib,
        available_submissions: 1,
        eviction_requests: vec![],
    };
    assert_eq!(account.debt_bytes(), 0);
    account.limit_bytes = 8 * gib;
    assert_eq!(account.debt_bytes(), 2 * gib);
    account.committed_bytes -= gib;
    assert_eq!(account.debt_bytes(), gib);
    account.committed_bytes -= gib;
    assert_eq!(account.debt_bytes(), 0);
}
