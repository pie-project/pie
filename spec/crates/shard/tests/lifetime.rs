use shard::storage::lifetime::{Allocation, Evidence::*, UseId};

#[test]
fn admission_must_close_even_with_no_users() {
    let mut memory = Allocation::default();
    assert!(!memory.reusable());
    memory.retire();
    memory.retire();
    assert!(!memory.track(UseId(1)));
    assert!(memory.reusable());
}

#[test]
fn timeout_before_retirement_cannot_release_a_reader() {
    let mut memory = Allocation::default();
    let reader = UseId(1);
    assert!(memory.track(reader));
    memory.observe(reader, Unknown);
    memory.retire();
    assert!(!memory.reusable());
    memory.observe(reader, Stopped);
    assert!(memory.reusable());
}

#[test]
fn rollback_of_one_use_does_not_release_a_transfer() {
    let mut memory = Allocation::default();
    let (launch, transfer) = (UseId(1), UseId(2));
    assert!(memory.track(launch));
    assert!(memory.track(transfer));
    memory.retire();
    assert!(!memory.track(UseId(3)));
    memory.observe(launch, NeverSubmitted);
    memory.observe(launch, NeverSubmitted);
    memory.observe(transfer, Unknown);
    memory.observe(UseId(3), Stopped);
    assert!(!memory.reusable());
    memory.observe(transfer, Stopped);
    memory.observe(transfer, Unknown);
    assert!(memory.reusable());
}

#[test]
fn stale_evidence_cannot_release_a_reused_address() {
    let mut old = Allocation::default();
    assert!(old.track(UseId(1)));
    old.observe(UseId(1), Stopped);
    assert!(!old.reusable());
    old.retire();
    assert!(old.reusable());

    let mut new = Allocation::default();
    assert!(new.track(UseId(2)));
    new.retire();
    new.observe(UseId(1), Stopped);
    new.observe(UseId(1), NeverSubmitted);
    assert!(!new.reusable());
    new.observe(UseId(2), NeverSubmitted);
    assert!(new.reusable());
}
