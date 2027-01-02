use spec_macros::spec;

#[spec("Only even inputs succeed.")]
#[requires("The caller supplies a positive number.")]
#[requires(n > 0)]
#[ensures("Odd inputs give None.")]
#[ensures(|out| out.is_some() == n.is_multiple_of(2))]
fn half(n: u32) -> Option<u32> {
    if n % 2 == 1 {
        return None;
    }
    Some(n / 2)
}

#[test]
fn prose_and_predicates_can_share_a_signature() {
    assert_eq!(half(4), Some(2));
    assert_eq!(half(3), None);
}

#[test]
#[should_panic(expected = "n > 0")]
fn typed_preconditions_still_run() {
    half(0);
}

#[test]
#[should_panic(expected = "postcondition failed")]
fn typed_postconditions_still_run() {
    #[spec]
    #[ensures(|out| *out > 0)]
    fn broken() -> i32 {
        0
    }
    broken();
}
