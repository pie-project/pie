//! The gate every device test passes first.

/// Whether a device answers for the test to run on. Without one the test
/// is skipped (it returns `false` after saying so), unless
/// `PIE_REQUIRE_GATES=1`, under which a missing device fails the test.
pub fn require_device() -> bool {
    if backend_cuda::device::present() {
        return true;
    }
    assert!(
        std::env::var("PIE_REQUIRE_GATES").as_deref() != Ok("1"),
        "PIE_REQUIRE_GATES=1 and no device answers"
    );
    eprintln!("skipping: no device answers (PIE_REQUIRE_GATES=1 fails the test instead)");
    false
}
