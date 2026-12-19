//! A host whose executable is not pie's states its `share/pie`, and pie then
//! looks there alone. A process of its own: the statement is the process's.

use daemon::paths;

#[test]
fn a_stated_share_dir_is_the_only_one() {
    assert!(
        paths::share_dirs("policies")[0].ends_with("share/pie/policies"),
        "an install's, beside the executable, comes first"
    );

    let share = tempfile::tempdir().unwrap();
    let policies = share.path().join("policies");
    std::fs::create_dir(&policies).unwrap();
    std::fs::write(policies.join("default.wasm"), b"\0asm").unwrap();
    paths::set_share_dir(share.path());

    assert_eq!(paths::share_dirs("policies"), [policies]);
    assert_eq!(paths::policy_component("default.wasm").unwrap(), b"\0asm");
    let why = paths::policy_component("fair.wasm")
        .unwrap_err()
        .to_string();
    let missing = share.path().join("policies").join("fair.wasm");
    assert!(
        why.contains(&format!("none of {} (", missing.display())),
        "{why}"
    );
}
