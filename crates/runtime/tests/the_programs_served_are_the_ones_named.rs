//! The programs a process serves are read where it is told: `PIE_MODELS_DIR`
//! in place of the models shipped with pie, `[runtime] models_dir` over
//! them; and its log says which. Each case runs this binary again with the
//! variable set, as a process is started with it.

use std::path::{Path, PathBuf};
use std::process::Command;

use runtime::catalog;

fn copy(from: &Path, to: &Path) {
    std::fs::create_dir_all(to).unwrap();
    for entry in std::fs::read_dir(from).unwrap().flatten() {
        let path = entry.path();
        if path.is_dir() {
            copy(&path, &to.join(entry.file_name()));
        } else {
            std::fs::copy(&path, to.join(entry.file_name())).unwrap();
        }
    }
}

/// This binary's case `case`, run with `PIE_MODELS_DIR` naming `models` and
/// `PIE_TEST_OVER` naming `over`.
fn run(case: &str, models: &Path, over: &Path) {
    let out = Command::new(std::env::current_exe().unwrap())
        .args([case, "--exact", "--ignored", "--nocapture"])
        .env("PIE_MODELS_DIR", models)
        .env("PIE_TEST_OVER", over)
        .output()
        .unwrap();
    assert!(
        out.status.success() && String::from_utf8_lossy(&out.stdout).contains("1 passed"),
        "{case}: {}{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
}

#[test]
fn the_programs_served_are_the_ones_named() {
    let checkout = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models");
    let entry = std::fs::read_to_string(checkout.join("qwen35_tiny.poem")).unwrap();
    let home = tempfile::tempdir().unwrap();
    // A models directory of its own, holding an entry pie ships none of.
    let named = home.path().join("models");
    copy(&checkout, &named);
    std::fs::write(named.join("named_only.poem"), &entry).unwrap();
    // An overlay over it, holding another.
    let over = home.path().join("over");
    std::fs::create_dir(&over).unwrap();
    std::fs::write(over.join("overlaid_only.poem"), &entry).unwrap();
    run("named", &named, &over);
    // A directory named that holds none.
    let empty = home.path().join("empty");
    std::fs::create_dir(&empty).unwrap();
    run("named_empty", &empty, &over);
}

fn named_dir(var: &str) -> PathBuf {
    std::env::var_os(var)
        .unwrap_or_else(|| panic!("run by the_programs_served_are_the_ones_named, {var} set"))
        .into()
}

#[test]
#[ignore = "run by the_programs_served_are_the_ones_named"]
fn named() {
    let (named, over) = (named_dir("PIE_MODELS_DIR"), named_dir("PIE_TEST_OVER"));
    catalog::require().unwrap();
    assert!(catalog::entries().iter().any(|stem| stem == "named_only"));
    catalog::open_spec("named_only").unwrap();
    assert_eq!(
        catalog::programs_source(),
        format!("programs from {}", named.display())
    );

    // The overlay's entry is served once it is laid, and named in the log.
    assert!(catalog::open_spec("overlaid_only").is_err());
    catalog::set_overlay_dir(Some(&over)).unwrap();
    catalog::open_spec("overlaid_only").unwrap();
    catalog::open_spec("named_only").unwrap();
    assert_eq!(
        catalog::programs_source(),
        format!(
            "programs from {}, {} over them",
            named.display(),
            over.display()
        )
    );
}

/// A directory named that holds none is refused by its name, not passed over
/// for another.
#[test]
#[ignore = "run by the_programs_served_are_the_ones_named"]
fn named_empty() {
    let empty = named_dir("PIE_MODELS_DIR");
    let why = catalog::require().unwrap_err().0;
    assert!(why.contains(&empty.display().to_string()), "{why}");
    assert!(why.contains("PIE_MODELS_DIR"), "{why}");
}
