//! The built-in inferlets: `prefill`, which a worker runs for a pass another
//! offloaded to it. The API routes run a driver of `drivers/`, none of these.
//! With `test-policies`, also the policies of `policies/`, for tests.
//!
//! `build.rs` does the compiling, the drivers' of `drivers/` with them, which
//! pie reads from their files; this crate only holds the built-ins' bytes.

#[derive(Clone, Copy, Debug)]
pub struct Builtin {
    pub name: &'static str,
    pub component: &'static [u8],
    /// What it was built from, by content ([`SOURCE`]): the same in any
    /// tree of the same source, where `component`'s bytes are not.
    pub source: &'static str,
}

include!(concat!(env!("OUT_DIR"), "/builtins.rs"));

pub fn all() -> &'static [Builtin] {
    ALL
}

pub fn find(name: &str) -> Option<&'static Builtin> {
    ALL.iter().find(|b| b.name == name)
}

/// Every policy of `policies/`, `test-*` ones included, with the
/// `test-policies` feature (the policy hosts' tests'); none without. Pie
/// itself loads policies at run time (`daemon::paths::policy_component`).
pub fn policies() -> &'static [Builtin] {
    POLICIES
}

pub fn policy(name: &str) -> Option<&'static Builtin> {
    POLICIES.iter().find(|b| b.name == name)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_builtin_is_a_named_component() {
        let mut names: Vec<&str> = ALL.iter().map(|b| b.name).collect();
        names.sort_unstable();
        names.dedup();
        assert_eq!(names.len(), ALL.len(), "duplicate names");
        for b in ALL {
            assert!(
                b.component.starts_with(b"\0asm"),
                "{}: component is not wasm",
                b.name
            );
        }
        assert_eq!(find("prefill").map(|b| b.name), Some("prefill"));
        assert!(
            ALL.iter().all(|b| b.source == SOURCE && SOURCE.len() == 16),
            "every built-in states the source fingerprint"
        );
        assert!(find("nobody").is_none());
    }

    #[test]
    fn every_driver_is_built_where_a_checkout_finds_it() {
        if ALL.is_empty() {
            return; // PIE_BUILTINS=skip
        }
        let root = concat!(env!("CARGO_MANIFEST_DIR"), "/../../drivers");
        let mut drivers = 0;
        for entry in std::fs::read_dir(root).unwrap().flatten() {
            let Ok(manifest) = std::fs::read_to_string(entry.path().join("Cargo.toml")) else {
                continue;
            };
            let name = entry.file_name().into_string().unwrap();
            let built = format!("{root}/target/wasm32-wasip3/release/{name}.wasm");
            if !manifest.contains("cdylib") {
                // The library the drivers share.
                assert!(
                    !std::path::Path::new(&built).exists(),
                    "{name} is no driver"
                );
                continue;
            }
            let component = std::fs::read(&built).unwrap_or_else(|e| panic!("{built}: {e}"));
            assert!(component.starts_with(b"\0asm\x0d\0\x01\0"), "{built}");
            assert!(find(&name).is_none(), "{name} is no API route's name");
            drivers += 1;
        }
        assert!(drivers > 0);
    }
}
