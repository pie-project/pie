//! The built-in inferlets: what serves pie's OpenAI / Anthropic / Gemini
//! interface they were built against. With them, the drivers of `drivers/`,
//! which serve those routes for a model whose program names one. With `test-policies`, also the
//! policies of `policies/`, for tests.
//!
//! `build.rs` does the compiling; this crate only holds the bytes.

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

/// Every driver of `drivers/`: what runs the API routes' turns for a model
/// whose program names it (`model(..., driver = "chatml")`).
pub fn drivers() -> &'static [Builtin] {
    DRIVERS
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
        assert_eq!(find("compat-openai").map(|b| b.name), Some("compat-openai"));
        assert!(
            ALL.iter().all(|b| b.source == SOURCE && SOURCE.len() == 16),
            "every built-in states the source fingerprint"
        );
        assert!(find("nobody").is_none());
        assert!(DRIVERS.iter().any(|b| b.name == "chatml"));
        assert!(
            DRIVERS.iter().all(|b| b.name != "chat"),
            "the library the drivers share is no driver"
        );
        for b in DRIVERS {
            assert!(
                b.component.starts_with(b"\0asm"),
                "{}: component is not wasm",
                b.name
            );
            assert_eq!(b.source, DRIVER_SOURCE);
            assert!(find(b.name).is_none(), "{} is no API route's name", b.name);
        }
    }
}
