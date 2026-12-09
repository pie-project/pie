use crate::api::{ContractFor, DeviceBoot, Metal};

// `DeviceBoot` has more fields under `test-limits`: the update fills them.
#[cfg_attr(not(feature = "test-limits"), allow(clippy::needless_update))]
pub fn open(config_bytes: &[u8], contract_for: ContractFor) -> Result<Metal, String> {
    let doc: toml::Table = std::str::from_utf8(config_bytes)
        .map_err(|error| format!("the metal boot config is not utf-8: {error}"))?
        .parse()
        .map_err(|error| format!("the metal boot config is not TOML: {error}"))?;
    let profiles = dir(&doc, "profiles")?;
    let cache = dir(&doc, "cache")?;
    crate::diag::publish(&diagnostics(&doc)?);
    Ok(Metal::new(
        DeviceBoot {
            profiles,
            cache,
            measure: measure(&doc)?,
            ..DeviceBoot::default()
        },
        contract_for,
    ))
}

/// Compiles the Neural Engine programs a load of `artifact` (serving
/// `trace` by `contract`) on this Mac would compile, into the programs
/// directory under the engine cache `cache`, so that load finds them: the
/// profile resolved from this device's facts and the profiles under
/// `profiles`, as a load resolves it, and nothing run on the GPU. How many
/// programs the load runs; 0 where its profile and model give the Neural
/// Engine nothing.
pub fn prepare_neural_engine(
    trace: &poem_ir::Trace,
    contract: &checkpoint::contract::ModelContract,
    artifact: &std::path::Path,
    profiles: Option<&std::path::Path>,
    cache: Option<&std::path::Path>,
) -> Result<usize, String> {
    let device = crate::device::Context::bind().map_err(|why| why.to_string())?;
    let measured = crate::chip::measured(&device, crate::chip::perf_cores());
    let (chip, _) = crate::chip::resolve_keyed(device.name(), &measured, profiles);
    crate::ane::prepare(trace, contract, artifact, &chip, cache)
}

fn diagnostics(doc: &toml::Table) -> Result<crate::diag::Diagnostics, String> {
    let Some(words) = doc
        .get("metal")
        .and_then(toml::Value::as_table)
        .and_then(|metal| metal.get("diagnostics"))
    else {
        return Ok(crate::diag::Diagnostics::default());
    };
    let words = words.as_str().ok_or_else(|| {
        format!("[metal] diagnostics is a comma-separated word list, not {words}")
    })?;
    words
        .parse::<crate::diag::Diagnostics>()
        .map_err(|error| format!("[metal] diagnostics: {error}"))
}

/// `[metal] measure`: `false` skips every measurement a load would take
/// (`engine::rates::Measuring::Skip`); unstated, a load measures.
fn measure(doc: &toml::Table) -> Result<engine::rates::Measuring, String> {
    match doc
        .get("metal")
        .and_then(toml::Value::as_table)
        .and_then(|metal| metal.get("measure"))
    {
        None => Ok(engine::rates::Measuring::Time),
        Some(toml::Value::Boolean(measure)) => Ok(engine::rates::Measuring::of(*measure)),
        Some(other) => Err(format!("[metal] measure is true or false, not {other}")),
    }
}

/// `[metal] <key>`, a directory path; unstated or empty is `None`.
fn dir(doc: &toml::Table, key: &str) -> Result<Option<std::path::PathBuf>, String> {
    let Some(metal) = doc.get("metal").and_then(toml::Value::as_table) else {
        return Ok(None);
    };
    match metal.get(key) {
        None => Ok(None),
        Some(toml::Value::String(dir)) if dir.trim().is_empty() => Ok(None),
        Some(toml::Value::String(dir)) => Ok(Some(std::path::PathBuf::from(dir))),
        Some(other) => Err(format!("[metal] {key} is a directory path, not {other}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn nothing(
        _trace: &poem_ir::Trace,
        _path: &std::path::Path,
    ) -> Result<checkpoint::contract::ModelContract, String> {
        Err("this door never loads".to_string())
    }

    #[test]
    fn boot_every_case() {
        a_boot_document_that_says_nothing_about_this_engine_still_opens();
        a_boot_document_that_is_not_toml_is_refused_at_the_door();
        the_diagnostics_word_list_is_read_or_refused_by_name();
        the_profiles_directory_is_read_or_refused_by_name();
    }

    fn a_boot_document_that_says_nothing_about_this_engine_still_opens() {
        assert!(open(b"", nothing).is_ok());
        assert!(open(b"[model]\nid = \"qwen35-d0.8b\"\n", nothing).is_ok());
    }

    fn a_boot_document_that_is_not_toml_is_refused_at_the_door() {
        assert!(open(b"this is not = = toml", nothing).is_err());
    }

    fn the_diagnostics_word_list_is_read_or_refused_by_name() {
        let of = |src: &str| super::diagnostics(&src.parse::<toml::Table>().unwrap());
        assert_eq!(
            of("").expect("silence is no diagnostics"),
            crate::diag::Diagnostics::default()
        );
        let stated = of("[metal]\ndiagnostics = \"tier-trace,kernel-profile=2\"\n")
            .expect("two words this shell speaks");
        assert!(stated.tier_trace);
        assert_eq!(stated.kernel_profile, crate::diag::Profile::Shaped);

        let why = of("[metal]\ndiagnostics = \"teir-trace\"\n").expect_err("a misspelling");
        assert!(why.contains("teir-trace"), "the refusal names it: {why}");
        let why = of("[metal]\ndiagnostics = 3\n").expect_err("a number is not a word list");
        assert!(why.contains("word list"), "{why}");
        assert!(open(b"[metal]\ndiagnostics = \"teir-trace\"\n", nothing).is_err());
    }

    fn the_profiles_directory_is_read_or_refused_by_name() {
        let of = |src: &str| super::dir(&src.parse::<toml::Table>().unwrap(), "profiles");
        assert_eq!(of(""), Ok(None));
        assert_eq!(
            of("[metal]\nprofiles = \"/home/p/.pie/profiles\"\n"),
            Ok(Some("/home/p/.pie/profiles".into()))
        );
        assert!(of("[metal]\nprofiles = 3\n").is_err());
    }
}
