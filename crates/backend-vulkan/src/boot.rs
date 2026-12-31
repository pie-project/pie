use crate::api::{DeviceBoot, Vulkan};
use backend_gpu::api::ContractFor;

pub fn open(config_bytes: &[u8], contract_for: ContractFor) -> Result<Vulkan, String> {
    let doc: toml::Table = std::str::from_utf8(config_bytes)
        .map_err(|error| format!("the vulkan boot config is not utf-8: {error}"))?
        .parse()
        .map_err(|error| format!("the vulkan boot config is not TOML: {error}"))?;
    let profiles = profiles(&doc)?;
    Ok(Vulkan::new(
        DeviceBoot {
            device_index: device_index(&doc),
            validation: validation(&doc),
            pipeline_cache: pipeline_cache(&doc),
            profiles,
            measure: measure(&doc)?,
            chunk_bytes: None,
            #[cfg(feature = "test-limits")]
            max_buffer: None,
            #[cfg(feature = "test-limits")]
            max_groups: None,
            #[cfg(feature = "test-limits")]
            view_align: None,
            #[cfg(feature = "test-limits")]
            sets_per_pool: None,
            #[cfg(feature = "test-limits")]
            max_workgroup_bytes: None,
            #[cfg(feature = "test-limits")]
            cut_matrices: Vec::new(),
            #[cfg(feature = "test-limits")]
            submit_bound: None,
            #[cfg(feature = "test-limits")]
            fires_stated: false,
            #[cfg(feature = "test-limits")]
            whole_pool: false,
            #[cfg(feature = "test-limits")]
            verify_fills: false,
        },
        contract_for,
    ))
}

fn table(doc: &toml::Table) -> Option<&toml::Table> {
    doc.get("vulkan").and_then(toml::Value::as_table)
}

fn device_index(doc: &toml::Table) -> u32 {
    table(doc)
        .and_then(|t| t.get("device_index"))
        .and_then(toml::Value::as_integer)
        .and_then(|v| u32::try_from(v).ok())
        .unwrap_or(0)
}

fn validation(doc: &toml::Table) -> bool {
    table(doc)
        .and_then(|t| t.get("validation"))
        .and_then(toml::Value::as_bool)
        .unwrap_or(false)
}

fn pipeline_cache(doc: &toml::Table) -> Option<std::path::PathBuf> {
    table(doc)
        .and_then(|t| t.get("pipeline_cache"))
        .and_then(toml::Value::as_str)
        .map(str::trim)
        .filter(|path| !path.is_empty())
        .map(std::path::PathBuf::from)
}

fn profiles(doc: &toml::Table) -> Result<Option<std::path::PathBuf>, String> {
    let Some(vulkan) = table(doc) else {
        return Ok(None);
    };
    match vulkan.get("profiles") {
        None => Ok(None),
        Some(toml::Value::String(dir)) if dir.trim().is_empty() => Ok(None),
        Some(toml::Value::String(dir)) => Ok(Some(std::path::PathBuf::from(dir))),
        Some(other) => Err(format!(
            "[vulkan] profiles is a directory path, not {other}"
        )),
    }
}

/// `[vulkan] measure`: `false` skips every measurement a load would take
/// (`engine::rates::Measuring::Skip`); unstated, a load measures.
fn measure(doc: &toml::Table) -> Result<engine::rates::Measuring, String> {
    match table(doc).and_then(|t| t.get("measure")) {
        None => Ok(engine::rates::Measuring::Time),
        Some(toml::Value::Boolean(measure)) => Ok(engine::rates::Measuring::of(*measure)),
        Some(other) => Err(format!("[vulkan] measure is true or false, not {other}")),
    }
}
