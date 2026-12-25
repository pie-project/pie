use std::path::Path;

/// What a served program states of itself beyond its weights: what it
/// publishes to its guests (`program(..., meta = ...)`), and the inputs and
/// switches its trace binds.
#[derive(serde::Serialize)]
pub struct ServedFacts {
    /// Its meta, as JSON.
    pub meta: serde_json::Value,
    /// `inputs` and `switches` are traced by `ztensor info`.
    pub inputs: Vec<String>,
    pub switches: Vec<String>,
}

fn from_deployment(deployment: &runtime::catalog::Deployment) -> Option<ServedFacts> {
    let meta: serde_json::Value = serde_json::from_str(&deployment.meta()).ok()?;
    let stated = meta.as_object().is_some_and(|m| !m.is_empty());
    stated.then(|| ServedFacts {
        meta,
        inputs: Vec::new(),
        switches: Vec::new(),
    })
}

/// What the artifact at `artifact`, under the architecture `arch`,
/// serves as on `platform`: that architecture serving it as stored.
pub fn of_artifact(
    artifact: &Path,
    arch: Option<&runtime::arch::Arch>,
    platform: poem::Platform,
) -> Option<ServedFacts> {
    let served = runtime::catalog::serve_program(arch?, artifact, Some(platform), &[]);
    runtime::catalog::clear_program();
    let served = served.ok()?;
    let mut facts = from_deployment(&served)?;
    if let Ok(trace) = served.try_trace(platform) {
        facts.inputs = inputs(&trace);
        facts.switches = switches(&trace);
    }
    Some(facts)
}

#[cfg(test)]
pub fn of(deployment: Option<&str>) -> Option<ServedFacts> {
    let deployment = poem_compiler::catalog::parse(deployment?)?;
    from_deployment(&deployment)
}

#[cfg(test)]
pub fn traced(deployment: &str) -> Option<poem::Trace> {
    let deployment = poem_compiler::catalog::parse(deployment)?;
    deployment.try_trace(poem::Platform::Cuda).ok()
}

/// `name = value|value|...`, the first value the default.
pub fn switches(trace: &poem::Trace) -> Vec<String> {
    trace
        .facts
        .switches
        .iter()
        .map(|decl| format!("{} = {}", decl.name, decl.values.join("|")))
        .collect()
}

/// `name[axis, width]` each.
pub fn inputs(trace: &poem::Trace) -> Vec<String> {
    trace
        .values
        .iter()
        .filter_map(|decl| match decl.def {
            poem::Def::Input(poem::RuntimeInput::Guest {
                id, axis, width, ..
            }) => trace
                .inputs
                .get(id as usize)
                .map(|input| format!("{}[{}, {width}]", input.name, axis.name())),
            _ => None,
        })
        .collect()
}

impl ServedFacts {
    /// Whether it binds the `latents` and `timestep` inputs `text-to-media` drives.
    #[cfg(test)]
    pub fn text_to_image(&self) -> bool {
        ["latents[", "timestep["]
            .iter()
            .all(|name| self.inputs.iter().any(|input| input.starts_with(name)))
    }

    /// Its meta's top-level entries, `key = value` each, a value as JSON.
    pub fn meta_lines(&self) -> Vec<String> {
        self.meta
            .as_object()
            .into_iter()
            .flatten()
            .map(|(key, value)| format!("{key} = {value}"))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FLUX2_KLEIN: &str = "flux2(size=klein_4b)-bf16-kv-bf16";
    const QWEN35_TEXT: &str = "qwen35(size=d0p8b)-bf16-kv-bf16";

    #[test]
    fn facts_every_case() {
        a_generative_row_reports_what_it_can_be_asked_to_draw();
        a_text_row_reports_its_format();
    }

    fn a_generative_row_reports_what_it_can_be_asked_to_draw() {
        let mut facts = of(Some(FLUX2_KLEIN)).expect("flux2-klein-4b is a generative row");
        let trace = traced(FLUX2_KLEIN).expect("flux2-klein-4b traces");
        facts.inputs = inputs(&trace);
        facts.switches = switches(&trace);
        assert!(facts.text_to_image(), "{:?}", facts.inputs);
        assert!(
            facts
                .switches
                .contains(&"reading = text|denoise|vae.decode|vae.encode|schedule".to_string()),
            "{:?}",
            facts.switches
        );
        // A program publishes its latent space in its meta, and computes its
        // schedule in its `schedule` reading, publishing none.
        assert_eq!(
            facts.meta["latent"]["spatial_compression"], 8,
            "{}",
            facts.meta
        );
        assert!(facts.meta.get("schedule").is_none(), "{}", facts.meta);
        assert!(
            facts.inputs.contains(&"latents[voxel, 32]".to_string()),
            "{:?}",
            facts.inputs
        );
    }

    /// A text program publishes its chat format (the catalog lists no rows: a
    /// program is found by its name).
    fn a_text_row_reports_its_format() {
        let text = poem_compiler::catalog::parse(QWEN35_TEXT).expect("qwen35 is a text program");
        let meta: serde_json::Value = serde_json::from_str(&text.meta()).expect("its meta parses");
        assert_eq!(meta["format"], "qwen35_small");
        let facts = of(Some(QWEN35_TEXT)).expect("a stated format is a fact");
        assert_eq!(facts.meta, meta);
        assert!(of(None).is_none());
        assert!(of(Some("a row this build does not ship")).is_none());
    }
}
