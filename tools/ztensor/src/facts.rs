use std::path::Path;

#[derive(serde::Serialize)]
pub struct GenerativeFacts {
    pub latent: Option<Latent>,
    pub schedule: Option<Schedule>,
    /// What a program states by name for its guests (`model(..., facts =
    /// ...)`), `name = value` each.
    pub facts: Vec<String>,
    /// `inputs` and `switches` are traced by `ztensor info`.
    pub inputs: Vec<String>,
    pub switches: Vec<String>,
}

#[derive(serde::Serialize)]
pub struct Latent {
    pub channels: u32,
    pub spatial_compression: u32,
    pub temporal_compression: u32,
}

#[derive(serde::Serialize)]
pub struct Schedule {
    pub kind: String,
    pub shift: f32,
    pub train_steps: u32,
    pub boundary: Option<f32>,
    pub pinned_sigmas: Vec<f32>,
}

fn from_deployment(deployment: &runtime::catalog::Deployment) -> Option<GenerativeFacts> {
    let Some(generative) = deployment.try_generative().ok()? else {
        let facts = deployment.facts().ok()?;
        return (!facts.is_empty()).then(|| GenerativeFacts {
            latent: None,
            schedule: None,
            facts: facts
                .iter()
                .map(|(name, value)| format!("{name} = {}", told(value)))
                .collect(),
            inputs: Vec::new(),
            switches: Vec::new(),
        });
    };
    Some(GenerativeFacts {
        latent: generative.latent.map(|l| Latent {
            channels: l.channels,
            spatial_compression: l.spatial_compression,
            temporal_compression: l.temporal_compression,
        }),
        schedule: generative.schedule.as_ref().map(|s| Schedule {
            kind: match s.kind {
                poem::generative::ScheduleKind::Flow => "flow",
                poem::generative::ScheduleKind::Epsilon => "epsilon",
                poem::generative::ScheduleKind::V => "v-prediction",
            }
            .to_string(),
            shift: s.shift,
            train_steps: s.train_steps,
            boundary: s.boundary,
            pinned_sigmas: s.pinned_sigmas.clone(),
        }),
        facts: Vec::new(),
        inputs: Vec::new(),
        switches: Vec::new(),
    })
}

fn resolve_artifact_deployment(
    artifact: &Path,
    name: &str,
) -> Option<runtime::catalog::Deployment> {
    if let Some(d) = runtime::catalog::catalog().parse(name) {
        return Some(d);
    }
    let pkg = runtime::engine::load::carried(artifact).ok()?;
    let (model, deploy) = pkg.manifest().parse(name)?;
    Some(runtime::catalog::Deployment::of(
        std::sync::Arc::clone(&pkg),
        model,
        deploy,
    ))
}

pub fn of_artifact(
    artifact: &Path,
    deployment: Option<&str>,
    platform: poem::Platform,
) -> Option<GenerativeFacts> {
    let name = deployment?;
    let resolved = resolve_artifact_deployment(artifact, name)?;
    let mut facts = from_deployment(&resolved)?;
    if let Ok(trace) = resolved
        .try_trace(platform)
        .or_else(|_| resolved.try_trace(poem::Platform::Cuda))
    {
        facts.inputs = inputs(&trace);
        facts.switches = switches(&trace);
    }
    Some(facts)
}

#[cfg(test)]
pub fn of(deployment: Option<&str>) -> Option<GenerativeFacts> {
    let deployment = poem_compiler::catalog::parse(deployment?)?;
    from_deployment(&deployment)
}

#[cfg(test)]
pub fn traced(deployment: &str) -> Option<poem::Trace> {
    let deployment = poem_compiler::catalog::parse(deployment)?;
    deployment.try_trace(poem::Platform::Cuda).ok()
}

/// A stated fact's value as a program writes it.
fn told(value: &poem::facts::FactValue) -> String {
    use poem::facts::FactValue;
    let list = |items: Vec<String>| format!("[{}]", items.join(", "));
    match value {
        FactValue::Flag(b) => if *b { "True" } else { "False" }.to_string(),
        FactValue::Int(i) => i.to_string(),
        FactValue::Float(f) => format!("{f:?}"),
        FactValue::Text(t) => format!("{t:?}"),
        FactValue::Ints(is) => list(is.iter().map(ToString::to_string).collect()),
        FactValue::Floats(fs) => list(fs.iter().map(|f| format!("{f:?}")).collect()),
    }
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

impl GenerativeFacts {
    /// Whether it binds the `latents` and `timestep` inputs `text-to-media` drives.
    #[cfg(test)]
    pub fn text_to_image(&self) -> bool {
        ["latents[", "timestep["]
            .iter()
            .all(|name| self.inputs.iter().any(|input| input.starts_with(name)))
    }
}

impl Latent {
    pub fn line(&self) -> String {
        let temporal = if self.temporal_compression > 1 {
            format!(", /{} frames", self.temporal_compression)
        } else {
            String::new()
        };
        format!(
            "{} ch, /{} px{temporal}",
            self.channels, self.spatial_compression
        )
    }
}

impl Schedule {
    pub fn line(&self) -> String {
        let mut line = format!("{}, shift {:.2}", self.kind, self.shift);
        if !self.pinned_sigmas.is_empty() {
            line.push_str(&format!(", {} pinned sigmas", self.pinned_sigmas.len()));
        }
        if let Some(boundary) = self.boundary {
            line.push_str(&format!(", handover at sigma {boundary:.3}"));
        }
        line
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const FLUX2_KLEIN: &str = "flux2_klein_4b-bf16-kv-bf16";

    #[test]
    fn facts_every_case() {
        a_generative_row_reports_what_it_can_be_asked_to_draw();
        a_text_row_reports_nothing_here();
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
        // A program states its latent space as named facts, and computes its
        // schedule in its `schedule` reading, stating none.
        assert!(facts.latent.is_none() && facts.schedule.is_none());
        assert!(
            facts
                .facts
                .contains(&"latent.spatial_compression = 8".to_string()),
            "{:?}",
            facts.facts
        );
        assert!(
            !facts.facts.iter().any(|f| f.starts_with("schedule.")),
            "{:?}",
            facts.facts
        );
        assert!(
            facts.inputs.contains(&"latents[voxel, 32]".to_string()),
            "{:?}",
            facts.inputs
        );
    }

    fn a_text_row_reports_nothing_here() {
        let text = runtime::catalog::deployments()
            .into_iter()
            .find(|deployment| deployment.try_generative().ok().flatten().is_none())
            .expect("the catalog ships text rows");
        assert!(of(Some(&text.name)).is_none());
        assert!(of(None).is_none());
        assert!(of(Some("a row this build does not ship")).is_none());
    }
}
