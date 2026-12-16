use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::Result;
use runtime::inferlet::program::{Language, Program, ProgramHash, ProgramRef, Repository};

use crate::ui::{Mark, Palette};

type Checks = Vec<(String, String, Status)>;

#[derive(serde::Serialize)]
pub struct DoctorReport {
    ready: bool,
    passed: usize,
    warnings: usize,
    blocking: usize,
    sections: Vec<Section>,
}

#[derive(serde::Serialize)]
struct Section {
    section: &'static str,
    checks: Vec<Check>,
}

#[derive(serde::Serialize)]
struct Check {
    check: String,
    detail: String,
    status: Status,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq, serde::Serialize)]
#[serde(rename_all = "lowercase")]
enum Status {
    Pass,
    Warn,
    #[serde(rename = "blocking")]
    Fail,
}

impl Status {
    fn mark(self) -> Mark {
        match self {
            Status::Pass => Mark::Did,
            Status::Warn => Mark::Warn,
            Status::Fail => Mark::Blocked,
        }
    }
}

impl crate::ui::Report for DoctorReport {
    fn render(&self, palette: &Palette) {
        println!("Pie — environment doctor");
        for section in &self.sections {
            println!("\n{}", palette.bold(format!("[{}]", section.section)));
            let mut table =
                crate::ui::Table::new([crate::ui::Align::Left, crate::ui::Align::Left], 1);
            for check in &section.checks {
                table.push(crate::ui::Row::new(
                    check.status.mark(),
                    [check.check.clone(), check.detail.clone()],
                ));
            }
            table.print(palette);
        }

        println!();
        let plural = if self.warnings == 1 { "" } else { "s" };
        let (mark, line) = if !self.ready {
            (
                Mark::Blocked,
                format!(
                    "pie cannot boot here ({} blocking, {} warning{plural}).",
                    self.blocking, self.warnings
                ),
            )
        } else if self.warnings > 0 {
            (
                Mark::Warn,
                format!(
                    "Ready, with warnings ({} passed, {} warning{plural}).",
                    self.passed, self.warnings
                ),
            )
        } else {
            (Mark::Did, format!("Ready ({} checks).", self.passed))
        };
        println!("{} {line}", mark.render(palette));
    }
}

#[derive(Debug, Clone, Default)]
pub struct DoctorOptions {
    pub config: Option<PathBuf>,
    pub cache_dir: Option<PathBuf>,
    pub models_dir: Option<PathBuf>,
    pub kernels_dir: Option<PathBuf>,
}

struct LoadedConfig<'a> {
    path: &'a Path,
    raw: Result<String, String>,
    toml_doc: Option<toml::Value>,
    parsed: Option<Result<server::Config, String>>,
}

impl<'a> LoadedConfig<'a> {
    fn load(path: &'a Path) -> Self {
        if !path.exists() {
            return Self {
                path,
                raw: Err("does not exist".to_string()),
                toml_doc: None,
                parsed: None,
            };
        }
        match std::fs::read_to_string(path) {
            Ok(text) => {
                let toml_doc = toml::from_str::<toml::Value>(&text).ok();
                let parsed = Some(
                    server::Config::parse_file(&text, Some(path)).map_err(|e| format!("{e:#}")),
                );
                Self {
                    path,
                    raw: Ok(text),
                    toml_doc,
                    parsed,
                }
            }
            Err(e) => Self {
                path,
                raw: Err(e.to_string()),
                toml_doc: None,
                parsed: None,
            },
        }
    }

    fn config(&self) -> Option<&server::Config> {
        self.parsed.as_ref()?.as_ref().ok()
    }

    fn named_engine(&self) -> Option<String> {
        if let Some(cfg) = self.config() {
            return Some(cfg.engine.kind.as_str().to_string());
        }
        let doc = self.toml_doc.as_ref()?;
        server::config::schema::lookup(doc, "engine.type")
            .and_then(toml::Value::as_str)
            .map(str::to_string)
    }
}

pub fn run(opts: &DoctorOptions) -> Result<crate::ui::Answer> {
    let mut warnings = 0usize;
    let mut passes = 0usize;
    let mut failures = 0usize;

    let mut sections: Vec<(&'static str, Checks)> = Vec::new();

    let loaded_cfg = opts.config.as_deref().map(LoadedConfig::load);
    let parsed_cfg = loaded_cfg.as_ref().and_then(LoadedConfig::config);
    let named_engine = loaded_cfg.as_ref().and_then(LoadedConfig::named_engine);

    let languages_dir = parsed_cfg.and_then(|c| c.runtime.languages_dir.as_deref());
    let inferlets_dir = parsed_cfg.and_then(|c| c.runtime.inferlets_dir.as_deref());
    let models_dir = opts
        .models_dir
        .as_deref()
        .or_else(|| parsed_cfg.and_then(|c| c.runtime.models_dir.as_deref()));
    let kernels_dir = opts
        .kernels_dir
        .as_deref()
        .or_else(|| parsed_cfg.and_then(|c| c.engine.kernels_dir.as_deref()));

    let effective_cache = opts
        .cache_dir
        .clone()
        .or_else(|| parsed_cfg.map(server::Config::effective_cache_dir))
        .unwrap_or_else(daemon::paths::default_cache_dir);
    let explicit_profile = parsed_cfg.and_then(|c| c.engine.profile.as_deref());
    let profiles_path = explicit_profile
        .map(Path::to_path_buf)
        .unwrap_or_else(|| effective_cache.join("profiles"));

    let mut system = vec![check_platform(), check_cache_dir(&effective_cache)];
    system.extend(
        Language::ALL
            .into_iter()
            .map(|l| check_language(l, languages_dir)),
    );
    sections.push(("system", system));
    sections.push(("built-in inferlets", check_builtin_inferlets(inferlets_dir)));
    sections.push(("models", check_models(models_dir, kernels_dir)));
    sections.push(("gpus", check_gpus(named_engine.as_deref())));
    sections.push((
        "engines",
        server::backend::flavor::compiled_embedded()
            .iter()
            .map(|(name, on)| {
                if *on {
                    (name.to_string(), "compiled in".to_string(), Status::Pass)
                } else {
                    (name.to_string(), absent_because(name), Status::Warn)
                }
            })
            .collect(),
    ));
    sections.push(("config", check_config(loaded_cfg.as_ref())));
    sections.push((
        "tuning",
        check_tuning_doc(loaded_cfg.as_ref().and_then(|l| l.toml_doc.as_ref())),
    ));
    sections.push((
        "device profiles",
        check_profiles(
            &profiles_path,
            explicit_profile.is_some(),
            named_engine.as_deref(),
        ),
    ));

    for (_, checks) in &sections {
        for (_, _, status) in checks {
            match status {
                Status::Pass => passes += 1,
                Status::Warn => warnings += 1,
                Status::Fail => failures += 1,
            }
        }
    }
    let ready = failures == 0;

    let report = DoctorReport {
        ready,
        passed: passes,
        warnings,
        blocking: failures,
        sections: sections
            .into_iter()
            .map(|(section, checks)| Section {
                section,
                checks: checks
                    .into_iter()
                    .map(|(check, detail, status)| Check {
                        check,
                        detail,
                        status,
                    })
                    .collect(),
            })
            .collect(),
    };

    let answer = crate::ui::Answer::report(report);
    Ok(if ready {
        answer
    } else {
        answer.with_code(std::process::ExitCode::FAILURE)
    })
}

fn check_cache_dir(dir: &Path) -> (String, String, Status) {
    (
        "Cache".to_string(),
        crate::ui::short_path(dir),
        Status::Pass,
    )
}

fn check_config(loaded: Option<&LoadedConfig<'_>>) -> Checks {
    let Some(loaded) = loaded else {
        return vec![(
            "config".into(),
            "stateless CLI mode (no --config passed)".into(),
            Status::Pass,
        )];
    };
    let path = loaded.path;
    if let Err(err) = &loaded.raw {
        return vec![(
            "config".into(),
            format!("{} {err} (--config)", crate::ui::short_path(path)),
            Status::Fail,
        )];
    }

    let worker = match &loaded.parsed {
        Some(Ok(worker)) => worker,
        Some(Err(err)) => {
            return vec![(
                "config".into(),
                format!("{}: {err}", crate::ui::short_path(path)),
                Status::Fail,
            )];
        }
        None => unreachable!("loaded raw Ok always populates parsed"),
    };

    let mut out = vec![(
        "config".into(),
        format!("{} parses", crate::ui::short_path(path)),
        Status::Pass,
    )];
    if let Some(prof) = &worker.engine.profile
        && !prof.exists()
    {
        out.push((
            "profile".into(),
            format!(
                "`[engine] profile` {} does not exist",
                crate::ui::short_path(prof)
            ),
            Status::Fail,
        ));
    }
    let flavor = server::backend::flavor::resolve(worker.engine.kind, &worker.model.name);
    let overrides = worker.model.overrides().ok();
    let want = server::weights::Want {
        backend: flavor.as_ref().ok().map(|f| f.as_str()),
        overrides: overrides.as_ref(),
    };
    match server::weights::resolve(&worker.model.source, want) {
        Ok(resolved) => out.push((
            "weights".into(),
            match resolved {
                server::weights::Model::Artifact(path) => {
                    format!("artifact {}", crate::ui::short_path(&path))
                }
                server::weights::Model::Snapshot(path) => format!(
                    "raw snapshot {} — `ztensor import` packs a serving `.zt` artifact",
                    crate::ui::short_path(&path)
                ),
            },
            Status::Pass,
        )),
        Err(error) => out.push(("weights".into(), format!("{error}"), Status::Fail)),
    }
    let kind = worker.engine.kind.as_str();
    match server::backend::flavor::Flavor::from_kind(worker.engine.kind) {
        Ok(_) => out.push((
            "model".into(),
            format!("{} on {}", worker.model.name, kind),
            Status::Pass,
        )),
        Err(why) => out.push((
            "model".into(),
            format!("{} asks for the {kind} engine: {why}", worker.model.name),
            Status::Fail,
        )),
    }
    out
}

const KNOWN_ENGINES: &str = "cuda, metal, vulkan, wgpu, xla, cerebras, cpu";

fn absent_because(name: &str) -> String {
    match name {
        "cuda" => "not compiled — build with `--features cuda`".to_string(),
        "metal" if cfg!(target_vendor = "apple") => {
            "not compiled — build with `--features metal`".to_string()
        }
        "metal" => "metal engines run on Apple hardware only".to_string(),
        "vulkan" => "not compiled — build with `--features vulkan`".to_string(),
        "wgpu" => "not compiled — build with `--features wgpu`".to_string(),
        "xla" => "not compiled — build with `--features xla`".to_string(),
        "cerebras" => "not compiled — build with `--features cerebras`".to_string(),
        other => format!("unknown engine type `{other}`; this build knows: {KNOWN_ENGINES}"),
    }
}

fn installed(inferlets_dir: Option<&Path>, name: &str) -> Option<Program> {
    let dir = inferlets_dir?;
    let repo = Repository::new(dir.to_path_buf());
    repo.resolve(None, &ProgramRef::parse(name).ok()?).ok()
}

fn check_builtin_inferlets(inferlets_dir: Option<&Path>) -> Checks {
    let what = "every `/v1/*` and `/v1beta/*` request";
    let driver = match installed(inferlets_dir, client::DRIVER) {
        Some(overridden) => (
            client::DRIVER.to_string(),
            format!(
                "{overridden} in `[runtime] inferlets_dir` serves {what} in the bound driver's place"
            ),
            Status::Pass,
        ),
        None => (
            client::DRIVER.to_string(),
            format!("the driver `[model] driver` binds serves {what}"),
            Status::Pass,
        ),
    };
    let legacy = runtime::inferlet::driver::LEGACY.iter().map(|name| {
        let builtin = builtins::find(name).map(|builtin| Program {
            name: name.to_string(),
            hash: ProgramHash::of(builtin.component),
        });
        match (builtin, installed(inferlets_dir, name)) {
            (Some(builtin), None) => (
                name.to_string(),
                format!("{builtin} built in, serves a package's model's requests of its API with no driver bound"),
                Status::Pass,
            ),
            (Some(builtin), Some(overridden)) => (
                name.to_string(),
                format!(
                    "{builtin} built in; {overridden} in `[runtime] inferlets_dir` serves in its place"
                ),
                Status::Pass,
            ),
            (None, Some(overridden)) => (
                name.to_string(),
                format!("{overridden} installed (not built into this binary)"),
                Status::Pass,
            ),
            (None, None) => (
                name.to_string(),
                "not built into this binary, so a package's model needs a driver bound".to_string(),
                Status::Warn,
            ),
        }
    });
    std::iter::once(driver).chain(legacy).collect()
}

fn check_models(overlay_dir: Option<&Path>, kernels_dir: Option<&Path>) -> Checks {
    let mut out = Checks::new();
    match runtime::catalog::require() {
        Ok(()) => {
            let shipped = runtime::catalog::shipped_catalog();
            out.push((
                "shipped".to_string(),
                format!(
                    "{} model entries, {} packages, {} deployments",
                    runtime::catalog::entries().len(),
                    shipped.packages().len(),
                    shipped.deployments().count()
                ),
                Status::Pass,
            ));
        }
        Err(why) => out.push(("shipped".to_string(), why.to_string(), Status::Fail)),
    }
    for why in runtime::catalog::shipped_faults() {
        out.push(("shipped".to_string(), why.to_string(), Status::Fail));
    }
    for why in runtime::catalog::template_faults(&runtime::catalog::shipped_catalog()) {
        out.push(("template".to_string(), why.to_string(), Status::Fail));
    }
    if let Some(dir) = overlay_dir {
        let short = crate::ui::short_path(dir);
        match runtime::catalog::overlay_dir(dir) {
            Ok(()) => {
                let overlaid_deps = runtime::catalog::deployments().len();
                out.push((
                    "models overlay".to_string(),
                    format!("{short} overlaid cleanly ({overlaid_deps} total deployments)"),
                    Status::Pass,
                ));
            }
            Err(why) => {
                out.push((
                    "models overlay".to_string(),
                    format!("{short}: {why}"),
                    Status::Fail,
                ));
            }
        }
    }
    if let Some(dir) = kernels_dir {
        let short = crate::ui::short_path(dir);
        if !dir.is_dir() {
            out.push((
                "kernels overlay".to_string(),
                format!("{short} does not exist or is not a directory"),
                Status::Fail,
            ));
        } else {
            let mut kernel_err = None;
            for target in ["cuda", "rocm", "metal", "vulkan", "wgpu", "xla", "cerebras"] {
                let mut pats = poem_compiler::kernels::builtin_patterns(target).to_vec();
                let mut specs = poem_compiler::kernels::builtin_specs(target).to_vec();
                if let Err(why) =
                    poem_compiler::kernels::try_overlay_user_dir(dir, target, &mut pats, &mut specs)
                {
                    kernel_err = Some(format!("{short} ({target}): {why}"));
                    break;
                }
            }
            match kernel_err {
                Some(err) => out.push(("kernels overlay".to_string(), err, Status::Fail)),
                None => out.push((
                    "kernels overlay".to_string(),
                    format!("{short} validated cleanly"),
                    Status::Pass,
                )),
            }
        }
    }
    out
}

fn check_platform() -> (String, String, Status) {
    let info = format!(
        "{} {} ({})",
        std::env::consts::OS,
        std::env::consts::FAMILY,
        std::env::consts::ARCH,
    );
    ("Platform".to_string(), info, Status::Pass)
}

fn check_language(language: Language, configured_dir: Option<&Path>) -> (String, String, Status) {
    let file = language.component_file();
    if let Some(dir) = configured_dir {
        let path = dir.join(file);
        return if path.is_file() {
            (
                language.name().to_string(),
                format!("language component at {}", crate::ui::short_path(&path)),
                Status::Pass,
            )
        } else {
            (
                language.name().to_string(),
                format!(
                    "no language component at {} (`[runtime] languages_dir`)",
                    crate::ui::short_path(&path)
                ),
                Status::Fail,
            )
        };
    }

    let candidates: Vec<PathBuf> = daemon::paths::languages_dirs()
        .into_iter()
        .map(|d| d.join(&file))
        .collect();
    if let Some(found) = candidates.iter().find(|p| p.is_file()) {
        (
            language.name().to_string(),
            format!("language component at {}", crate::ui::short_path(found)),
            Status::Pass,
        )
    } else {
        let where_hint = candidates
            .first()
            .map(|p| crate::ui::short_path(p))
            .unwrap_or_else(|| format!("<exe_dir>/../share/pie/languages/{file}"));
        (
            language.name().to_string(),
            format!(
                "optional: no {language} component at {where_hint}; place `{file}` there or set `[runtime] languages_dir` in config.toml to run .{ext} inferlets",
                ext = language.extension()
            ),
            Status::Warn,
        )
    }
}

fn nvidia_probe_applies(named_engine: Option<&str>) -> bool {
    match named_engine {
        Some(kind) => kind == "cuda",
        None => server::backend::flavor::compiled_embedded()
            .iter()
            .any(|(name, on)| *name == "cuda" && *on),
    }
}

fn check_gpus(named_engine: Option<&str>) -> Checks {
    if !nvidia_probe_applies(named_engine) {
        return vec![(
            "GPU".into(),
            match named_engine {
                Some(kind) => format!("not probed — this config names the {kind} engine"),
                None => "not probed — this binary carries no CUDA engine".to_string(),
            },
            Status::Pass,
        )];
    }
    match Command::new("nvidia-smi")
        .args([
            "--query-gpu=index,name,driver_version",
            "--format=csv,noheader",
        ])
        .output()
    {
        Ok(out) if out.status.success() => {
            let stdout = String::from_utf8_lossy(&out.stdout);
            let lines: Vec<&str> = stdout.lines().filter(|l| !l.trim().is_empty()).collect();
            if lines.is_empty() {
                vec![("GPU".into(), "no NVIDIA GPUs detected".into(), Status::Warn)]
            } else {
                lines
                    .into_iter()
                    .map(|line| {
                        let parts: Vec<&str> = line.split(',').map(str::trim).collect();
                        let idx = parts.first().copied().unwrap_or("?");
                        let rest = parts[1..].join(", ");
                        (format!("GPU {idx}"), rest, Status::Pass)
                    })
                    .collect()
            }
        }
        Ok(_) | Err(_) => vec![(
            "GPU".into(),
            "nvidia-smi not available (CPU-only? non-NVIDIA? or driver missing)".into(),
            Status::Warn,
        )],
    }
}

fn check_profiles(
    profiles_path: &Path,
    explicit_pinned: bool,
    named_engine: Option<&str>,
) -> Checks {
    let is_single_file = profiles_path.is_file()
        || profiles_path
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("toml"));
    let mut checks = Vec::new();
    for backend in tune::backends() {
        let applies_to_backend = match named_engine {
            Some("rocm") => backend.name == "cuda",
            Some(target) if is_single_file => backend.name == target,
            _ => true,
        };
        let Some((device, facts)) = (backend.probe)() else {
            checks.push((
                backend.name.to_string(),
                "no device answers on this machine".to_string(),
                Status::Warn,
            ));
            continue;
        };
        let backend_profiles = if applies_to_backend {
            Some(profiles_path)
        } else {
            None
        };
        let (_, report) = (backend.resolve)(&device, &facts, backend_profiles);
        checks.push((
            backend.name.to_string(),
            format!("{device} ({})", facts.describe().join(", ")),
            Status::Pass,
        ));
        checks.push((
            "profile".to_string(),
            report.describe(),
            if report.untuned() {
                Status::Warn
            } else {
                Status::Pass
            },
        ));
        let reject_status = if explicit_pinned && is_single_file && applies_to_backend {
            Status::Fail
        } else {
            Status::Warn
        };
        for (source, why) in &report.rejected {
            checks.push((
                "refused".to_string(),
                format!("{source}: {why}"),
                reject_status,
            ));
        }
        if report.untuned() {
            checks.push((
                "to tune".to_string(),
                "run `pie-tune` (caches under OS cache) or `pie-tune -o profile.toml`".to_string(),
                Status::Warn,
            ));
        }
    }
    if checks.is_empty() {
        checks.push((
            "backends".to_string(),
            "this build hosts no backend with device profiles".to_string(),
            Status::Warn,
        ));
    }
    checks
}

fn check_tuning_doc(doc: Option<&toml::Value>) -> Checks {
    let empty = toml::Value::Table(Default::default());
    let file = doc.unwrap_or(&empty);
    let set = |key: &str| server::config::schema::lookup(file, key).map(|v| v.to_string());

    let frame_knobs = ["runtime.frame_size", "runtime.frame_dispatch_depth"];
    let pinned: Vec<&str> = frame_knobs
        .iter()
        .copied()
        .filter(|k| set(k).is_some())
        .collect();
    vec![if pinned.is_empty() {
        (
            "batching".to_string(),
            "defaults (`pie-tune sweep` measures live frame throughput)".to_string(),
            Status::Pass,
        )
    } else {
        (
            "batching".to_string(),
            format!(
                "{} of {} knobs set in this config",
                pinned.len(),
                frame_knobs.len()
            ),
            Status::Pass,
        )
    }]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tuning_of(config: &str) -> Checks {
        let parsed: toml::Value = toml::from_str(config).unwrap();
        check_tuning_doc(Some(&parsed))
    }

    #[test]
    fn every_legacy_api_program_is_built_in_and_vice_versa() {
        if builtins::all().is_empty()
            && std::env::var_os("PIE_BUILTINS").is_some_and(|v| v == "skip")
        {
            return;
        }
        let legacy = runtime::inferlet::driver::LEGACY;
        for name in legacy {
            assert!(builtins::find(name).is_some(), "{name} is not built in");
        }
        for builtin in builtins::all() {
            assert!(
                legacy.contains(&builtin.name)
                    || builtin.name == runtime::offload::prefill::PROGRAM,
                "{} is built in but neither a package's API nor the runtime runs it",
                builtin.name
            );
        }
        assert!(
            builtins::find(client::DRIVER).is_none(),
            "the drivers' one name is the bound driver's, no built-in's"
        );
    }

    #[test]
    fn the_unmeasured_machine_still_serves() {
        for config in ["", "[engine.memory]\nbudget_device = \"8GiB\"\n"] {
            let checks = tuning_of(config);
            assert!(
                !checks.iter().any(|(_, _, status)| *status == Status::Fail),
                "nothing here blocks a boot: {checks:?}"
            );
        }
    }
}
