//! End-to-end tuning session orchestration and profile persistence.

use std::path::{Path, PathBuf};

use crate::{Backend, Mix, TuneRequest, backends, check_estimate, export, export_bodies, rates};

#[derive(Debug, Clone, Default)]
pub struct SessionOptions {
    pub backend: Option<String>,
    pub output: Option<PathBuf>,
    pub full: bool,
    pub dry_run: bool,
    pub check: Vec<String>,
    pub no_check: bool,
    pub force: bool,
    pub refit: bool,
    pub check_estimate: Option<Vec<String>>,
    pub dissect: Vec<u32>,
    pub rates: bool,
    pub mix: Option<String>,
    /// The architecture serving the check models, and its arguments.
    pub arch: Option<String>,
    pub args: Vec<String>,
}

fn short_path(path: &Path) -> String {
    let Some(home) = dirs::home_dir() else {
        return path.display().to_string();
    };
    match path.strip_prefix(&home) {
        Ok(rest) => format!("~/{}", rest.display()),
        Err(_) => path.display().to_string(),
    }
}

pub fn run_session(
    opts: &SessionOptions,
    cache_dir: &Path,
    say: &mut dyn FnMut(&str),
) -> Result<String, String> {
    let mut all = backends();
    let names: Vec<&str> = all.iter().map(|b| b.name).collect();
    let candidates: Vec<&str> = all
        .iter()
        .filter(|b| {
            if opts.check_estimate.is_some() {
                b.bench.is_some()
            } else if opts.rates {
                b.rates.is_some()
            } else {
                b.tune.is_some()
            }
        })
        .map(|b| b.name)
        .collect();
    let at = match opts.backend.as_deref() {
        Some(name) => all
            .iter()
            .position(|b| b.name == name)
            .ok_or_else(|| format!("this build hosts no `{name}` backend; it hosts {names:?}"))?,
        None => match candidates.as_slice() {
            [one] => all.iter().position(|b| b.name == *one).expect("listed"),
            [] => {
                return Err(format!(
                    "no backend this build hosts supports the requested measurement (it hosts {names:?}); \
                     `pie-tune` measures Metal on Apple silicon, CUDA and Vulkan"
                ));
            }
            _ => return Err(format!("name a backend to tune: {candidates:?}")),
        },
    };
    let backend = all.swap_remove(at);
    let dir = cache_dir.join("profiles");
    let target_profiles = opts.output.as_deref().unwrap_or(&dir);
    let cache = cache_dir.join("tune");
    let mix = match opts.mix.as_deref() {
        Some(text) => Mix::parse(text)?,
        None => Mix::default(),
    };
    let arch = match &opts.arch {
        Some(file) => Some(runtime::arch::Arch::new(
            file,
            runtime::arch::parse_args(&opts.args)?,
        )),
        None if opts.args.is_empty() => None,
        None => return Err("`-a` states arguments of no `--arch`".to_string()),
    };
    let mut check = opts.check.clone();
    check.extend(opts.check_estimate.iter().flatten().cloned());
    let req = TuneRequest {
        full: opts.full,
        check: &check,
        no_check: opts.no_check,
        refit: opts.refit,
        check_estimate: opts.check_estimate.is_some(),
        dissect: &opts.dissect,
        rates: opts.rates,
        mix,
        arch: arch.as_ref(),
        ..TuneRequest::at(target_profiles, cache_dir, &cache)
    };
    if req.check_estimate {
        let checked = check_estimate(&backend, &req, say)?;
        let mut out = String::new();
        for c in &checked {
            out.push_str(&c.report);
        }
        out.push_str(&format!(
            "the estimate's pick is within the bound of the measured best for {} model(s)\n",
            checked.len()
        ));
        return Ok(out);
    }
    if req.rates {
        let rated = rates(&backend, &req, say)?;
        let head = format!(
            "{}: rates measured in {:.0} s\n{}",
            rated.device, rated.seconds, rated.block
        );
        return write_profile(
            &backend,
            opts.dry_run,
            &dir,
            opts.output.as_deref(),
            &rated.device,
            &rated.file,
            head,
        );
    }
    let tune = backend.tune.ok_or_else(|| {
        format!(
            "`pie-tune` cannot measure {} yet; start from `pie-tune profile dump {}` instead",
            backend.name, backend.name
        )
    })?;
    let tuned = tune(&req, say)?;

    let mut out = format!("{}: tuned in {:.0} s\n", tuned.device, tuned.seconds);
    for (id, text) in &tuned.lines {
        out.push_str(&format!("  {id}: {text}\n"));
    }
    if !tuned.wrong.is_empty() {
        out.push_str("candidates that answered wrongly, left out where they did:\n");
        for w in &tuned.wrong {
            out.push_str(&format!("  {w}\n"));
        }
    }
    let failed = tuned.checks.iter().any(|(_, passed)| !passed);
    if !tuned.changed {
        out.push_str("nothing changed: today's profile is already the fastest the search found\n");
    } else if tuned.checks.is_empty() {
        out.push_str("end to end: not checked (no --check model given, or --no-check)\n");
    }
    for (line, passed) in &tuned.checks {
        out.push_str(&format!(
            "end to end: {line}{}\n",
            if *passed {
                ""
            } else {
                "  <- slower or different"
            }
        ));
    }
    if failed && !opts.force && !opts.dry_run {
        return Err(format!(
            "{out}the tuned profile serves slower or reads differently than today's; \
             nothing written (--force writes it anyway)"
        ));
    }
    let mut answer = write_profile(
        &backend,
        opts.dry_run,
        &dir,
        opts.output.as_deref(),
        &tuned.device,
        &tuned.file,
        out,
    )?;
    if !opts.full && !opts.dry_run {
        answer.push_str(
            "This was the quick grid; run `pie-tune --full` for a profile you contribute.\n",
        );
    }
    Ok(answer)
}

fn write_profile(
    backend: &Backend,
    dry_run: bool,
    dir: &Path,
    explicit_out: Option<&Path>,
    device: &str,
    file: &str,
    mut out: String,
) -> Result<String, String> {
    if dry_run {
        out.push_str("\n--dry-run: nothing written. The profile:\n\n");
        out.push_str(file);
        return Ok(out);
    }
    let id = profile::id_of(device);
    let path = match explicit_out {
        Some(target) => target.to_path_buf(),
        None => backend.shelf.user_path(dir, device),
    };
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
    }
    if explicit_out.is_none() && path.exists() {
        let kept = path.with_extension("toml.bak");
        std::fs::copy(&path, &kept).map_err(|e| e.to_string())?;
        out.push_str(&format!(
            "the previous profile is kept at {}\n",
            short_path(&kept)
        ));
    }
    std::fs::write(&path, file).map_err(|e| e.to_string())?;
    if explicit_out.is_some() {
        out.push_str(&format!(
            "wrote {}; pin it in config.toml under `[engine]` with `profile = \"{}\"`.\n",
            short_path(&path),
            path.display()
        ));
    } else {
        out.push_str(&format!(
            "wrote {}; every load on this device now runs it from the OS cache.\n\
             To pin a standalone file in config.toml, run `pie-tune -o profile.toml`.\n\
             Consider contributing it:\n    \
             pie-tune profile export {id} {backend_name} > {id}.toml\n\
             and open a PR at https://github.com/pie-project/pie adding it under \
             crates/backend-{backend_name}/profiles/. The file holds device facts and measured \
             numbers, nothing else.\n",
            short_path(&path),
            backend_name = backend.name
        ));
    }
    Ok(out)
}

pub fn export_home(
    engine: &str,
    device: Option<u32>,
    out: &Path,
    cache_dir: &Path,
) -> Result<String, String> {
    let all = backends();
    let names: Vec<&str> = all.iter().map(|b| b.name).collect();
    let backend = all
        .iter()
        .find(|b| b.name == engine)
        .ok_or_else(|| format!("this build hosts no `{engine}` engine; it hosts {names:?}"))?;
    std::fs::create_dir_all(out).map_err(|e| e.to_string())?;
    let bodies = export_bodies(backend, cache_dir, out)?;
    let bodies = if bodies.is_empty() {
        String::new()
    } else {
        format!(
            "wrote {} bodies record(s) of this build into {}: a build carries each from there, \
             and a load of the same deployment holds its figure instead of measuring it.\n",
            bodies.len(),
            short_path(&out.join("bodies")),
        )
    };
    let dir = cache_dir.join("profiles");
    let exported = export(backend, &dir, cache_dir, device.unwrap_or(0))?;
    let named = match &exported.unprobed {
        Some(why) => format!(
            "the {} engine was not probed ({why}): the device is `{}`, the one the cache's stored \
             measurements are filed under.\n",
            backend.name, exported.device
        ),
        None => String::new(),
    };
    let measured = match &exported.measured {
        Ok((name, text)) => {
            let path = out.join(name);
            std::fs::write(&path, text).map_err(|e| e.to_string())?;
            format!(
                "wrote {} from {}: the stored measurements of {}, each under its key.\n\
                 A build carries it once it is listed beside the engine's checked-in profiles \
                 (crates/backend-{}/src/chip.rs, `\"{name}\"`); a load of that device then takes \
                 each entry whose key matches.\n",
                short_path(&path),
                short_path(&exported.from),
                exported.device,
                backend.name,
            )
        }
        Err(why) => format!("no measured profile written: {why}.\n"),
    };
    let measured = exported
        .report
        .iter()
        .fold(measured, |acc, line| format!("{acc}{line}\n"));
    let covers = match &exported.covers {
        Some((name, text)) => {
            let at = out.join(name);
            std::fs::write(&at, text).map_err(|e| e.to_string())?;
            format!(
                "wrote {}: the host covers the cache holds for it; listed in \
                 crates/backend-{}/src/chip.rs `COVERS` (`include_str!(\"../profiles/{name}\")`), \
                 a boot whose cover key matches one takes it.\n",
                short_path(&at),
                backend.name,
            )
        }
        None => "no host covers written: none is cached for it.\n".to_string(),
    };
    if bodies.is_empty() && exported.measured.is_err() && exported.covers.is_none() {
        return Err(format!(
            "the cache holds nothing of {} to export: {}{}no bodies record of this build",
            exported.device, measured, covers
        ));
    }
    if bodies.is_empty() && backend.name == "cuda" {
        return Ok(format!(
            "{named}{measured}{covers}no bodies record written: none of this build.\n"
        ));
    }
    Ok(format!("{named}{measured}{covers}{bodies}"))
}
