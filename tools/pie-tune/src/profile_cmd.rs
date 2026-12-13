//! `pie-tune profile`: the device profiles this build carries, the one this
//! machine resolves to, and the files to share.

use std::path::{Path, PathBuf};

use anyhow::{Result, anyhow, bail};
use clap::Subcommand;
use tune::{Backend, backends};

use crate::ui::{self, Answer, Palette};

#[derive(Subcommand, Debug)]
pub enum ProfileCmd {
    /// Every decision a backend exposes: kinds, alternatives, constants,
    /// variables and defaults.
    Schema { backend: Option<String> },

    /// The checked-in profiles, and the user's.
    List {
        backend: Option<String>,
        /// Explicit profile `.toml` file or profiles directory.
        #[arg(long, value_name = "PATH")]
        profile: Option<PathBuf>,
    },

    /// The profile this machine's device resolves to, as a complete file:
    /// the starting point for hand editing.
    Dump {
        backend: Option<String>,
        /// Resolve for this device name instead of probing the machine.
        #[arg(long)]
        device: Option<String>,
        /// Explicit profile `.toml` file or profiles directory.
        #[arg(long, value_name = "PATH")]
        profile: Option<PathBuf>,
    },

    /// A profile's file by id (`nvidia-l40s`, `apple-m4-pro`, `apple9`): the
    /// user's if there is one, else the checked-in one. For contributing.
    Export {
        id: String,
        backend: Option<String>,
        /// Explicit profile `.toml` file or profiles directory.
        #[arg(long, value_name = "PATH")]
        profile: Option<PathBuf>,
    },
}

pub fn run(cmd: ProfileCmd, cache_dir: &Path) -> Result<Answer> {
    let default_dir = cache_dir.join("profiles");
    match cmd {
        ProfileCmd::Schema { backend } => {
            let b = pick(backend.as_deref())?;
            Ok(text(profile::render::schema((b.registry)())))
        }
        ProfileCmd::List { backend, profile } => {
            let target = profile.as_deref().unwrap_or(&default_dir);
            list(&pick(backend.as_deref())?, target)
        }
        ProfileCmd::Dump {
            backend,
            device,
            profile,
        } => {
            let target = profile.as_deref().unwrap_or(&default_dir);
            dump(&pick(backend.as_deref())?, device, target)
        }
        ProfileCmd::Export {
            id,
            backend,
            profile,
        } => {
            let target = profile.as_deref().unwrap_or(&default_dir);
            export(&pick(backend.as_deref())?, &id, target)
        }
    }
}

fn pick(name: Option<&str>) -> Result<Backend> {
    let mut all = backends();
    let names: Vec<&str> = all.iter().map(|b| b.name).collect();
    match name {
        Some(name) => {
            let at = all.iter().position(|b| b.name == name).ok_or_else(|| {
                anyhow!("this build hosts no `{name}` backend; it hosts {names:?}")
            })?;
            Ok(all.swap_remove(at))
        }
        None if all.len() == 1 => Ok(all.remove(0)),
        None if all.is_empty() => bail!("this build hosts no backend with device profiles"),
        None => bail!("name a backend: this build hosts {names:?}"),
    }
}

#[derive(serde::Serialize)]
struct Text {
    text: String,
}

impl ui::Report for Text {
    fn render(&self, _palette: &Palette) {
        print!("{}", self.text);
        if !self.text.ends_with('\n') {
            println!();
        }
    }
}

pub(crate) fn text(text: String) -> Answer {
    Answer::report(Text { text })
}

fn is_single_toml(path: &Path) -> bool {
    path.is_file()
        || path
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("toml"))
}

fn list(b: &Backend, profiles_path: &Path) -> Result<Answer> {
    let mut out = format!("{} profiles checked in with pie:\n", b.name);
    for (name, _) in b.shelf.seeded {
        out.push_str(&format!("  {}\n", name.trim_end_matches(".toml")));
    }
    if is_single_toml(profiles_path) {
        out.push_str(&format!(
            "pinned profile file {}:\n",
            ui::short_path(profiles_path)
        ));
        if profiles_path.is_file() {
            let stem = profiles_path
                .file_stem()
                .map(|s| s.to_string_lossy().into_owned())
                .unwrap_or_else(|| "profile".to_string());
            out.push_str(&format!("  {stem}\n"));
        } else {
            out.push_str("  none\n");
        }
        return Ok(text(out));
    }
    let dir = profiles_path.join(b.name).join("user");
    let mut users: Vec<String> = std::fs::read_dir(&dir)
        .map(|entries| {
            entries
                .filter_map(std::result::Result::ok)
                .map(|e| e.file_name().to_string_lossy().into_owned())
                .filter(|n| n.ends_with(".toml"))
                .map(|n| n.trim_end_matches(".toml").to_string())
                .collect()
        })
        .unwrap_or_default();
    users.sort();
    out.push_str(&format!("user profiles in {}:\n", ui::short_path(&dir)));
    if users.is_empty() {
        out.push_str("  none\n");
    }
    for id in users {
        out.push_str(&format!("  {id}\n"));
    }
    Ok(text(out))
}

fn dump(b: &Backend, device: Option<String>, dir: &std::path::Path) -> Result<Answer> {
    let registry = (b.registry)();
    let (device, facts) = match device {
        Some(name) => (name, profile::Facts::of(registry)),
        None => (b.probe)()
            .ok_or_else(|| anyhow!("no {} device answers here; name one with --device", b.name))?,
    };
    let probed = facts != profile::Facts::of(registry);
    let (profile, report) = if probed {
        (b.resolve)(&device, &facts, Some(dir))
    } else {
        b.shelf.read(registry, &device, Some(dir))
    };
    let mut out = format!("# {device}\n");
    if probed {
        out.push_str(&format!("# facts: {}\n", facts.describe().join(", ")));
    } else {
        out.push_str("# not probed: `target.assumes` was not checked against a device\n");
    }
    for (source, why) in &report.rejected {
        out.push_str(&format!("# {source} was not used: {why}\n"));
    }
    out.push_str(&format!("# layers: {}\n", report.describe()));
    out.push_str(&profile::render::dump(&profile));
    Ok(text(out))
}

fn export(b: &Backend, id: &str, profiles_path: &Path) -> Result<Answer> {
    let id = id.trim_end_matches(".toml");
    let user = if is_single_toml(profiles_path) {
        profiles_path.to_path_buf()
    } else {
        profiles_path
            .join(b.name)
            .join("user")
            .join(format!("{id}.toml"))
    };
    if let Ok(found) = std::fs::read_to_string(&user) {
        return Ok(text(found));
    }
    let file = format!("{id}.toml");
    let found =
        b.shelf.seeded.iter().find(|(name, _)| {
            *name == file || name.rsplit_once('/').is_some_and(|(_, n)| n == file)
        });
    match found {
        Some((_, found)) => Ok(text((*found).to_string())),
        None => bail!(
            "no {} profile `{id}`: neither {} nor a checked-in file",
            b.name,
            ui::short_path(&user)
        ),
    }
}
