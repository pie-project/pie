use anyhow::{Result, anyhow, bail};
use clap::Subcommand;
use worker::disk::{self, Reclaim};

use crate::ui::{self, Align, Answer, Mark, Palette, Row, Table};

#[derive(Subcommand, Debug)]
pub enum CacheCmd {
    List,

    /// List saved working-set names in a tenant while the server is stopped.
    ListSaved {
        #[arg(long)]
        tenant: String,
        #[arg(long)]
        prefix: String,
    },

    /// Delete one saved working-set name while the server is stopped.
    DeleteSaved {
        #[arg(long)]
        tenant: String,
        name: String,
    },

    Clear {
        names: Vec<String>,
        #[arg(long)]
        yes: bool,
    },
}

pub fn run(cmd: CacheCmd) -> Result<Answer> {
    match cmd {
        CacheCmd::List => list(),
        CacheCmd::ListSaved { tenant, prefix } => {
            let root = disk::saved_states_dir(&crate::paths::pie_home());
            Ok(Answer::report(SavedNames(runtime::list_saved(
                &root, &tenant, &prefix,
            )?)))
        }
        CacheCmd::DeleteSaved { tenant, name } => {
            runtime::delete_saved(
                &disk::saved_states_dir(&crate::paths::pie_home()),
                &tenant,
                &name,
            )?;
            Ok(Answer::did(format!("deleted saved name {name:?}")))
        }
        CacheCmd::Clear { names, yes } => clear(names, yes),
    }
}

#[derive(serde::Serialize)]
#[serde(transparent)]
struct SavedNames(serde_json::Value);

impl ui::Report for SavedNames {
    fn render(&self, _: &Palette) {
        for row in self.0["snapshots"].as_array().into_iter().flatten() {
            println!("{}", row["name"].as_str().unwrap_or_default());
        }
    }
}

#[derive(serde::Serialize)]
pub struct CacheReport {
    home: std::path::PathBuf,
    entries: Vec<CacheRow>,
    reclaimable_bytes: u64,
    on_request_bytes: u64,
}

#[derive(serde::Serialize)]
struct CacheRow {
    name: &'static str,
    path: std::path::PathBuf,
    what: &'static str,
    reclaim: &'static str,
    exists: bool,
    bytes: u64,
}

impl ui::Report for CacheReport {
    fn render(&self, palette: &Palette) {
        println!(
            "{} {}",
            palette.dim("pie writes under"),
            palette.bold(ui::short_path(&self.home))
        );
        let mut table = Table::new([Align::Left, Align::Right, Align::Left], 2);
        for row in &self.entries {
            let mark = if row.exists {
                Mark::Plain
            } else {
                Mark::Absent
            };
            table.push(Row::new(
                mark,
                [
                    row.name.to_string(),
                    if row.exists {
                        ui::bytes(row.bytes)
                    } else {
                        String::new()
                    },
                    match row.reclaim {
                        "safe" => "",
                        "on-request" => "kept unless asked",
                        _ => "never reclaimed",
                    }
                    .to_string(),
                ],
            ));
        }
        table.print(palette);

        println!();
        if self.reclaimable_bytes == 0 && self.on_request_bytes == 0 {
            println!("  nothing to reclaim");
        } else {
            println!(
                "  {} reclaimable, {} more if asked",
                ui::bytes(self.reclaimable_bytes),
                ui::bytes(self.on_request_bytes)
            );
        }
    }
}

fn list() -> Result<Answer> {
    let entries = disk::entries(
        &crate::paths::pie_home(),
        Some(crate::local::hf::resolve_cache_dir()),
    );
    let home = crate::paths::pie_home();

    let measured: Vec<(disk::Entry, bool, u64)> = entries
        .into_iter()
        .map(|entry| {
            let exists = entry.path.exists();
            let size = if exists { entry.size() } else { 0 };
            (entry, exists, size)
        })
        .collect();

    let reclaimable: u64 = measured
        .iter()
        .filter(|(entry, _, _)| entry.reclaim == Reclaim::Safe)
        .map(|(_, _, size)| *size)
        .sum();
    let on_request: u64 = measured
        .iter()
        .filter(|(entry, _, _)| entry.reclaim == Reclaim::OnRequest)
        .map(|(_, _, size)| *size)
        .sum();

    Ok(Answer::report(CacheReport {
        home,
        entries: measured
            .into_iter()
            .map(|(entry, exists, bytes)| CacheRow {
                name: entry.name,
                path: entry.path,
                what: entry.what,
                reclaim: match entry.reclaim {
                    Reclaim::Safe => "safe",
                    Reclaim::OnRequest => "on-request",
                    Reclaim::Never => "never",
                },
                exists,
                bytes,
            })
            .collect(),
        reclaimable_bytes: reclaimable,
        on_request_bytes: on_request,
    }))
}

fn selected(names: &[String]) -> Result<Vec<disk::Entry>> {
    let all = disk::entries(
        &crate::paths::pie_home(),
        Some(crate::local::hf::resolve_cache_dir()),
    );
    if names.is_empty() {
        return Ok(all
            .into_iter()
            .filter(|e| e.reclaim == Reclaim::Safe)
            .collect());
    }
    let mut chosen = Vec::new();
    for name in names {
        let entry = all
            .iter()
            .find(|e| e.name == name)
            .ok_or_else(|| {
                let known: Vec<&str> = all.iter().map(|e| e.name).collect();
                anyhow!(
                    "unknown entry {name:?}; `pie cache list` shows: {}",
                    known.join(", ")
                )
            })?
            .clone();
        if entry.reclaim == Reclaim::Never {
            bail!(
                "{name} is authored, not derived, and is never cleared; \
                 delete it yourself if you mean to"
            );
        }
        chosen.push(entry);
    }
    Ok(chosen)
}

fn clear(names: Vec<String>, skip_confirm: bool) -> Result<Answer> {
    let chosen = selected(&names)?;
    let present: Vec<(disk::Entry, u64)> = chosen
        .into_iter()
        .filter(|entry| entry.path.exists())
        .map(|entry| {
            let size = entry.size();
            (entry, size)
        })
        .collect();

    if present.is_empty() {
        return Ok(Answer::noop("nothing to clear"));
    }

    let total: u64 = present.iter().map(|(_, size)| *size).sum();
    for (entry, size) in &present {
        println!(
            "  {:<12} {:>8}  {}",
            entry.name,
            ui::bytes(*size),
            entry.path.display()
        );
    }
    println!();

    if !skip_confirm {
        let question = format!(
            "Delete {} from {} entries?",
            ui::bytes(total),
            present.len()
        );
        if !ui::confirm(&question, "pie cache clear --yes")? {
            return Ok(Answer::noop("aborted; nothing was deleted"));
        }
    }

    let mut freed = 0u64;
    for (entry, size) in &present {
        match entry.remove() {
            Ok(()) => freed += size,
            Err(error) => eprintln!("  ! {}: {error}", entry.path.display()),
        }
    }
    Ok(Answer::did(format!("freed {}", ui::bytes(freed))))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_names_selects_exactly_the_safe_entries() {
        let chosen = selected(&[]).unwrap();
        assert!(!chosen.is_empty());
        assert!(chosen.iter().all(|e| e.reclaim == Reclaim::Safe));
        assert!(
            chosen
                .iter()
                .all(|e| e.name != "artifacts" && e.name != "models")
        );
    }
}
