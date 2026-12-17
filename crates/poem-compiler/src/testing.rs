//! The deployments tests name, in every crate that compiles a model: those
//! [`crate::catalog::deployment`] spells, and a program held at a mix of
//! precisions, which no one target is. A server reads a mix from the
//! checkpoint that stores it; a test without one names the precision of each
//! group itself, after an `@`:
//! `{deployment}@{group}={precision},...`, e.g.
//! `gpt_oss(size=20b)-bf16-mxfp4-kv-bf16@experts=mxfp4`. A group is a group of the
//! program's weights, or every weight whose name ends so (`.gate_up.gate`),
//! the later over the earlier; a group not named is bf16.

use std::sync::Arc;

use poem::Precision;
use poem::star::{Deploy, Knobs, Program, Source, precision_of};
use poem_ir::{Dtype, Platform, Trace};

use crate::catalog::{self, Deployment};

/// The deployment `name` spells: a mix ([`mixed`]), else one
/// [`catalog::deployment`] knows.
///
/// # Panics
///
/// Where `name` spells none, or its program does not serve it: a test names
/// a deployment it means to check.
#[must_use]
pub fn deployment(name: &str) -> Deployment {
    mixed(name)
        .or_else(|| catalog::deployment(name).cloned())
        .or_else(|| catalog::parse(name))
        .unwrap_or_else(|| panic!("`{name}` spells no deployment"))
}

/// `name` with deploy `words` (`-tp2`, `-l1`) after its own, before the
/// groups a mix states.
#[must_use]
pub fn with(name: &str, words: &str) -> String {
    match name.split_once('@') {
        Some((named, groups)) => format!("{named}{words}@{groups}"),
        None => format!("{name}{words}"),
    }
}

/// The mix `name` spells (`{deployment}@{group}={precision},...`), named
/// as the deployment before the `@`; `None` where it states no groups.
///
/// # Panics
///
/// Where the deployment before the `@` is spelled by no program, a group is
/// not `group=precision`, or its program does not serve it.
#[must_use]
pub fn mixed(name: &str) -> Option<Deployment> {
    let (name, groups) = name.split_once('@')?;
    let groups: Vec<(&str, &str)> = groups
        .split(',')
        .map(|group| {
            group
                .split_once('=')
                .unwrap_or_else(|| panic!("`{group}` of `{name}` is no `group=precision`"))
        })
        .collect();
    let (entry, rest) = name
        .split_once('-')
        .unwrap_or_else(|| panic!("`{name}` spells no deployment"));
    let deploy = catalog::spelled_deploy(entry, rest)
        .unwrap_or_else(|| panic!("`{name}` spells no deployment of `{entry}`"));
    Some(of_groups(name, entry, deploy, &groups))
}

/// The repository's program `entry` served as `deploy` states under `name`,
/// each of `groups` held at its precision.
fn of_groups(name: &str, entry: &str, deploy: Deploy, groups: &[(&str, &str)]) -> Deployment {
    let (stem, args) =
        catalog::spelled_program(entry).unwrap_or_else(|| panic!("`{entry}` spells no program"));
    let program = Program::open_with_args(
        &Source::dir(catalog::models_dir()),
        &format!("{stem}.poem"),
        &args,
    )
    .unwrap_or_else(|why| panic!("`{entry}` does not open: {why:#}"));
    let mut knobs = Knobs {
        kv: Some(deploy.kv),
        compute: Some(Dtype::Bf16),
        parts: Some((deploy.parts.iter().chain(&deploy.drafter).cloned()).collect()),
        layers: deploy.layers,
        yarn: deploy.yarn,
        // Exactly the activations the words spell: a group no word quantizes
        // reads them as they are, whatever the model states of its release.
        act: Some(Default::default()),
        ..Knobs::default()
    };
    for (group, word) in groups {
        let precision =
            precision_of(word).unwrap_or_else(|| panic!("no precision is spelled `{word}`"));
        let of = |weight: &str, g: &str| {
            g == *group || (group.starts_with('.') && weight.ends_with(group))
        };
        let mut held = 0;
        for (weight, _) in program.groups().iter().filter(|(w, g)| of(w, g)) {
            let stored = Precision::of(precision.dtype);
            knobs.precisions.insert(weight.clone(), stored);
            held += 1;
        }
        assert!(held > 0, "`{entry}` has no group `{group}`");
        if let Some(act) = precision.act {
            knobs
                .act
                .get_or_insert_default()
                .insert((*group).to_string(), act);
        }
    }
    let digest = program
        .digest()
        .unwrap_or_else(|why| panic!("`{entry}` has no digest: {why:#}"));
    Deployment::of_served(Arc::new(program), name, knobs, deploy, digest)
        .unwrap_or_else(|why| panic!("`{name}` is not served: {}", why.0))
}

/// Each of [`catalog::entries`] imported to each of `formats` (its weights' one dtype
/// and its kv), one rank and no part, under its test spelling
/// ([`catalog::deployment`]): what a sweep checks of the programs, which no catalog
/// row lists. A format a program refuses is left out, its reason printed; a
/// program that admits none of them panics, since the sweep would pass over
/// it unseen.
pub fn targets(formats: &[(Dtype, Dtype)]) -> impl Iterator<Item = &'static Deployment> + use<> {
    let entries = catalog::entries();
    let slots: Vec<std::sync::Mutex<Vec<&'static Deployment>>> = entries
        .iter()
        .map(|_| std::sync::Mutex::default())
        .collect();
    let refused = std::sync::Mutex::new(Vec::new());
    let next = std::sync::atomic::AtomicUsize::new(0);
    on_threads(entries.len(), || {
        loop {
            let at = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let Some(stem) = entries.get(at) else { break };
            let mut admitted = Vec::new();
            for &(weights, kv) in formats {
                let deploy = catalog::one_rank(weights, kv);
                let name = format!("{stem}-{deploy}");
                match catalog::spelled_target(&name, stem, deploy) {
                    Ok(d) => admitted.push(d),
                    Err(why) => eprintln!("no target `{name}`: {}", why.0),
                }
            }
            if admitted.is_empty() {
                refused
                    .lock()
                    .expect("the refusals' lock is poisoned")
                    .push(stem.as_str());
            }
            *slots[at].lock().expect("target slot") = admitted;
        }
    });
    let refused = refused
        .into_inner()
        .expect("the refusals' lock is poisoned");
    assert!(
        refused.is_empty(),
        "these programs admit none of {formats:?}, so a sweep passes over them: {refused:?}"
    );
    slots
        .into_iter()
        .flat_map(|slot| slot.into_inner().expect("target slot"))
}

/// The programs' targets `names` spell ([`catalog::deployment`]): a sweep's rows past
/// its formats, as a split, a part or a drafter. A target its program
/// refuses is left out, its reason printed; a name that spells none panics.
pub fn rows<'a>(names: &'a [&'a str]) -> impl Iterator<Item = &'static Deployment> + use<'a> {
    names.iter().filter_map(|name| {
        let (stem, deploy) = name
            .split_once('-')
            .and_then(|(stem, rest)| Some((stem, catalog::spelled_deploy(stem, rest)?)))
            .unwrap_or_else(|| panic!("`{name}` spells no target of a program"));
        catalog::spelled_target(name, stem, deploy)
            .inspect_err(|why| eprintln!("no target `{name}`: {}", why.0))
            .ok()
    })
}

/// `work` on as many threads as `items` and the machine allow, up to 32, each
/// taking items until none are left. On wasm32, which spawns no thread, the
/// caller's thread takes them all.
fn on_threads(items: usize, work: impl Fn() + Sync) {
    #[cfg(target_arch = "wasm32")]
    {
        let _ = items;
        work();
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let threads = std::thread::available_parallelism()
            .map_or(1, std::num::NonZero::get)
            .clamp(1, 32)
            .min(items.max(1));
        std::thread::scope(|scope| {
            for _ in 0..threads {
                scope.spawn(&work);
            }
        });
    }
}

/// `f` over each of `rows` with its trace on `platform`, where that builds:
/// tracing each once, on up to 32 threads. The results come back in the
/// order `rows` lists.
pub fn sweep_over<'a, T: Send>(
    rows: impl IntoIterator<Item = &'a Deployment>,
    platform: Platform,
    f: impl Fn(&Deployment, Trace) -> T + Sync,
) -> Vec<T> {
    let items: Vec<&Deployment> = rows.into_iter().collect();
    let slots: Vec<std::sync::Mutex<Option<T>>> =
        items.iter().map(|_| std::sync::Mutex::new(None)).collect();
    let next = std::sync::atomic::AtomicUsize::new(0);
    on_threads(items.len(), || {
        loop {
            let idx = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let Some(item) = items.get(idx) else {
                break;
            };
            if let Ok(trace) = item.try_trace(platform) {
                *slots[idx].lock().expect("sweep slot") = Some(f(item, trace));
            }
        }
    });
    slots
        .into_iter()
        .filter_map(|slot| slot.into_inner().expect("sweep slot"))
        .collect()
}
