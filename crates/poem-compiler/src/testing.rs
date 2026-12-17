//! The deployments tests name, in every crate that compiles a model: those
//! [`crate::catalog::deployment`] spells, and a program held at a mix of
//! precisions, which no one target is. A server reads a mix from the
//! checkpoint that stores it; a test without one names it, and the mixes
//! are stated for tests alone in `tests/mixes.json`, not here.

use std::path::Path;
use std::sync::{Arc, LazyLock};

use poem::Precision;
use poem::star::{Deploy, Knobs, Program, Source, precision_of};
use poem_ir::Dtype;

use crate::catalog::{self, Deployment};

/// A mix (`tests/mixes.json`, which says what one is): the entries it is
/// held in, by how their names start; its precisions as a name spells them;
/// and the precision each group of weights is held at, or each weight whose
/// name ends so, the later over the earlier.
#[derive(serde::Deserialize)]
struct Mix {
    entry: String,
    precisions: String,
    groups: Vec<(String, String)>,
}

/// The mixes tests name, read from the checkout the tests run in.
static MIXES: LazyLock<Vec<Mix>> = LazyLock::new(|| {
    #[derive(serde::Deserialize)]
    struct Mixes {
        mixes: Vec<Mix>,
    }
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/mixes.json");
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|why| panic!("{} is not read: {why}", path.display()));
    let mixes: Mixes = serde_json::from_str(&text)
        .unwrap_or_else(|why| panic!("{} does not parse: {why}", path.display()));
    mixes.mixes
});

/// The deployment `name` spells: one [`catalog::deployment`] knows, else
/// [`mixed`].
///
/// # Panics
///
/// Where `name` spells none, or its program does not serve it: a test names
/// a deployment it means to check.
#[must_use]
pub fn deployment(name: &str) -> Deployment {
    mixed(name)
        .or_else(|| catalog::deployment(name).cloned())
        .or_else(|| catalog::repository().parse(name))
        .unwrap_or_else(|| panic!("`{name}` spells no deployment"))
}

/// The deployment `name` spells by one of the mixes (`tests/mixes.json`):
/// `{entry}-{parts}-{precisions}-kv-{kv}`.
///
/// # Panics
///
/// Where its program does not serve it.
#[must_use]
pub fn mixed(name: &str) -> Option<Deployment> {
    let (entry, deploy, groups) = name.split_once('-').and_then(|(entry, rest)| {
        let held = |mix: &&Mix| {
            let words = format!("-{}-kv-", mix.precisions);
            entry.starts_with(&mix.entry) && format!("-{rest}").contains(&words)
        };
        let mix = MIXES.iter().find(held)?;
        Some((entry, catalog::spelled_deploy(entry, rest)?, &mix.groups))
    })?;
    let groups: Vec<(&str, &str)> = (groups.iter())
        .map(|(group, word)| (group.as_str(), word.as_str()))
        .collect();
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
