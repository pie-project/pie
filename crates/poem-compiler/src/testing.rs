//! The deployments tests name, in every crate that compiles a model: those
//! [`crate::catalog::deployment`] spells, and a program held at a mix of
//! precisions, which no one target is. A server reads a mix from the
//! checkpoint that stores it; a test without one names it here.

use std::path::Path;
use std::sync::Arc;

use poem::Precision;
use poem::star::{Deploy, Knobs, Program, Source, precision_of};
use poem_ir::Dtype;

use crate::catalog::{self, Deployment};

/// A mix: the entries it is held in, by how their names start, its
/// precisions as a name spells them, and the one each group of weights is
/// held at, or each weight whose name ends so (`.gate_up.gate`), the later
/// over the earlier. A group not named is bf16.
type Mix = (
    &'static str,
    &'static str,
    &'static [(&'static str, &'static str)],
);

const MIXES: &[Mix] = &[
    ("deepseek_v4", "bf16-mxfp4", &[("experts", "mxfp4")]),
    (
        "deepseek_v4_",
        "fp8b128a8-mxfp4a8",
        &[("proj", "fp8b128a8"), ("experts", "mxfp4a8")],
    ),
    (
        "deepseek_v41_",
        "u4g64-mxfp4",
        &[
            ("proj", "u4g64"),
            ("dense", "u4g64"),
            ("experts", "mxfp4"),
            ("table", "mxfp8"),
        ],
    ),
    (
        "deepseek_v41_",
        "fp8b32a8g32-mxfp4a8g32",
        &[
            ("proj", "fp8b32a8g32"),
            ("experts", "mxfp4a8g32"),
            ("table", "mxfp8"),
        ],
    ),
    // Every gate but the last layer's in groups of 32.
    (
        "deepseek_v4_flash_mini",
        "u4g64-u2g64",
        &[
            ("proj", "u4g64"),
            ("dense", "u4g64"),
            ("experts", "u2g64"),
            (".gate_up.gate", "u2g32"),
            (".4.mlp.gate_up.gate", "u2g64"),
        ],
    ),
    (
        "glm47",
        "bf16-nvfp4a4-nvfp4",
        &[("experts", "nvfp4a4"), ("mlp", "nvfp4")],
    ),
];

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

/// The deployment `name` spells by one of [`MIXES`]:
/// `{entry}-{parts}-{precisions}-kv-{kv}`.
///
/// # Panics
///
/// Where its program does not serve it.
#[must_use]
pub fn mixed(name: &str) -> Option<Deployment> {
    let (entry, deploy, groups) = name.split_once('-').and_then(|(entry, rest)| {
        let held = |mix: &&Mix| {
            let words = format!("-{}-kv-", mix.1);
            entry.starts_with(mix.0) && format!("-{rest}").contains(&words)
        };
        let (.., groups) = MIXES.iter().find(held)?;
        Some((entry, catalog::spelled_deploy(entry, rest)?, *groups))
    })?;
    Some(of_groups(name, entry, deploy, groups))
}

/// The repository's program `entry` served as `deploy` states under `name`,
/// each of `groups` held at its precision.
fn of_groups(name: &str, entry: &str, deploy: Deploy, groups: &[(&str, &str)]) -> Deployment {
    let models = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models");
    let program = Program::open(&Source::dir(&models), &format!("{entry}.poem"))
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
