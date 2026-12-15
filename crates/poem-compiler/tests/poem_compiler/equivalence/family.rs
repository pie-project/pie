//! What a family's closure test asks of the gate, family by family: every
//! older deployment of a package gated against the program of its size,
//! over a checkpoint of that size; and a program's entry edited in memory,
//! set against an older deployment as the gate sets it, so a wrong number in
//! an entry is shown caught without writing one into the models directory.

use poem::Platform;
use poem::star::{Program, Source, same_lanes};

use std::collections::BTreeMap;

use super::{Ids, acts_by_group, gate, gate_as_stored, gate_by_target, knobs, models};

/// How many of a package's older deployments the closure gated: weight by
/// weight, by their one dtype as the import's target, and as the checkpoint
/// stores them.
#[derive(Debug, PartialEq, Eq)]
pub struct Gated {
    pub weighed: usize,
    pub targeted: usize,
    pub stored: usize,
}

/// Every older deployment of `package` gated against the entry `sizes`
/// names for its model id, over the checkpoint `checkpoint` writes for that
/// id in the layout `layout` names for the deployment (once each, in
/// `dir`): `gate` for each, `gate_by_target` for each stating one dtype, and
/// `gate_as_stored` for each `as_stored` names (those the checkpoint's
/// release stores as they are). A deployment no entry serves, or one that
/// fails, panics naming it.
pub fn closure(
    package: &str,
    sizes: &BTreeMap<&str, &str>,
    dir: &std::path::Path,
    layout: impl Fn(&str) -> &'static str,
    checkpoint: impl Fn(&str, &str, &std::path::Path) -> ztensor::Source,
    ids: Option<&Ids>,
    as_stored: impl Fn(&str) -> bool,
) -> Gated {
    let mut checkpoints: BTreeMap<String, ztensor::Source> = BTreeMap::new();
    let mut gated = Gated {
        weighed: 0,
        targeted: 0,
        stored: 0,
    };
    for d in poem_compiler::catalog::repository()
        .deployments()
        .filter(|d| d.package().is_some_and(|p| p.name() == package))
    {
        let id = d.model.id.as_str();
        let entry = sizes
            .get(id)
            .unwrap_or_else(|| panic!("`{}`: no program serves `{id}`", d.name));
        let held = layout(&d.name);
        let src = checkpoints
            .entry(format!("{id}-{held}"))
            .or_insert_with(|| {
                let at = dir.join(format!("{id}-{held}"));
                std::fs::create_dir_all(&at).expect("a checkpoint's directory is made");
                checkpoint(id, held, &at)
            });
        let alike = gate(&d.name, entry, Some(src), ids).unwrap_or_else(|e| panic!("{e}"));
        assert!(alike.contract, "{}: {alike:?}", d.name);
        let served = d
            .deploy
            .parts
            .iter()
            .filter(|p| alike.media.contains(p))
            .count();
        assert_eq!(served, alike.media.len(), "{}: {alike:?}", d.name);
        gated.weighed += 1;
        if d.deploy.weights.len() == 1 {
            gate_by_target(&d.name, entry, Some(src), ids).unwrap_or_else(|e| panic!("{e}"));
            gated.targeted += 1;
        }
        if as_stored(&d.name) {
            gate_as_stored(&d.name, entry, src, ids).unwrap_or_else(|e| panic!("{e}"));
            gated.stored += 1;
        }
    }
    gated
}

/// The program `entry` (a path under [`models`]), its text edited by
/// replacing `was` with `is`, opened beside the models directory's own
/// files.
pub fn edited(entry: &str, was: &str, is: &str) -> Result<Program, String> {
    edited_files(entry, &[(entry, was, is)])
}

/// The program `entry` (a path under [`models`]), each `(file, was, is)` of
/// `edits` replacing `was` with `is` in `file` (the entry or a `lib/` file),
/// opened beside the models directory's own files.
pub fn edited_files(entry: &str, edits: &[(&str, &str, &str)]) -> Result<Program, String> {
    let root = models();
    let mut files = vec![(
        entry.to_string(),
        std::fs::read_to_string(root.join(entry)).map_err(|e| format!("{entry}: {e}"))?,
    )];
    for lib in std::fs::read_dir(root.join("lib")).map_err(|e| e.to_string())? {
        let path = lib.map_err(|e| e.to_string())?.path();
        let name = path.file_name().unwrap().to_string_lossy().to_string();
        files.push((
            format!("lib/{name}"),
            std::fs::read_to_string(&path).map_err(|e| e.to_string())?,
        ));
    }
    for &(file, was, is) in edits {
        let (_, text) = files
            .iter_mut()
            .find(|(name, _)| name == file)
            .ok_or_else(|| format!("no `{file}` to edit"))?;
        if !text.contains(was) {
            return Err(format!("`{file}` holds no {was:?}"));
        }
        *text = text.replace(was, is);
    }
    let source = Source::files(files).map_err(|e| format!("{e:#}"))?;
    Program::open(&source, entry).map_err(|e| format!("`{entry}` edited does not open: {e:#}"))
}

/// Whether `program` traces lane by lane as the catalog's `deployment`
/// does under its knobs: the lanes compared, or the first that differs.
pub fn lanes_against(program: &Program, deployment: &str) -> Result<usize, String> {
    let d = poem_compiler::catalog::deployment(deployment)
        .ok_or_else(|| format!("the catalog serves no `{deployment}`"))?;
    let mut knobs = knobs(d)?;
    acts_by_group(&mut knobs, program.groups())?;
    let old = d
        .package()
        .unwrap()
        .trace(&d.model.id, &d.deploy, &d.name, Platform::Cuda)
        .map_err(|e| format!("`{deployment}` does not trace: {e:#}"))?;
    let new = program
        .trace(&d.name, Platform::Cuda, &knobs)
        .map_err(|e| format!("the program does not trace: {e:#}"))?;
    same_lanes(&old, &new)
}
