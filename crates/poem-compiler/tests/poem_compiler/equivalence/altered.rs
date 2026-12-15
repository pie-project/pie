//! A program entry altered from its committed text, set against an older
//! deployment lane by lane: how a family's negative tests show that a wrong
//! width in an entry is caught. The entry is copied, edited, beside a copy of
//! the models directory's `lib/` (the one [`super::within`] names, if any),
//! and opened from there.

use poem::Platform;
use poem::star::{Program, Source, same_lanes};

use super::{Scratch, acts_by_group, knobs, models, root};

/// Whether the entry `entry`, its text edited by `edit`, serves what the
/// catalog's deployment `deployment` does: its lanes, then its whole graph.
pub fn altered_gate(
    deployment: &str,
    entry: &str,
    edit: impl FnOnce(String) -> String,
) -> Result<usize, String> {
    let d = poem_compiler::catalog::repository()
        .deployment(deployment)
        .ok_or_else(|| format!("the catalog serves no `{deployment}`"))?;
    let dir = Scratch::new("altered");
    let lib = dir.path().join("lib");
    std::fs::create_dir_all(&lib).expect("a scratch lib is made");
    for file in std::fs::read_dir(root().join("lib")).expect("models/lib is read") {
        let file = file.expect("a lib file");
        std::fs::copy(file.path(), lib.join(file.file_name())).expect("a lib file is copied");
    }
    let text = std::fs::read_to_string(root().join(entry)).expect("the entry is read");
    std::fs::write(dir.path().join(entry), edit(text)).expect("the altered entry is written");
    let program = Program::open(&Source::dir(dir.path()), entry)
        .map_err(|e| format!("`{entry}` does not open: {e:#}"))?;
    let mut knobs = knobs(d)?;
    if d.deploy.drafter.is_none() && program.parts().any(|p| p == "self") {
        knobs
            .parts
            .get_or_insert_with(Default::default)
            .insert("self".to_string());
    }
    acts_by_group(&mut knobs, program.groups())?;
    let old = d
        .package()
        .unwrap()
        .trace(&d.model.id, &d.deploy, &d.name, Platform::Cuda)
        .map_err(|e| format!("`{deployment}` does not trace: {e:#}"))?;
    let new = program
        .trace(&d.name, Platform::Cuda, &knobs)
        .map_err(|e| format!("`{entry}` does not trace: {e:#}"))?;
    let lanes = same_lanes(&old, &new).map_err(|e| format!("`{entry}`: {e}"))?;
    if let Some(how) = poem_ir::canon::difference(&old, &new) {
        return Err(format!("`{entry}`: the graphs differ: {how}"));
    }
    Ok(lanes)
}

/// How `entry`'s graph under `deployment`'s knobs, the weights of `group`
/// held at `dtype`, differs where the group's activations are quantized to
/// `act`: `None` where no product of the group takes them so.
pub fn acts_set_apart(
    deployment: &str,
    entry: &str,
    group: &str,
    dtype: poem::Dtype,
    act: poem_ir::ActQuant,
) -> Result<Option<String>, String> {
    let d = poem_compiler::catalog::repository()
        .deployment(deployment)
        .ok_or_else(|| format!("the catalog serves no `{deployment}`"))?;
    let program = Program::open(&Source::dir(root()), entry)
        .map_err(|e| format!("`{entry}` does not open: {e:#}"))?;
    let mut knobs = knobs(d)?;
    acts_by_group(&mut knobs, program.groups())?;
    for (name, _) in program.groups().iter().filter(|(_, g)| *g == group) {
        (knobs.precisions).insert(name.clone(), poem::Precision::of(dtype));
    }
    let traced = |knobs: &poem::star::Knobs| {
        program
            .trace(&d.name, Platform::Cuda, knobs)
            .map_err(|e| format!("`{entry}` does not trace: {e:#}"))
    };
    let plain = traced(&knobs)?;
    knobs.act.insert(group.to_string(), act);
    Ok(poem_ir::canon::difference(&plain, &traced(&knobs)?))
}

/// A models directory for [`super::within`]: a copy of `lib/` beside the
/// entries `entries`, each `(entry, was, is)` of `edits` replacing `was`
/// with `is` in its entry's text. An edit whose `was` its entry does not
/// hold panics.
pub fn altered_models(entries: &[&str], edits: &[(&str, &str, &str)]) -> Scratch {
    let dir = Scratch::new("altered-models");
    let lib = dir.path().join("lib");
    std::fs::create_dir_all(&lib).expect("a scratch lib is made");
    for file in std::fs::read_dir(models().join("lib")).expect("models/lib is read") {
        let file = file.expect("a lib file");
        std::fs::copy(file.path(), lib.join(file.file_name())).expect("a lib file is copied");
    }
    let mut texts: Vec<(&str, String)> = (entries.iter())
        .map(|&entry| {
            let text = std::fs::read_to_string(models().join(entry)).expect("the entry is read");
            (entry, text)
        })
        .collect();
    for &(entry, was, is) in edits {
        let (_, text) = (texts.iter_mut().find(|(e, _)| *e == entry))
            .unwrap_or_else(|| panic!("`{entry}` is not among the entries"));
        assert!(text.contains(was), "`{entry}` holds no {was:?}");
        *text = text.replace(was, is);
    }
    for (entry, text) in texts {
        std::fs::write(dir.path().join(entry), text).expect("an altered entry is written");
    }
    dir
}
