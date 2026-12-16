//! A program entry altered from its committed text, set against an older
//! deployment lane by lane: how a family's negative tests show that a wrong
//! width in an entry is caught. The entry is copied, edited, beside a copy of
//! the files the models directory's entries load (the one [`super::within`]
//! names, if any), and opened from there.

use poem::Platform;
use poem::star::{Program, Source};

use super::retired::older;
use super::{Scratch, acts_by_group, models, root};

/// Whether the entry `entry`, its text edited by `edit`, serves what the
/// catalog's deployment `deployment` does: its lanes, then its whole graph.
pub fn altered_gate(
    deployment: &str,
    entry: &str,
    edit: impl FnOnce(String) -> String,
) -> Result<usize, String> {
    let d = older(deployment)?;
    let dir = Scratch::new("altered");
    super::write_shared(dir.path(), &root());
    let text = std::fs::read_to_string(root().join(entry)).expect("the entry is read");
    std::fs::write(dir.path().join(entry), edit(text)).expect("the altered entry is written");
    let program = Program::open(&Source::dir(dir.path()), entry)
        .map_err(|e| format!("`{entry}` does not open: {e:#}"))?;
    let mut knobs = d.knobs()?;
    if d.deploy.drafter.is_none() && program.parts().any(|p| p == "self") {
        knobs
            .parts
            .get_or_insert_with(Default::default)
            .insert("self".to_string());
    }
    acts_by_group(&mut knobs, program.groups())?;
    let new = program
        .trace(&d.name, Platform::Cuda, &knobs)
        .map_err(|e| format!("`{entry}` does not trace: {e:#}"))?;
    d.same_graph(&new, entry)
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
    let d = older(deployment)?;
    let program = Program::open(&Source::dir(root()), entry)
        .map_err(|e| format!("`{entry}` does not open: {e:#}"))?;
    let mut knobs = d.knobs()?;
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
    knobs
        .act
        .get_or_insert_default()
        .insert(group.to_string(), act);
    Ok(poem_ir::canon::difference(&plain, &traced(&knobs)?))
}

/// A models directory for [`super::within`]: the files an entry loads
/// ([`super::write_shared`]) beside the entries `entries`, each
/// `(entry, was, is)` of `edits` replacing `was` with `is` in its entry's
/// text. An edit whose `was` its entry does not hold panics.
pub fn altered_models(entries: &[&str], edits: &[(&str, &str, &str)]) -> Scratch {
    let dir = Scratch::new("altered-models");
    super::write_shared(dir.path(), &models());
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
