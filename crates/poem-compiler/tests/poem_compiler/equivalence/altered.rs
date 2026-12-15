//! A models directory of program entries altered from their committed text:
//! how a family whose program means to differ from its older package gates
//! the rest of it, each intended divergence taken out. The entries are
//! copied, edited, beside a copy of the models directory's `lib/`, and
//! [`super::within`] opens the gate's programs from there.

use super::{Scratch, models};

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
