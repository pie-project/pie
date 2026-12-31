//! What of a release its program is served without, said by what it is for.

use std::collections::{BTreeSet, HashMap};
use std::path::Path;

use checkpoint::file::{Metadata, RawTensor};
use poem::star::Program;

/// What an import says it leaves out: a line for each thing its program
/// states that the release holds and no plane reads, none of one it has come
/// to read, and the tensors those lines speak for, by name.
pub struct LeftOut<'a> {
    pub lines: Vec<String>,
    pub tensors: BTreeSet<&'a str>,
}

/// What `program` states it leaves out of the release at `dir`.
pub fn stated<'a>(
    program: &Program,
    metadata: &'a Metadata,
    read: &BTreeSet<&str>,
    dir: &Path,
) -> LeftOut<'a> {
    let files: HashMap<u32, &Path> = (metadata.files.iter())
        .map(|file| (file.id.0, Path::new(file.path.as_str())))
        .collect();
    // (by how its name begins, or by the file or folder that holds it)
    let within = |tensor: &RawTensor, at: &str| {
        let held = files.get(&tensor.file_id.0);
        tensor.name.starts_with(at) || held.is_some_and(|file| file.starts_with(dir.join(at)))
    };
    let mut left = LeftOut {
        lines: Vec::new(),
        tensors: BTreeSet::new(),
    };
    for (what, at) in program.left_out() {
        let of: Vec<&str> = (metadata.weights())
            .filter(|tensor| at.iter().any(|at| within(tensor, at)))
            .map(|tensor| tensor.name.as_str())
            .collect();
        let unread = !of.is_empty() && of.iter().all(|name| !read.contains(name));
        let unopened = at.iter().any(|path| {
            let path = dir.join(path);
            path.exists() && !files.values().any(|file| file.starts_with(&path))
        });
        if unread || unopened {
            left.lines.push(format!("left out: {what}"));
            left.tensors.extend(of);
        }
    }
    left
}
