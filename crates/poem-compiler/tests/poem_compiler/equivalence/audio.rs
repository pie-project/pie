//! Helpers the audio-in families' gates share: a program entry edited in
//! memory (a wrong width, say), traced against an older deployment.

use poem::Platform;
use poem::star::{Program, Source, same_lanes};

use super::{knobs, models};

/// The models directory's `lib/` files and the entry `entry` with `from`
/// replaced by `to`, as a source held in memory.
pub fn edited(entry: &str, from: &str, to: &str) -> Source {
    let root = models();
    let text = std::fs::read_to_string(root.join(entry)).expect("the entry is read");
    assert!(text.contains(from), "`{entry}` states no `{from}`");
    let mut files = vec![(entry.to_string(), text.replace(from, to))];
    for f in std::fs::read_dir(root.join("lib")).expect("lib/ is listed") {
        let path = f.expect("a lib file").path();
        if path.extension().is_some_and(|e| e == "poem") {
            let name = path.file_name().unwrap().to_string_lossy().to_string();
            files.push((
                format!("lib/{name}"),
                std::fs::read_to_string(&path).expect("a lib file is read"),
            ));
        }
    }
    Source::files(files).expect("the files are held")
}

/// Whether `entry`, `from` replaced by `to`, serves the deployment
/// `deployment` lane by lane: the lanes compared, or how they differ.
pub fn edited_lanes(deployment: &str, entry: &str, from: &str, to: &str) -> Result<usize, String> {
    let d = poem_compiler::catalog::deployment(deployment)
        .ok_or_else(|| format!("the catalog serves no `{deployment}`"))?;
    let program = Program::open(&edited(entry, from, to), entry)
        .map_err(|e| format!("`{entry}` does not open: {e:#}"))?;
    let k = knobs(d)?;
    let old = d
        .package
        .trace(&d.model.id, &d.deploy, &d.name, Platform::Cuda)
        .map_err(|e| format!("{e:#}"))?;
    let new = program
        .trace(&d.name, Platform::Cuda, &k)
        .map_err(|e| format!("{e:#}"))?;
    same_lanes(&old, &new).map_err(|e| e.to_string())
}

/// A fixture checkpoint of one size, written under a directory.
pub type Fixture = fn(&std::path::Path) -> ztensor::Source;

/// Every older deployment of the package `package` gated against the
/// program of its size (`moved`: model id, entry, its checkpoint): weight by
/// weight (`gate`), imported to its one dtype as its target
/// (`gate_by_target`) and, where it serves bf16 weights, its checkpoint as
/// stored (`gate_as_stored`). The counts gated each way.
pub fn gate_family(package: &str, moved: &[(&str, &str, Fixture)]) -> (usize, usize, usize) {
    use super::{Scratch, gate, gate_as_stored, gate_by_target};
    let (mut weighed, mut targeted, mut stored) = (0, 0, 0);
    for d in poem_compiler::catalog::repository()
        .deployments()
        .filter(|d| d.package.name() == package)
    {
        let id = d.model.id.as_str();
        let (_, entry, fixture) = moved
            .iter()
            .find(|(m, _, _)| *m == id)
            .unwrap_or_else(|| panic!("`{}`: no program serves `{id}`", d.name));
        let dir = Scratch::new(package);
        let src = fixture(dir.path());
        let alike = gate(&d.name, entry, Some(&src), None).unwrap_or_else(|e| panic!("{e}"));
        assert!(
            alike.contract && alike.media.is_empty(),
            "{}: {alike:?}",
            d.name
        );
        weighed += 1;
        if d.deploy.weights.len() == 1 {
            gate_by_target(&d.name, entry, Some(&src), None).unwrap_or_else(|e| panic!("{e}"));
            targeted += 1;
        }
        if d.deploy
            .weights
            .iter()
            .all(|w| w.dtype == poem::Dtype::Bf16)
        {
            gate_as_stored(&d.name, entry, &src, None).unwrap_or_else(|e| panic!("{e}"));
            stored += 1;
        }
    }
    (weighed, targeted, stored)
}

/// The tensor `name` of `tensors` edited by `f`; refused where there is none.
pub fn edit_tensor(tensors: &mut [super::Held], name: &str, f: impl FnOnce(&mut super::Held)) {
    let t = tensors
        .iter_mut()
        .find(|t| t.0 == name)
        .unwrap_or_else(|| panic!("the fixture holds no `{name}`"));
    f(t);
}
