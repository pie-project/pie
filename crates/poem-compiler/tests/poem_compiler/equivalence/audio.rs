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
    let old = (d.package())
        .ok_or_else(|| format!("no older package serves `{deployment}`"))?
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
        .filter(|d| d.package().is_some_and(|p| p.name() == package))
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

/// A size whose program departs from its older deployment on purpose: the
/// older package lacks what the release states, and the program follows
/// the release. `shows` is what the gate's difference names.
pub struct Divergence<'a> {
    pub model: &'a str,
    pub why: &'a str,
    pub shows: &'a str,
}

/// [`gate_family`], save the sizes `diverging` names: each of their
/// deployments is shown to differ from the program where the divergence
/// says (the reason recorded with it), and the program is shown to serve
/// the fixture alone, at the deployment's precisions and imported to its
/// one dtype. The counts gated each way, and the deployments diverging.
pub fn gate_family_diverging(
    package: &str,
    moved: &[(&str, &str, Fixture)],
    diverging: &[Divergence],
) -> (usize, usize, usize, usize) {
    use super::{Scratch, gate, gate_as_stored, gate_by_target};
    let (mut weighed, mut targeted, mut stored, mut diverged) = (0, 0, 0, 0);
    for d in poem_compiler::catalog::repository()
        .deployments()
        .filter(|d| d.package().is_some_and(|p| p.name() == package))
    {
        let id = d.model.id.as_str();
        let (_, entry, fixture) = moved
            .iter()
            .find(|(m, _, _)| *m == id)
            .unwrap_or_else(|| panic!("`{}`: no program serves `{id}`", d.name));
        let dir = Scratch::new(package);
        let src = fixture(dir.path());
        if let Some(why) = diverging.iter().find(|v| v.model == id) {
            let differs = gate(&d.name, entry, Some(&src), None)
                .expect_err(&format!("{}: diverges ({})", d.name, why.why));
            assert!(
                differs.contains(why.shows),
                "{}: diverges ({}) where it names `{}`: {differs}",
                d.name,
                why.why,
                why.shows
            );
            served_alone(d, entry, &src, false).unwrap_or_else(|e| panic!("{e}"));
            if d.deploy.weights.len() == 1 {
                served_alone(d, entry, &src, true).unwrap_or_else(|e| panic!("{e}"));
            }
            diverged += 1;
            continue;
        }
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
    (weighed, targeted, stored, diverged)
}

/// [`served_alone`], the deployment by its name.
pub fn serves_alone(
    deployment: &str,
    entry: &str,
    src: &ztensor::Source,
    targeted: bool,
) -> Result<(), String> {
    let d = poem_compiler::catalog::deployment(deployment)
        .ok_or_else(|| format!("the catalog serves no `{deployment}`"))?;
    served_alone(d, entry, src, targeted)
}

/// The program `entry` alone, at the deployment `d`'s knobs (or imported
/// to its one dtype, `targeted`): it traces, imports the checkpoint `src`,
/// and plans its load.
fn served_alone(
    d: &poem_compiler::catalog::Deployment,
    entry: &str,
    src: &ztensor::Source,
    targeted: bool,
) -> Result<(), String> {
    let program = Program::open(&Source::dir(models()), entry)
        .map_err(|e| format!("`{entry}` does not open: {e:#}"))?;
    let mut k = knobs(d)?;
    super::acts_by_group(&mut k, program.groups())?;
    if targeted {
        k.precisions.clear();
        k.weights = Some(d.deploy.weights[0].dtype);
    }
    program
        .trace(&d.name, Platform::Cuda, &k)
        .map_err(|e| format!("`{entry}` does not trace: {e:#}"))?;
    let is = program
        .import(src, Platform::Cuda, &k)
        .map_err(|e| format!("`{entry}` does not import the checkpoint: {e}"))?;
    let held = checkpoint::file::zt::describe(src)
        .map_err(|e| format!("the checkpoint is not described: {e}"))?;
    checkpoint::plan::build::build(&held, &is, checkpoint::plan::StorageTarget::default())
        .map_err(|e| format!("`{entry}` does not plan its load of the checkpoint: {e:#}"))?;
    Ok(())
}

/// Whether `entry`, `from` replaced by `to`, traces as `entry` does at the
/// deployment `deployment`'s knobs: the lanes compared, or how they differ.
/// For a size whose program diverges from its older deployment, the
/// program is its own reference.
pub fn edited_against_itself(
    deployment: &str,
    entry: &str,
    from: &str,
    to: &str,
) -> Result<usize, String> {
    let d = poem_compiler::catalog::deployment(deployment)
        .ok_or_else(|| format!("the catalog serves no `{deployment}`"))?;
    let k = knobs(d)?;
    let trace = |source: &Source| {
        Program::open(source, entry)
            .map_err(|e| format!("`{entry}` does not open: {e:#}"))?
            .trace(&d.name, Platform::Cuda, &k)
            .map_err(|e| format!("{e:#}"))
    };
    let (was, is) = (
        trace(&Source::dir(models()))?,
        trace(&edited(entry, from, to))?,
    );
    same_lanes(&was, &is).map_err(|e| e.to_string())
}

/// The tensor `name` of `tensors` edited by `f`; refused where there is none.
pub fn edit_tensor(tensors: &mut [super::Held], name: &str, f: impl FnOnce(&mut super::Held)) {
    let t = tensors
        .iter_mut()
        .find(|t| t.0 == name)
        .unwrap_or_else(|| panic!("the fixture holds no `{name}`"));
    f(t);
}
