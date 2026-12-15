//! Helpers the audio families' gates share: a program entry edited in memory
//! (a wrong width, say), traced against an older deployment, and a list of
//! tensors a checkpoint holds, built name by name.

use std::collections::BTreeMap;

use poem::Platform;
use poem::star::{Program, Source, same_lanes};

use super::{Held, knobs, models};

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

/// A fixture checkpoint's tensors, each bf16 unless put otherwise, every
/// name under `prefix`.
pub struct Tensors {
    pub prefix: String,
    pub held: Vec<Held>,
}

impl Tensors {
    pub fn new(prefix: &str) -> Tensors {
        Tensors {
            prefix: prefix.to_string(),
            held: Vec::new(),
        }
    }

    /// The tensor `name`, `shape`, bf16.
    pub fn put(&mut self, name: impl AsRef<str>, shape: Vec<u64>) {
        self.put_as(name, shape, "BF16");
    }

    /// The tensor `name`, `shape`, stored as `dtype`.
    pub fn put_as(&mut self, name: impl AsRef<str>, shape: Vec<u64>, dtype: &'static str) {
        self.held
            .push((format!("{}{}", self.prefix, name.as_ref()), shape, dtype));
    }

    /// A PyTorch linear's `.weight` (`[out, inp]`) under `stem`.
    pub fn linear(&mut self, stem: impl AsRef<str>, out: u64, inp: u64) {
        self.put(format!("{}.weight", stem.as_ref()), vec![out, inp]);
    }

    /// A PyTorch linear's `.weight` and `.bias` under `stem`.
    pub fn biased(&mut self, stem: impl AsRef<str>, out: u64, inp: u64) {
        self.linear(stem.as_ref(), out, inp);
        self.put(format!("{}.bias", stem.as_ref()), vec![out]);
    }

    /// A LayerNorm's `.weight` and `.bias` under `stem`.
    pub fn norm(&mut self, stem: impl AsRef<str>, dim: u64) {
        self.put(format!("{}.weight", stem.as_ref()), vec![dim]);
        self.put(format!("{}.bias", stem.as_ref()), vec![dim]);
    }

    /// A PyTorch 1D convolution's `.weight` (`[out, inp, taps]`) and, if
    /// `bias`, its `.bias`, under `stem`.
    pub fn conv1d(&mut self, stem: impl AsRef<str>, out: u64, inp: u64, taps: u64, bias: bool) {
        self.put(format!("{}.weight", stem.as_ref()), vec![out, inp, taps]);
        if bias {
            self.put(format!("{}.bias", stem.as_ref()), vec![out]);
        }
    }
}

/// How the program `entry`, its text's `from` replaced by `to` (one width
/// off, say), traces otherwise than the catalog's `deployment`: the first
/// lane or graph difference, named. Panics where it traces alike.
pub fn traced_otherwise(deployment: &str, entry: &str, from: &str, to: &str) -> String {
    use poem::star::{Program, Source, same_lanes};
    let models = super::models();
    let mut files = BTreeMap::new();
    let text = std::fs::read_to_string(models.join(entry)).expect("the entry is read");
    assert!(text.contains(from), "`{entry}` holds no {from:?}");
    files.insert(entry.to_string(), text.replacen(from, to, 1));
    for lib in std::fs::read_dir(models.join("lib")).expect("lib is listed") {
        let path = lib.expect("a lib file").path();
        let name = format!("lib/{}", path.file_name().unwrap().to_string_lossy());
        files.insert(
            name,
            std::fs::read_to_string(&path).expect("a lib file is read"),
        );
    }
    let source = Source::files(files).expect("the files are held");
    let program = Program::open(&source, entry).expect("the program opens");
    let d = poem_compiler::catalog::deployment(deployment).expect("the deployment");
    let knobs = super::knobs(d).expect("its knobs");
    let platform = poem::Platform::Cuda;
    let old = d
        .package()
        .expect("an older package serves it")
        .trace(&d.model.id, &d.deploy, &d.name, platform)
        .expect("the older deployment traces");
    let new = match program.trace(&d.name, platform, &knobs) {
        Ok(new) => new,
        Err(e) => return format!("{e:#}"),
    };
    match same_lanes(&old, &new) {
        Err(why) => why,
        Ok(_) => poem_ir::canon::difference(&old, &new)
            .unwrap_or_else(|| panic!("`{entry}` with {to:?} traces as `{deployment}` does")),
    }
}

/// Every older deployment of the catalog's `package` gated against the
/// entry `moved` names for its model id (`gate`), and, where it states one
/// dtype, imported to it as its target (`gate_by_target`): the counts of
/// each. Panics naming the first that fails, or a model id no entry serves.
pub fn served_every(package: &str, moved: &[(&str, &str)]) -> (usize, usize) {
    let moved: BTreeMap<&str, &str> = moved.iter().copied().collect();
    let (mut weighed, mut targeted) = (0, 0);
    for d in poem_compiler::catalog::repository()
        .deployments()
        .filter(|d| d.package().is_some_and(|p| p.name() == package))
    {
        let id = d.model.id.as_str();
        let entry = moved
            .get(id)
            .unwrap_or_else(|| panic!("`{}`: no program serves `{id}`", d.name));
        super::gate(&d.name, entry, None, None).unwrap_or_else(|e| panic!("{e}"));
        weighed += 1;
        if d.deploy.weights.len() == 1 {
            super::gate_by_target(&d.name, entry, None, None).unwrap_or_else(|e| panic!("{e}"));
            targeted += 1;
        }
    }
    (weighed, targeted)
}

/// Each of `deployments` gated against `entry` reading `src` (`gate`), and
/// imported to its one dtype as its target (`gate_by_target`); the first,
/// a deployment serving what the release stores, as stored too
/// (`gate_as_stored`). Panics naming the first that fails.
pub fn reads_release(entry: &str, src: &ztensor::Source, deployments: &[&str]) {
    for d in deployments {
        let alike = super::gate(d, entry, Some(src), None).unwrap_or_else(|e| panic!("{e}"));
        assert!(alike.contract, "{d}: {alike:?}");
        let alike =
            super::gate_by_target(d, entry, Some(src), None).unwrap_or_else(|e| panic!("{e}"));
        assert!(alike.contract, "{d}: {alike:?}");
    }
    let d = deployments[0];
    let alike = super::gate_as_stored(d, entry, src, None).unwrap_or_else(|e| panic!("{e}"));
    assert!(alike.contract, "{d}: {alike:?}");
}

/// The released tokenizer of `repo` (`org--name` under the end-to-end
/// suite's sources, at `file` in it) read as the program `entry`'s spec
/// states: its vocabulary count and each special it pins, and texts as the
/// release's own tokenizer encoded them.
pub fn reads_released_tokenizer(entry: &str, repo: &str, file: &str) {
    let home = std::env::var("HOME").unwrap_or_else(|_| "/root".to_string());
    let release = std::path::Path::new(&home)
        .join(".cache/pie-e2e/sources")
        .join(repo);
    let program = poem::star::Program::open(&poem::star::Source::dir(super::models()), entry)
        .unwrap_or_else(|e| panic!("`{entry}` does not open: {e:#}"));
    let (spec, _) = &program.tokenizers()["tokenizer"];
    // A pair (`vocab.json+merges.txt`) is read together, and a character
    // map (`config.json#vocab`) under its key, as a load reads them.
    let tokenizer = if let Some((vocab, merges)) = file.split_once('+') {
        tokenizer::Tokenizer::from_spec_pair(spec, &release.join(vocab), &release.join(merges))
    } else if let Some((config, key)) = file.split_once('#') {
        tokenizer::Tokenizer::from_spec_char_map(spec, &release.join(config), key)
    } else {
        tokenizer::Tokenizer::from_spec_file(spec, &release.join(file))
    }
    .unwrap_or_else(|e| panic!("`{entry}`: {e:#}"));
    // Where the release's own tokenizer encoded texts (the fixture
    // `tests/fixtures/<entry's family>_encoded.json`), each encodes alike.
    let family = entry
        .trim_end_matches(".poem")
        .rsplit_once('_')
        .map_or(entry, |(family, _size)| family);
    let fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join(format!("tests/fixtures/{family}_encoded.json"));
    if let Ok(text) = std::fs::read_to_string(&fixture) {
        let json: serde_json::Value = serde_json::from_str(&text).expect("the fixture parses");
        for (text, ids) in json["encoded"].as_object().expect("`encoded`") {
            let want: Vec<u32> = serde_json::from_value(ids.clone()).expect("ids");
            assert_eq!(tokenizer.encode(text), want, "`{entry}` encodes {text:?}");
        }
    }
}
