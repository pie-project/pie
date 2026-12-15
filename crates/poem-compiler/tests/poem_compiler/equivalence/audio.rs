//! What the speech and audio families' fixtures share: a list of tensors a
//! checkpoint holds, built name by name.

use std::collections::BTreeMap;

use super::Held;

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
