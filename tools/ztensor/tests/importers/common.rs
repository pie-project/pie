//! A release written from names and shapes, and the check that an importer
//! reads one whole onto its program. Each family's tests use some of it.
#![allow(dead_code)]

use std::collections::BTreeSet;
use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};

use poem::Args;
use poem::star::{Knobs, Program, Source};

/// A dtype a release stores a tensor at, as safetensors names it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dtype {
    F32,
    F16,
    BF16,
    F8E4M3,
    I64,
    I32,
    U8,
}

impl Dtype {
    fn name(self) -> &'static str {
        match self {
            Dtype::F32 => "F32",
            Dtype::F16 => "F16",
            Dtype::BF16 => "BF16",
            Dtype::F8E4M3 => "F8_E4M3",
            Dtype::I64 => "I64",
            Dtype::I32 => "I32",
            Dtype::U8 => "U8",
        }
    }

    fn bytes(self) -> u64 {
        match self {
            Dtype::F32 | Dtype::I32 => 4,
            Dtype::F16 | Dtype::BF16 => 2,
            Dtype::F8E4M3 | Dtype::U8 => 1,
            Dtype::I64 => 8,
        }
    }
}

/// A release on disk: its directory, and the names of the tensors it holds.
pub struct Release {
    dir: tempfile::TempDir,
    pub names: Vec<String>,
}

impl Release {
    #[must_use]
    pub fn path(&self) -> &Path {
        self.dir.path()
    }

    /// Writes `contents` to the file `name` beside the weights: a
    /// `config.json` or a tokenizer an importer reads.
    pub fn with_file(self, name: &str, contents: &str) -> Release {
        std::fs::write(self.dir.path().join(name), contents).expect("the file is written");
        self
    }
}

/// The tensors `tensors` (name, shape, dtype), zero-valued, as one
/// `model.safetensors` in a fresh directory.
#[must_use]
pub fn release(tensors: &[(&str, &[usize], Dtype)]) -> Release {
    let mut held = Tensors::new("");
    for (name, shape, dtype) in tensors {
        held.put_as(name, shape, *dtype);
    }
    held.release()
}

/// The tensors of a release as a family's builder states them: each under
/// `prefix`, at `dtype` unless stated otherwise.
pub struct Tensors {
    prefix: String,
    dtype: Dtype,
    pub held: Vec<(String, Vec<usize>, Dtype)>,
}

impl Tensors {
    #[must_use]
    pub fn new(prefix: &str) -> Tensors {
        Tensors {
            prefix: prefix.to_string(),
            dtype: Dtype::BF16,
            held: Vec::new(),
        }
    }

    /// These, every tensor put from here on stored as `dtype`.
    #[must_use]
    pub fn at(mut self, dtype: Dtype) -> Tensors {
        self.dtype = dtype;
        self
    }

    /// These under another prefix from here on.
    pub fn under(&mut self, prefix: &str) {
        self.prefix = prefix.to_string();
    }

    /// The tensor `name`, `shape`.
    pub fn put(&mut self, name: impl AsRef<str>, shape: &[usize]) {
        let dtype = self.dtype;
        self.put_as(name, shape, dtype);
    }

    /// The tensor `name`, `shape`, stored as `dtype`.
    pub fn put_as(&mut self, name: impl AsRef<str>, shape: &[usize], dtype: Dtype) {
        self.held.push((
            format!("{}{}", self.prefix, name.as_ref()),
            shape.to_vec(),
            dtype,
        ));
    }

    /// A linear's `.weight` `[out, inp]`.
    pub fn linear(&mut self, stem: impl AsRef<str>, out: usize, inp: usize) {
        self.put(format!("{}.weight", stem.as_ref()), &[out, inp]);
    }

    /// A linear's `.weight` `[out, inp]` and `.bias` `[out]`.
    pub fn biased(&mut self, stem: impl AsRef<str>, out: usize, inp: usize) {
        self.linear(stem.as_ref(), out, inp);
        self.put(format!("{}.bias", stem.as_ref()), &[out]);
    }

    /// A norm's `.weight` and `.bias`, each `[dim]`.
    pub fn norm(&mut self, stem: impl AsRef<str>, dim: usize) {
        self.put(format!("{}.weight", stem.as_ref()), &[dim]);
        self.put(format!("{}.bias", stem.as_ref()), &[dim]);
    }

    /// A 1D convolution's `.weight` `[out, inp, taps]` and, with `bias`, its
    /// `.bias`.
    pub fn conv1d(
        &mut self,
        stem: impl AsRef<str>,
        out: usize,
        inp: usize,
        taps: usize,
        bias: bool,
    ) {
        self.put(format!("{}.weight", stem.as_ref()), &[out, inp, taps]);
        if bias {
            self.put(format!("{}.bias", stem.as_ref()), &[out]);
        }
    }

    /// These without the tensor `name`, which they hold.
    #[must_use]
    pub fn without(mut self, name: &str) -> Tensors {
        let at = self
            .held
            .iter()
            .position(|(n, _, _)| n == name)
            .unwrap_or_else(|| panic!("the release holds no `{name}`"));
        self.held.remove(at);
        self
    }

    /// These, zero-valued, as one `model.safetensors` in a fresh directory.
    #[must_use]
    pub fn release(self) -> Release {
        let dir = tempfile::tempdir().expect("a directory for the release");
        let names = self.held.iter().map(|(name, _, _)| name.clone()).collect();
        write_safetensors(&dir.path().join("model.safetensors"), &self.held);
        Release { dir, names }
    }
}

/// `tensors` as a safetensors file of zeros, the zeros a hole in the file.
fn write_safetensors(path: &Path, tensors: &[(String, Vec<usize>, Dtype)]) {
    let mut header = serde_json::Map::new();
    let mut at = 0u64;
    for (name, shape, dtype) in tensors {
        let size = shape.iter().map(|&d| d as u64).product::<u64>() * dtype.bytes();
        assert!(
            header
                .insert(
                    name.clone(),
                    serde_json::json!({
                        "dtype": dtype.name(),
                        "shape": shape,
                        "data_offsets": [at, at + size],
                    }),
                )
                .is_none(),
            "the release holds `{name}` twice"
        );
        at += size;
    }
    let mut text = serde_json::to_string(&header).expect("the header serializes");
    while !text.len().is_multiple_of(8) {
        text.push(' ');
    }
    let mut file = File::create(path).expect("the release is created");
    file.write_all(&(text.len() as u64).to_le_bytes())
        .and_then(|()| file.write_all(text.as_bytes()))
        .expect("the header is written");
    file.set_len(8 + text.len() as u64 + at)
        .expect("the data is sized");
}

/// The directory of architectures, `models/`.
#[must_use]
pub fn models() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../models")
}

/// The program `models/<arch>` makes of `args` (each `key=value`).
#[must_use]
pub fn program(arch: &str, args: &[&str]) -> Program {
    let args = Args::parse(args.iter().copied()).expect("the arguments parse");
    Program::open_with_args(&Source::dir(models()), arch, &args)
        .unwrap_or_else(|why| panic!("open {arch}: {why:#}"))
}

/// Reads `release` onto the program `models/<arch>` makes of `args`, by its
/// importer, each weight held at the precision the release stores it at
/// (a block-FP8 plane read as its codes and factors, not widened), and
/// asserts it reads the release whole: every weight the program declares is
/// read, and no tensor of the release is left unread.
pub fn reads_whole(arch: &str, args: &[&str], release: &Release) {
    let program = program(arch, args);
    let source = checkpoint::file::snapshot::open(release.path()).expect("the release opens");
    let knobs = Knobs {
        precisions: program
            .stored_precisions(&source)
            .unwrap_or_else(|why| panic!("{arch} {args:?} tells what the release stores: {why:#}")),
        ..Knobs::default()
    };
    let contract = program
        .import_canonical(&source, &knobs, program.importer().as_deref())
        .unwrap_or_else(|why| panic!("{arch} {args:?} reads the release: {why}"));
    let tensors = contract
        .tensors
        .iter()
        .chain(contract.groups.iter().flat_map(|g| g.tensors.iter()));
    let mut landed = BTreeSet::new();
    let mut read = BTreeSet::new();
    for tensor in tensors {
        landed.insert(tensor.name.as_str());
        read.extend(tensor.expr.sources());
    }
    let declared = program
        .declared_weights(&knobs)
        .unwrap_or_else(|why| panic!("{arch} {args:?} declares its weights: {why}"));
    let unlanded: Vec<&str> = declared
        .iter()
        .map(|w| w.name.as_str())
        .filter(|name| !landed.contains(name))
        .collect();
    assert!(
        unlanded.is_empty(),
        "{arch} {args:?} declares weights its importer reads nothing onto: {unlanded:?}"
    );
    let unread: Vec<&str> = release
        .names
        .iter()
        .map(String::as_str)
        .filter(|name| !read.contains(name))
        .collect();
    assert!(
        unread.is_empty(),
        "{arch} {args:?} leaves tensors of the release unread: {unread:?}"
    );
}
