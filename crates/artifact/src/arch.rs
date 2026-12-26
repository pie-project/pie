//! What a boot or an import names a model by: an architecture file
//! (`[model] arch`, `--arch qwen35.poem`) and its arguments (`[model] args`,
//! `-a size=4b`), which its entry's `def model(...)` is called with.

use std::path::Path;

use checkpoint::file::serve::{PoemPointer, Pointers};
use poem::{Arg, Args};
use ztensor::format::cbor::Value;

use crate::catalog::Refused;

/// An architecture file and the arguments it is served or imported under.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Arch {
    /// The file with its extension (`qwen35.poem`), looked up among the
    /// installed models; or a path to one (it holds a separator), opened as
    /// it is.
    pub file: String,
    pub args: Args,
}

impl Arch {
    /// `file` under `args`.
    #[must_use]
    pub fn new(file: &str, args: Args) -> Arch {
        Arch {
            file: file.to_string(),
            args,
        }
    }

    /// `file` under the arguments a config's `[model] args` table states.
    ///
    /// # Errors
    ///
    /// A value that is no scalar.
    pub fn of_table(file: &str, table: &toml::Table) -> Result<Arch, Refused> {
        let mut args = Args::new();
        for (key, value) in table {
            let arg = match value {
                toml::Value::String(text) => Arg::Str(text.clone()),
                toml::Value::Integer(i) => Arg::Int(*i),
                toml::Value::Float(f) => Arg::Float(*f),
                toml::Value::Boolean(b) => Arg::Bool(*b),
                other => {
                    return Err(Refused(format!(
                        "model.args.{key} = {other}: an argument is a scalar"
                    )));
                }
            };
            args.set(key, arg);
        }
        Ok(Arch::new(file, args))
    }

    /// The architecture the artifact at `artifact` names, and its driver's
    /// file where it names one.
    ///
    /// # Errors
    ///
    /// An unreadable file, or one naming no .poem, as an earlier pie wrote.
    pub fn of_artifact(artifact: &Path) -> Result<(Arch, Option<String>), Refused> {
        let shown = artifact.display();
        let pointers =
            Pointers::of(artifact).map_err(|why| Refused(format!("cannot read {shown}: {why}")))?;
        let Some(poem) = pointers.poem else {
            return Err(Refused(format!(
                "`{shown}` names no .poem: an earlier pie wrote it. Import its release again."
            )));
        };
        let mut args = Args::new();
        for (key, value) in poem.args {
            let arg = match value {
                Value::Text(text) => Arg::Str(text),
                Value::Bool(b) => Arg::Bool(b),
                Value::Float(f) => Arg::Float(f),
                Value::Uint(i) if i64::try_from(i).is_ok() => Arg::Int(i as i64),
                Value::Nint(i) if i64::try_from(i).is_ok() => Arg::Int(-1 - i as i64),
                other => {
                    return Err(Refused(format!(
                        "`{shown}` states `{key}` of its .poem as {other:?}, no scalar"
                    )));
                }
            };
            args.set(&key, arg);
        }
        Ok((Arch::new(&poem.file, args), pointers.driver))
    }

    /// The architecture serving the artifact at `artifact`: the one it names,
    /// as `stated` changes it ([`Self::restated`]).
    ///
    /// # Errors
    ///
    /// As [`Self::of_artifact`].
    pub fn serving(artifact: &Path, stated: Option<&Arch>) -> Result<Arch, Refused> {
        let (named, _) = Arch::of_artifact(artifact)?;
        Ok(match stated {
            Some(stated) => named.restated(stated.clone()),
            None => named,
        })
    }

    /// What an artifact names this architecture by.
    #[must_use]
    pub fn pointer(&self) -> PoemPointer {
        let value = |arg: &Arg| match arg {
            Arg::Bool(b) => Value::Bool(*b),
            Arg::Int(i) => match u64::try_from(*i) {
                Ok(i) => Value::Uint(i),
                Err(_) => Value::Nint((-1 - *i) as u64),
            },
            Arg::Float(f) => Value::Float(*f),
            Arg::Str(text) => Value::Text(text.clone()),
        };
        PoemPointer {
            file: self.file.clone(),
            args: (self.args.iter())
                .map(|(key, arg)| (key.to_string(), value(arg)))
                .collect(),
        }
    }

    /// `self` as `stated` changes it: another file, under its arguments
    /// alone; the same, each argument over its own.
    #[must_use]
    pub fn restated(self, stated: Arch) -> Arch {
        if !stated.file.is_empty() && stated.stem() != self.stem() {
            return stated;
        }
        let file = match stated.file.is_empty() {
            true => self.file,
            false => stated.file,
        };
        let args =
            (stated.args.iter()).fold(self.args, |args, (key, arg)| args.with(key, arg.clone()));
        Arch { file, args }
    }

    /// Whether `file` names a path rather than an installed model.
    #[must_use]
    pub fn is_path(&self) -> bool {
        self.file.contains('/') || self.file.contains('\\')
    }

    /// The file's name (`qwen35.poem`).
    #[must_use]
    pub fn file_name(&self) -> &str {
        Path::new(&self.file)
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or(&self.file)
    }

    /// The file's stem (`qwen35`): what an importer is matched by.
    #[must_use]
    pub fn stem(&self) -> &str {
        Path::new(&self.file)
            .file_stem()
            .and_then(|stem| stem.to_str())
            .unwrap_or(&self.file)
    }

    /// `-a key=value` of each argument, as a command line states them.
    #[must_use]
    pub fn flags(&self) -> String {
        self.args
            .iter()
            .map(|(key, value)| format!(" -a {key}={value}"))
            .collect()
    }

    /// The kv dtype `args` states (`kv_dtype = "e4m3"`), if any.
    ///
    /// # Errors
    ///
    /// A value that names no dtype.
    pub fn kv(&self) -> Result<Option<poem::Dtype>, Refused> {
        self.args.kv().map_err(|why| Refused(format!("{why:#}")))
    }

    /// The text of the argument `key`, where one is stated.
    #[must_use]
    pub fn word(&self, key: &str) -> Option<String> {
        self.args.get(key).map(|value| match value {
            Arg::Str(text) => text.clone(),
            other => other.to_string(),
        })
    }

    /// The program this architecture is under its arguments: its entry's
    /// `def model(...)` called with them.
    ///
    /// # Errors
    ///
    /// A file without its `.poem` extension, no such model, or arguments
    /// its entry refuses.
    pub fn open(&self) -> Result<poem::star::Program, Refused> {
        self.open_with_importer(None)
    }

    /// [`Self::open`], a release read onto it by the importer at `importer`
    /// where one is given, whatever the file is named.
    ///
    /// # Errors
    ///
    /// As [`Self::open`].
    pub fn open_with_importer(
        &self,
        importer: Option<&Path>,
    ) -> Result<poem::star::Program, Refused> {
        let (entry, args) = self.entry()?;
        crate::catalog::open_entry(&entry, &args, importer)
    }

    /// The entry [`Self::open`] opens, a path or an installed one's stem,
    /// and the arguments it opens it with.
    fn entry(&self) -> Result<(String, Args), Refused> {
        if !self.file.ends_with(".poem") {
            return Err(Refused(format!(
                "--arch {}: name the architecture file with its extension (`{}.poem`)",
                self.file, self.file
            )));
        }
        if self.is_path() {
            return Ok((self.file.clone(), self.args.clone()));
        }
        crate::catalog::require()?;
        let stem = self.stem();
        if crate::catalog::entries().iter().any(|entry| entry == stem) {
            return Ok((stem.to_string(), self.args.clone()));
        }
        Err(Refused(format!(
            "--arch {}: no installed model is so named; those installed: {}",
            self.file,
            crate::catalog::entries().join(", ")
        )))
    }
}

/// Each `-a KEY=VAL` of a command line ([`poem::Args::parse`]).
///
/// # Errors
///
/// A malformed argument, or a key stated twice.
pub fn parse_args<S: AsRef<str>>(texts: &[S]) -> Result<Args, String> {
    let mut seen = std::collections::BTreeSet::new();
    for text in texts {
        if let Some((key, _)) = text.as_ref().split_once('=')
            && !seen.insert(key.trim().to_string())
        {
            return Err(format!("-a {}: stated twice", key.trim()));
        }
    }
    Args::parse(texts.iter().map(AsRef::as_ref)).map_err(|why| format!("-a {why:#}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn named(file: &str, args: &[&str]) -> Arch {
        Arch::new(file, parse_args(args).unwrap())
    }

    #[test]
    fn an_argument_is_a_toml_scalar_else_its_text() {
        let args = parse_args(&["layers=2", "vision=false", "scale=4.0", "size=0.8b"]).unwrap();
        assert_eq!(args.get("layers"), Some(&Arg::Int(2)));
        assert_eq!(args.get("vision"), Some(&Arg::Bool(false)));
        assert_eq!(args.get("scale"), Some(&Arg::Float(4.0)));
        assert_eq!(args.get("size"), Some(&Arg::Str("0.8b".into())));
        assert!(parse_args(&["size"]).is_err());
        assert!(parse_args(&["=4b"]).is_err());
        let twice = parse_args(&["size=4b", "size=9b"]).unwrap_err();
        assert!(twice.contains("twice"), "{twice}");
        let table: toml::Table = toml::from_str("size = \"4b\"\nlayers = 2").unwrap();
        assert_eq!(
            Arch::of_table("qwen35.poem", &table).unwrap(),
            named("qwen35.poem", &["size=4b", "layers=2"])
        );
        let nested: toml::Table = toml::from_str("dims = [1, 2]").unwrap();
        assert!(Arch::of_table("qwen35.poem", &nested).is_err());
    }

    #[test]
    fn an_artifact_names_its_poem_and_its_driver() {
        use checkpoint::file::write::Writer;
        let dir = tempfile::tempdir().unwrap();
        let write = |name: &str, pointers: &Pointers| {
            let path = dir.path().join(name);
            let records = checkpoint::layout::Records::canonical();
            let writer = Writer::create_serving(&path, pointers, records).unwrap();
            writer.finish().unwrap();
            path
        };
        let args = [
            "size=0p6b",
            "layers=2",
            "at=-3",
            "scale=0.5",
            "vision=false",
        ];
        let arch = named("qwen3.poem", &args).restated(Arch::new(
            "",
            Args::new().with("tag", Arg::Str("0.5".into())),
        ));
        let pointers = Pointers {
            poem: Some(arch.pointer()),
            driver: Some("chatml.wasm".into()),
        };
        assert_eq!(
            Arch::of_artifact(&write("new.zt", &pointers)).unwrap(),
            (arch, Some("chatml.wasm".into()))
        );
        let old = Arch::of_artifact(&write("old.zt", &Pointers::default())).unwrap_err();
        assert!(old.0.contains("names no .poem"), "{old}");
    }

    #[test]
    fn a_family_is_called_with_its_arguments() {
        let why = named("qwen35", &[]).open().unwrap_err().0;
        assert!(why.contains("qwen35.poem"), "{why}");
        let opened = |arch: Arch| arch.open().unwrap_or_else(|why| panic!("{}", why.0));
        // A family's `def model(...)` takes its arguments, and only its
        // own: an import or a boot states no deployment's (`precision`);
        // bare, its defaults.
        let program = opened(named("qwen35.poem", &["size=d0p8b", "drafter=mtp"]));
        assert_eq!(program.entry(), "qwen35.poem");
        assert_eq!(program.args().to_string(), "drafter=mtp size=d0p8b");
        let why = named("qwen35.poem", &["size=d0p8b", "precision=u4g64"])
            .open()
            .unwrap_err()
            .0;
        assert!(why.contains("precision"), "{why}");
        assert_eq!(opened(named("qwen35.poem", &[])).entry(), "qwen35.poem");
        let why = named("qwen35.poem", &["size=0.8b"]).open().unwrap_err().0;
        assert!(why.contains("d0p8b"), "{why}");
        let program = opened(named("qwen3.poem", &["size=8b", "drafter=mtp"]));
        assert_eq!(program.entry(), "qwen3.poem");
        let why = named("qwen3.poem", &["size=99b"]).open().unwrap_err().0;
        assert!(why.contains("0p6b"), "{why}");
        let why = named("qwen3_8b.poem", &[]).open().unwrap_err().0;
        assert!(why.contains("no installed model"), "{why}");
        let kv = named("qwen35.poem", &["kv_dtype=e4m3"]);
        assert_eq!(kv.kv().unwrap(), Some(poem::Dtype::E4m3));
        assert!(named("qwen35.poem", &["kv_dtype=4"]).kv().is_err());
    }
}
