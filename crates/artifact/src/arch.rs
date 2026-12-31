//! What a boot or an import names a model by: an architecture file
//! (`[model] arch`, `--arch qwen35.poem`) and its arguments (`[model] args`,
//! `-a size=4b`), which its entry's `def model(...)` is called with.

use std::path::Path;

use checkpoint::file::serve::{DriverPointer, PoemPointer, Pointers};
use poem::{Arg, Args};
use ztensor::format::cbor::Value;

use crate::catalog::Refused;

/// The driver an artifact names: its file, and the arguments it reads, a JSON
/// object, as a route's.
#[derive(Debug, Clone, PartialEq)]
pub struct Driver {
    pub file: String,
    pub args: serde_json::Value,
}

impl Driver {
    fn of(pointer: DriverPointer) -> Driver {
        let args = (pointer.args.into_iter()).map(|(key, value)| (key, json(&value)));
        Driver {
            file: pointer.file,
            args: serde_json::Value::Object(args.collect()),
        }
    }

    /// What an artifact names it by.
    #[must_use]
    pub fn pointer(&self) -> DriverPointer {
        let args = self.args.as_object().into_iter().flatten();
        DriverPointer {
            file: self.file.clone(),
            args: args
                .map(|(key, value)| (key.clone(), cbor(value)))
                .collect(),
        }
    }

    /// Its arguments as a route stating `stated` gives them: each of those,
    /// whole, over its own.
    #[must_use]
    pub fn args_under(&self, stated: &serde_json::Value) -> serde_json::Value {
        let mut args = self.args.clone();
        if let (Some(args), Some(stated)) = (args.as_object_mut(), stated.as_object()) {
            args.extend(
                stated
                    .iter()
                    .map(|(key, value)| (key.clone(), value.clone())),
            );
        }
        args
    }
}

fn json(value: &Value) -> serde_json::Value {
    match value {
        Value::Uint(n) => (*n).into(),
        Value::Nint(n) => i64::try_from(*n).map_or(serde_json::Value::Null, |n| (-1 - n).into()),
        Value::Text(text) => text.clone().into(),
        Value::Bool(b) => (*b).into(),
        Value::Float(f) => (*f).into(),
        Value::Array(items) => items.iter().map(json).collect(),
        Value::Map(entries) => (entries.iter())
            .filter_map(|(key, value)| Some((key.as_text()?.to_string(), json(value))))
            .collect::<serde_json::Map<_, _>>()
            .into(),
        Value::Null | Value::Bytes(_) | Value::Strings { .. } => serde_json::Value::Null,
    }
}

fn cbor(value: &serde_json::Value) -> Value {
    match value {
        serde_json::Value::Null => Value::Null,
        serde_json::Value::Bool(b) => Value::Bool(*b),
        serde_json::Value::Number(n) => match (n.as_u64(), n.as_i64()) {
            (Some(n), _) => Value::Uint(n),
            (None, Some(n)) => Value::Nint((-1 - n) as u64),
            (None, None) => Value::Float(n.as_f64().unwrap_or_default()),
        },
        serde_json::Value::String(text) => Value::Text(text.clone()),
        serde_json::Value::Array(items) => Value::Array(items.iter().map(cbor).collect()),
        serde_json::Value::Object(entries) => Value::Map(
            (entries.iter())
                .map(|(key, value)| (Value::Text(key.clone()), cbor(value)))
                .collect(),
        ),
    }
}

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

    /// The architecture the artifact at `artifact` names, and its driver
    /// where it names one.
    ///
    /// # Errors
    ///
    /// An unreadable file, or one another pie wrote, which names no .poem.
    pub fn of_artifact(artifact: &Path) -> Result<(Arch, Option<Driver>), Refused> {
        let shown = artifact.display();
        let pointers =
            Pointers::of(artifact).map_err(|why| Refused(format!("cannot read {shown}: {why}")))?;
        let Some(poem) = pointers.poem else {
            return Err(Refused(format!(
                "`{shown}` names no .poem: another pie wrote it. {}",
                checkpoint::file::serve::REIMPORT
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
        Ok((Arch::new(&poem.file, args), pointers.driver.map(Driver::of)))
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

    /// What an artifact names this architecture by: a model shipped with pie
    /// by its file name, however its path was typed; another by that path,
    /// which it is served from.
    #[must_use]
    pub fn pointer(&self) -> PoemPointer {
        let shipped = (self.is_path())
            .then(|| crate::catalog::shipped_as(Path::new(&self.file)))
            .flatten();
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
            file: shipped.unwrap_or_else(|| self.file.clone()),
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
        let driver = Driver {
            file: "latent.wasm".into(),
            args: serde_json::json!({
                "decode": {"tile": 256, "overlap": 0.25, "always": true}, "runs": [1, -2],
            }),
        };
        let pointers = Pointers {
            poem: Some(arch.pointer()),
            driver: Some(driver.pointer()),
        };
        let stated = serde_json::json!({"decode": {"tile": 128}, "stop": "x"});
        assert_eq!(
            driver.args_under(&stated),
            serde_json::json!({"decode": {"tile": 128}, "runs": [1, -2], "stop": "x"})
        );
        assert_eq!(
            Arch::of_artifact(&write("new.zt", &pointers)).unwrap(),
            (arch, Some(driver))
        );
        let old = Arch::of_artifact(&write("old.zt", &Pointers::default())).unwrap_err();
        assert!(
            old.0.contains("names no .poem") && old.0.contains(checkpoint::file::serve::REIMPORT),
            "{old}"
        );
    }

    #[test]
    fn a_shipped_model_is_named_alike_however_its_path_is_typed() {
        let models = crate::catalog::models_dirs();
        let models = models.iter().find(|dir| dir.is_dir()).expect("the models");
        let written = |file: &Path| named(file.to_str().unwrap(), &["size=0p6b"]).pointer();
        let plain = written(Path::new("qwen3.poem"));
        assert_eq!(written(&models.join("qwen3.poem")), plain);
        assert_eq!(written(&models.join("lib/../qwen3.poem")), plain);
        // Its user's own copy is served from where it lies.
        let home = tempfile::tempdir().unwrap();
        let own = home.path().join("qwen3.poem");
        std::fs::copy(models.join("qwen3.poem"), &own).unwrap();
        assert_eq!(
            named(own.to_str().unwrap(), &[]).pointer().file,
            own.to_str().unwrap()
        );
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
