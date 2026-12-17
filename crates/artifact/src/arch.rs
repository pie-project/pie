//! What a boot or an import names a model by: an architecture file
//! (`[model] arch`, `--arch qwen35.poem`) and its arguments (`[model] args`,
//! `-a size=4b`), which its entry's `def model(...)` is called with.

use std::path::{Path, PathBuf};

use poem::{Arg, Args};

use crate::catalog::Refused;

/// The arguments of the target an import lands at, which no program reads:
/// its weights' precision and the parts it carries.
const IMPORT_ONLY: [&str; 2] = ["precision", "parts"];

/// The arguments a per-size entry does not read: the import's, and the kv
/// dtype and drafter a family's `def model(...)` takes.
///
/// SHIM(v2): remove with the per-size entries.
const NOT_PER_SIZE: [&str; 4] = ["kv_dtype", "precision", "parts", "drafter"];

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

    /// The architecture an artifact records it was imported for, by its file
    /// name among the installed models.
    #[must_use]
    pub fn recorded(source: &checkpoint::layout::Source) -> Arch {
        let args = source
            .args
            .iter()
            .map(|(key, literal)| (key.as_str(), Arg::parse(literal)))
            .collect();
        Arch::new(&source.arch, args)
    }

    /// Whether `file` names a path rather than an installed model.
    #[must_use]
    pub fn is_path(&self) -> bool {
        self.file.contains('/') || self.file.contains('\\')
    }

    /// The file's name, as an artifact records it (`qwen35.poem`).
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

    /// The arguments as an artifact records them: each value as `-a` takes
    /// it back.
    #[must_use]
    pub fn recorded_args(&self) -> checkpoint::layout::Args {
        self.args
            .iter()
            .map(|(key, value)| (key.to_string(), value.to_string()))
            .collect()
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
        let Some(value) = self.args.get("kv_dtype") else {
            return Ok(None);
        };
        let word = value.to_string();
        poem::star::dtype_of(word.trim_matches('"'))
            .map(Some)
            .ok_or_else(|| Refused(format!("-a kv_dtype={word}: no dtype is so spelled")))
    }

    /// The text of the argument `key`, where one is stated.
    #[must_use]
    pub fn word(&self, key: &str) -> Option<String> {
        self.args.get(key).map(|value| match value {
            Arg::Str(text) => text.clone(),
            other => other.to_string(),
        })
    }

    /// The arguments an entry's `def model(...)` is called with: all but
    /// the import's ([`IMPORT_ONLY`]).
    fn program_args(&self) -> Args {
        self.args
            .iter()
            .filter(|(key, _)| !IMPORT_ONLY.contains(key))
            .map(|(key, value)| (key, value.clone()))
            .collect()
    }

    /// The program this architecture is under its arguments: its entry's
    /// `def model(...)` called with them.
    ///
    /// # Errors
    ///
    /// A file without its `.poem` extension, no such model, or arguments
    /// its entry refuses.
    pub fn open(&self) -> Result<poem::star::Program, Refused> {
        let (entry, args) = self.entry()?;
        crate::catalog::open_entry(&entry, &args)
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
            return Ok((self.file.clone(), self.program_args()));
        }
        crate::catalog::require()?;
        let stem = self.stem();
        if crate::catalog::entries().iter().any(|entry| entry == stem) {
            return Ok((stem.to_string(), self.program_args()));
        }
        self.sized()
    }

    /// The file [`Self::open`] reads, on disk, and the arguments it is
    /// called with: what an importer reads a release onto.
    ///
    /// # Errors
    ///
    /// As [`Self::open`], or an installed entry no models directory holds
    /// as a file.
    pub fn entry_file(&self) -> Result<(PathBuf, Args), Refused> {
        let (entry, args) = self.entry()?;
        if self.is_path() {
            return Ok((PathBuf::from(entry), args));
        }
        let file = format!("{entry}.poem");
        crate::catalog::models_dirs()
            .into_iter()
            .map(|dir| dir.join(&file))
            .find(|path| path.is_file())
            .map(|path| (path, args))
            .ok_or_else(|| {
                Refused(format!(
                    "--arch {}: no models directory holds `{file}` as a file",
                    self.file
                ))
            })
    }

    /// SHIM(v2): until each family is one `models/<family>.poem` taking
    /// `def model(size=..., ...)` (as `qwen35.poem` is), `--arch
    /// qwen38.poem -a size=27b` opens the per-size entry `qwen38_27b` (or
    /// `qwen38_d27b`) with the other arguments. Remove with the per-size
    /// entries.
    fn sized(&self) -> Result<(String, Args), Refused> {
        let stem = self.stem();
        let entries = crate::catalog::entries();
        let sizes = || {
            let prefix = format!("{stem}_");
            let sizes: Vec<&str> = entries
                .iter()
                .filter_map(|name| name.strip_prefix(&prefix))
                .collect();
            if sizes.is_empty() {
                "none".to_string()
            } else {
                sizes.join(", ")
            }
        };
        let Some(size) = self.args.get("size") else {
            return Err(Refused(format!(
                "--arch {}: no installed model is so named; name its size (`-a size=...`) of \
                 those of `{stem}`: {}",
                self.file,
                sizes()
            )));
        };
        let spelled = match size {
            Arg::Str(text) => text.clone(),
            other => other.to_string(),
        };
        let spelled = spelled.trim().to_lowercase().replace('.', "p");
        let entry = [format!("{stem}_d{spelled}"), format!("{stem}_{spelled}")]
            .into_iter()
            .find(|name| entries.contains(name))
            .ok_or_else(|| {
                Refused(format!(
                    "--arch {} -a size={size}: no installed model is laid out at that size; \
                     those of `{stem}`: {}",
                    self.file,
                    sizes()
                ))
            })?;
        let args = self
            .args
            .iter()
            .filter(|(key, _)| *key != "size" && !NOT_PER_SIZE.contains(key))
            .map(|(key, value)| (key, value.clone()))
            .collect();
        Ok((entry, args))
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
    fn an_arch_records_its_file_name_and_literal_args() {
        let arch = named("./models/qwen35.poem", &["size=4b", "layers=2"]);
        assert!(arch.is_path());
        assert_eq!(arch.file_name(), "qwen35.poem");
        assert_eq!(arch.stem(), "qwen35");
        assert_eq!(arch.flags(), " -a layers=2 -a size=4b");
        assert_eq!(
            arch.recorded_args(),
            checkpoint::layout::Args::from([
                ("layers".to_string(), "2".to_string()),
                ("size".to_string(), "4b".to_string()),
            ])
        );
    }

    #[test]
    fn a_recorded_arch_reads_back_as_it_was_stated() {
        let arch = named("qwen35.poem", &["size=4b", "layers=2", "name=\"2\""]);
        let source = checkpoint::layout::Source {
            arch: arch.file_name().to_string(),
            args: arch.recorded_args(),
            digest: String::new(),
        };
        assert_eq!(Arch::recorded(&source), arch);
    }

    #[test]
    fn a_family_is_called_with_its_arguments_and_the_shim_opens_a_per_size_entry() {
        let why = named("qwen35", &[]).open().unwrap_err().0;
        assert!(why.contains("qwen35.poem"), "{why}");
        let opened = |arch: Arch| arch.open().unwrap_or_else(|why| panic!("{}", why.0));
        // A family's `def model(...)` takes its arguments, the import's
        // (`precision`) left out; bare, its defaults.
        let program = opened(named(
            "qwen35.poem",
            &["size=d0p8b", "drafter=mtp", "precision=u4g64"],
        ));
        assert_eq!(program.entry(), "qwen35.poem");
        assert_eq!(program.args().to_string(), "drafter=mtp size=d0p8b");
        assert_eq!(opened(named("qwen35.poem", &[])).entry(), "qwen35.poem");
        let why = named("qwen35.poem", &["size=0.8b"]).open().unwrap_err().0;
        assert!(why.contains("d0p8b"), "{why}");
        // SHIM: a family not yet one program opens its per-size entry; the
        // kv dtype is the boot's.
        assert_eq!(
            opened(named("qwen3.poem", &["size=0.6b", "kv_dtype=bf16"])).entry(),
            "qwen3_0p6b.poem"
        );
        let why = named("qwen3.poem", &["size=99b"]).open().unwrap_err().0;
        assert!(why.contains("0p6b"), "{why}");
        let why = named("qwen3.poem", &[]).open().unwrap_err().0;
        assert!(why.contains("-a size="), "{why}");
        let kv = named("qwen35.poem", &["kv_dtype=e4m3"]);
        assert_eq!(kv.kv().unwrap(), Some(poem::Dtype::E4m3));
        assert!(named("qwen35.poem", &["kv_dtype=4"]).kv().is_err());
    }
}
