//! How a release is read onto a program: an architecture (`models/<family>.poem`),
//! the arguments its `def model(...)` is called with, and the importer whose
//! `checkpoints(b, s, m)` names each of its weights in the release.

use std::path::Path;

use anyhow::{Context, Result, anyhow};
use checkpoint::contract::ModelContract;
use poem::star::{Knobs, Program, Source};
use poem::{Arg, Args};

/// One import: the release `source` read onto the program `arch` makes of
/// `args`, by the importer at `importer`.
pub struct Import<'a> {
    pub arch: &'a Path,
    pub args: &'a toml::Table,
    pub importer: &'a Path,
    pub source: &'a ztensor::Source,
}

/// The contract reading `import`'s release onto its program: each weight by
/// its canonical name (the path of its field in the model's state), at the
/// dtype the program declares it, unplaced: no join, cut or tiling of any
/// backend.
#[cfg_attr(
    not(test),
    expect(dead_code, reason = "`ztensor import` reads a release through it")
)]
pub fn contract(import: &Import) -> Result<ModelContract> {
    let dir = import
        .arch
        .parent()
        .ok_or_else(|| anyhow!("the architecture {:?} is in no directory", import.arch))?;
    let entry = import
        .arch
        .file_name()
        .and_then(|name| name.to_str())
        .ok_or_else(|| anyhow!("the architecture {:?} has no name", import.arch))?;
    let program = Program::open_with_args(&Source::dir(dir), entry, &args_of(import.args)?)
        .with_context(|| format!("open {}", import.arch.display()))?;
    // A platform that places no dtype (`Platform::placement`): the weights
    // land as the program declares them.
    program
        .import_lowered_by(
            import.source,
            poem_ir::Platform::Metal,
            &Knobs::default(),
            &poem::Lowering::default(),
            Some(import.importer),
        )
        .map_err(|why| anyhow!("{}: {why}", import.importer.display()))
}

/// The arguments `table` states, each a TOML scalar.
fn args_of(table: &toml::Table) -> Result<Args> {
    table
        .iter()
        .map(|(key, value)| {
            let arg = match value {
                toml::Value::Boolean(b) => Arg::Bool(*b),
                toml::Value::Integer(i) => Arg::Int(*i),
                toml::Value::Float(f) => Arg::Float(*f),
                toml::Value::String(s) => Arg::Str(s.clone()),
                other => {
                    return Err(anyhow!(
                        "the argument `{key}` is {}; an argument is a bool, an integer, a \
                         number or a string",
                        other.type_str()
                    ));
                }
            };
            Ok((key.as_str(), arg))
        })
        .collect::<Result<Vec<_>>>()
        .map(|args| args.into_iter().collect())
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use super::*;

    fn root() -> PathBuf {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
    }

    #[test]
    fn an_argument_is_a_scalar() {
        let table: toml::Table =
            toml::from_str("size = \"4b\"\nlayers = 2\nvision = false").expect("the table parses");
        let args = args_of(&table).expect("scalars are arguments");
        assert_eq!(args.get("size"), Some(&Arg::Str("4b".to_string())));
        assert_eq!(args.get("layers"), Some(&Arg::Int(2)));
        assert_eq!(args.get("vision"), Some(&Arg::Bool(false)));
        let table: toml::Table = toml::from_str("drafters = [\"mtp\"]").expect("the table parses");
        let refused = args_of(&table).expect_err("an array is no argument");
        assert!(refused.to_string().contains("`drafters`"), "{refused}");
    }

    #[test]
    fn a_release_the_importer_reads_none_of_is_refused_by_the_name_it_misses() {
        let root = root();
        let source = ztensor::Source::merge(Vec::new()).expect("an empty release opens");
        let args: toml::Table = toml::from_str("size = \"tiny\"").expect("the table parses");
        let refused = contract(&Import {
            arch: &root.join("models/qwen35.poem"),
            args: &args,
            importer: &root.join("importers/qwen35.star"),
            source: &source,
        })
        .expect_err("an empty release holds no weight");
        assert!(
            refused.to_string().contains("importers/qwen35.star"),
            "{refused}"
        );
    }
}
