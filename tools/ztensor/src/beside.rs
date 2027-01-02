//! What an import reads that its release does not hold: files of another
//! release, as the importer states them (`elsewhere = "org/repo@commit"`). Each is
//! looked for in the release's folder, then in Hugging Face's cache, else
//! fetched into that cache by the user's own `hf`, which carries their login.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use anyhow::{Result, bail};
use checkpoint::file::read::{INDEX, indexed_shards};
use poem::star::{Elsewhere, Program};

/// What an import reads, each file where it lies.
#[derive(Debug, Default)]
pub struct Beside {
    /// The weight files, where the program's import names them: each by its
    /// names relative to the release's folder, or by the whole path of one
    /// outside it.
    pub files: Option<Vec<Vec<String>>>,
    /// The tokenizers read outside the folder, by their fields.
    pub tokenizers: BTreeMap<String, PathBuf>,
    /// The weight files outside the folder.
    pub outside: Vec<PathBuf>,
}

/// How an import comes by what its release does not hold.
#[derive(Debug, Clone, Copy)]
pub enum Fetch {
    /// By `hf`, into its cache.
    ByHf,
    /// Not at all, and nothing said: `gather` answers `None`.
    Unasked,
    /// Not at all (`--offline`).
    Never,
    /// Told alone (`--dry-run`).
    Told,
}

/// One file the folder lacks.
struct Need {
    /// Where the import reads it in the folder.
    path: String,
    /// The tokenizer it is, by its field; none for a weight file.
    tokenizer: Option<String>,
    /// The release that holds it; none where it is the release's own.
    of: Option<Of>,
    /// How it is fetched to the folder by hand.
    command: Option<String>,
}

/// A file another release holds ([`Elsewhere`]).
#[derive(Clone)]
struct Of {
    repo: String,
    commit: String,
    file: String,
    with: Option<String>,
}

impl std::fmt::Display for Of {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "`{}`", self.file)?;
        if let Some(with) = &self.with {
            write!(f, " and `{with}`")?;
        }
        write!(f, " of {} at {}", self.repo, self.commit)
    }
}

impl From<Elsewhere<'_>> for Of {
    fn from(of: Elsewhere<'_>) -> Of {
        Of {
            repo: of.repo.to_string(),
            commit: of.commit.to_string(),
            file: of.file.to_string(),
            with: of.with.map(str::to_string),
        }
    }
}

impl Need {
    fn of(program: &Program, what: &str, path: &str, dir: &Path) -> Need {
        let of = program.elsewhere(what, path);
        Need {
            path: path.to_string(),
            tokenizer: (what != path).then(|| what.to_string()),
            command: of.map(|Elsewhere { repo, commit, file, with }| {
                let path = with.and_then(|_| path.split_once('+')).map_or(path, |(at, _)| at);
                let under = dir.join(path.strip_suffix(file).unwrap_or_default());
                let under = under.display().to_string();
                let under = under.trim_end_matches(['/', '\\']);
                match file.strip_suffix(INDEX) {
                    // (an index and the shards beside it)
                    Some(_) => {
                        let folder = file.rsplit_once('/').map_or("", |(folder, _)| folder);
                        let all = Path::new(folder).join("*.safetensors*");
                        let all = all.display();
                        format!(
                            "hf download {repo} --revision {commit} --include '{all}' \
                             --local-dir {under}"
                        )
                    }
                    None => {
                        let with = with.map_or(String::new(), |with| format!(" {with}"));
                        format!(
                            "hf download {repo} {file}{with} --revision {commit} --local-dir {under}"
                        )
                    }
                }
            }),
            of: of.map(Of::from),
        }
    }
}

/// How an entry [`named_by_files`] finds was picked.
pub const BY_FILES: &str = "identified by its files; `--arch` names another";

/// The one model entry the files in the folder `dir` tell
/// ([`runtime::catalog::files_tell`]): none where no entry's do, or several's.
pub fn named_by_files(dir: &Path) -> Option<runtime::arch::Arch> {
    let reads = |stem: &String| {
        let arch = runtime::arch::Arch::new(&format!("{stem}.poem"), poem::Args::default());
        let program = arch.open().ok()?;
        runtime::catalog::files_tell(&program, |file| dir.join(file).is_file()).then_some(arch)
    };
    let entries = runtime::catalog::entries();
    let mut reading = entries.iter().filter_map(reads);
    reading.next().filter(|_| reading.next().is_none())
}

/// What `program` reads of the release at `path`, its folder or the one file
/// of its weights, which a tokenizer alone is looked for beside: `None` on
/// [`Fetch::Told`] and [`Fetch::Unasked`], where some is still to be fetched.
///
/// # Errors
///
/// Some of it is neither held nor fetched: all of that, each with the command
/// that fetches it.
pub fn gather(program: &Program, path: &Path, fetch: Fetch) -> Result<Option<Beside>> {
    let folder = path.is_dir().then_some(path);
    let dir = folder.unwrap_or_else(|| path.parent().unwrap_or(Path::new("")));
    if let Some((file, why)) = folder.and_then(|dir| program.refused_at(dir)) {
        bail!("{}: `{file}`: {why}", crate::ui::short_path(dir));
    }
    let mut beside = Beside {
        files: (folder.and_then(|dir| program.files_read_at(dir))).map(<[Vec<String>]>::to_vec),
        ..Beside::default()
    };
    let mut needs: Vec<Need> = Vec::new();
    for names in beside.files.iter().flatten() {
        // (of its names the one the folder holds, else the one another release
        // holds it by, else its first)
        let there = names.iter().find(|name| dir.join(name).is_file());
        let other = || names.iter().find(|at| program.elsewhere(at, at).is_some());
        let file = there.or_else(other).unwrap_or(&names[0]);
        let lacks = lacks(&dir.join(file))?;
        let need = Need::of(program, file, file, dir);
        // (of an index another release holds, that one's shards are read)
        if need.of.is_some() || lacks.iter().any(|at| at.ends_with(file)) {
            needs.extend((!lacks.is_empty()).then_some(need));
        } else {
            needs.extend(lacks.iter().map(|at| {
                let path = at.strip_prefix(dir).unwrap_or(at).display().to_string();
                Need::of(program, &path, &path, dir)
            }));
        }
    }
    // (a tokenizer no release is named for is its compiling's to refuse)
    needs.extend(
        (runtime::model::tokenizers::lacked(program, path)?.iter())
            .map(|(field, path)| Need::of(program, field, path, dir))
            .filter(|need| need.of.is_some()),
    );
    let mut place = |need: &Need, at: PathBuf| match &need.tokenizer {
        Some(field) => {
            beside.tokenizers.insert(field.clone(), at);
        }
        None => {
            for names in beside.files.iter_mut().flatten() {
                if names.contains(&need.path) {
                    *names = vec![at.display().to_string()];
                }
            }
            if at.display().to_string().ends_with(INDEX) {
                let shards = indexed_shards(at.parent().unwrap_or(Path::new(".")), &at);
                beside.outside.extend(shards.unwrap_or_default());
            }
            beside.outside.push(at);
        }
    };
    needs.retain(|need| {
        let held = (need.of.as_ref()).and_then(|of| cached(&cache()?, of));
        let held = held
            .filter(|at| need.tokenizer.is_some() || lacks(at).is_ok_and(|lacks| lacks.is_empty()));
        let Some(at) = held else {
            return true;
        };
        place(need, at);
        false
    });
    if needs.is_empty() {
        return Ok(Some(beside));
    }
    if needs.iter().any(|need| need.of.is_none()) {
        bail!(refusal(
            dir,
            &needs,
            "the release's own files are not all there"
        ));
    }
    match fetch {
        Fetch::Never => bail!(refusal(dir, &needs, "`--offline` fetches nothing")),
        Fetch::Told => {
            for of in needs.iter().filter_map(|need| need.of.as_ref()) {
                let large = size(of).unwrap_or_else(|_| "size unknown".to_string());
                let shards = match of.file.ends_with(INDEX) {
                    true => ", and the shards it names",
                    false => "",
                };
                eprintln!("dry run: would fetch {of} ({large}){shards}");
            }
            return Ok(None);
        }
        Fetch::Unasked => return Ok(None),
        Fetch::ByHf => {}
    }
    // (each asked for first: a login one lacks is told before any is fetched)
    let mut sizes = Vec::new();
    for of in needs.iter().filter_map(|need| need.of.as_ref()) {
        match size(of) {
            Ok(large) => sizes.push(large),
            Err(why) => bail!(refusal(dir, &needs, &why)),
        }
    }
    for (need, large) in needs.iter().zip(sizes) {
        let Some(of) = &need.of else {
            continue;
        };
        eprintln!(
            "convert: fetching {of} ({large}), which this import reads and the release does not \
             hold"
        );
        match fetched(of) {
            Some(at) => place(need, at),
            None => bail!(refusal(dir, &needs, &format!("`hf` did not fetch {of}"))),
        }
    }
    Ok(Some(beside))
}

/// That the import of the release at `dir` lacks `needs`, and `why`.
fn refusal(dir: &Path, needs: &[Need], why: &str) -> String {
    let lines: Vec<String> = (needs.iter())
        .map(|need| match (&need.of, &need.command) {
            (Some(of), Some(command)) => {
                format!("  `{}`, which {} holds: `{command}`", need.path, of.repo)
            }
            _ => format!("  `{}`, the release's own", need.path),
        })
        .collect();
    format!(
        "{}: this import reads what the folder lacks, and {why}:\n{}",
        crate::ui::short_path(dir),
        lines.join("\n")
    )
}

/// `hf download` of the file `of` into its cache.
fn hf(of: &Of) -> Command {
    let mut hf = Command::new("hf");
    hf.args(["download", &of.repo, &of.file])
        .args(&of.with)
        .args(["--revision", &of.commit])
        .stdin(Stdio::null());
    hf
}

/// Where `hf` lays the file `of` in its cache, an index with the shards it
/// names; none where it does not fetch all of that.
fn fetched(of: &Of) -> Option<PathBuf> {
    let lay = |of: &Of| {
        let ran = hf(of).stdout(Stdio::null()).status();
        ran.is_ok_and(|status| status.success())
            .then(|| cached(&cache()?, of))?
    };
    let at = lay(of)?;
    if of.with.is_some() {
        return Some(at);
    }
    for shard in lacks(&at).ok()? {
        let name = shard.file_name()?.to_str()?;
        let folder = (of.file.rsplit_once('/')).map_or(String::new(), |(f, _)| format!("{f}/"));
        let shard = Of {
            file: format!("{folder}{name}"),
            ..of.clone()
        };
        eprintln!("convert: fetching {shard}");
        lay(&shard)?;
    }
    lacks(&at).ok()?.is_empty().then_some(at)
}

/// What is not there of the file `at`, or of an index and its shards beside it.
fn lacks(at: &Path) -> Result<Vec<PathBuf>> {
    if !at.is_file() {
        return Ok(vec![at.to_path_buf()]);
    }
    if !at.display().to_string().ends_with(INDEX) {
        return Ok(Vec::new());
    }
    let shards = indexed_shards(at.parent().unwrap_or(Path::new(".")), at)?;
    Ok(shards
        .into_iter()
        .filter(|shard| !shard.is_file())
        .collect())
}

/// How large the file `of` is, as `hf` says it, or why it does not.
fn size(of: &Of) -> Result<String, String> {
    let asked = hf(of)
        .args(["--dry-run", "--format", "json"])
        .output()
        .map_err(|why| match why.kind() {
            std::io::ErrorKind::NotFound => "there is no `hf` to fetch it with \
                 (`pip install huggingface_hub` has it)"
                .to_string(),
            _ => format!("`hf` does not run: {why}"),
        })?;
    if !asked.status.success() {
        let said = String::from_utf8_lossy(&asked.stderr).into_owned();
        let why = (said.lines().find(|line| line.starts_with("Error")))
            .or_else(|| said.lines().rfind(|line| !line.trim().is_empty()))
            .unwrap_or("it says nothing");
        return Err(format!("`hf` says of {}: {}", of.repo, why.trim()));
    }
    let listed = serde_json::from_slice::<serde_json::Value>(&asked.stdout).ok();
    let large = listed.and_then(|files| {
        let sizes = files.as_array()?.iter();
        let sizes: Option<Vec<_>> = sizes.map(|file| file.get("size")?.as_str()).collect();
        Some(sizes?.join(" and ")).filter(|sizes| !sizes.is_empty())
    });
    Ok(large.unwrap_or_else(|| "size unknown".to_string()))
}

/// Where Hugging Face's tools keep what they fetch.
fn cache() -> Option<PathBuf> {
    let var = |name: &str| {
        std::env::var_os(name)
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
    };
    var("HF_HUB_CACHE")
        .or_else(|| Some(var("HF_HOME")?.join("hub")))
        .or_else(|| Some(var("XDG_CACHE_HOME")?.join("huggingface/hub")))
        .or_else(|| Some(std::env::home_dir()?.join(".cache/huggingface/hub")))
}

/// The file `of` in `cache`, of the commit it is read at; a vocabulary and its
/// merges as `<folder>/vocab.json+merges.txt`.
fn cached(cache: &Path, of: &Of) -> Option<PathBuf> {
    let held = cache.join(format!("models--{}", of.repo.replace('/', "--")));
    let held = held.join("snapshots").join(&of.commit);
    let at = held.join(&of.file);
    let Some(with) = &of.with else {
        return at.is_file().then_some(at);
    };
    let with = held.join(with);
    let pair = format!(
        "{}+{}",
        at.file_name()?.to_str()?,
        with.file_name()?.to_str()?
    );
    (at.is_file() && with.is_file()).then(|| at.with_file_name(pair))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A file is read of the commit it is named at, whatever others lie there.
    #[test]
    fn a_file_is_found_in_hugging_face_s_cache() {
        let cache = tempfile::tempdir().unwrap();
        let held = cache.path().join("models--org--repo");
        for (commit, file) in [("old", "a.json"), ("new", "a.json"), ("old", "b/c.bin")] {
            let at = held.join("snapshots").join(commit).join(file);
            std::fs::create_dir_all(at.parent().unwrap()).unwrap();
            std::fs::write(at, commit).unwrap();
        }
        let read = |repo: &str, commit: &str, file: &str| {
            let of = Of {
                repo: repo.to_string(),
                commit: commit.to_string(),
                file: file.to_string(),
                with: None,
            };
            std::fs::read_to_string(cached(cache.path(), &of)?).ok()
        };
        assert_eq!(read("org/repo", "old", "a.json").as_deref(), Some("old"));
        assert_eq!(read("org/repo", "old", "b/c.bin").as_deref(), Some("old"));
        assert_eq!(read("org/repo", "new", "b/c.bin"), None);
        assert_eq!(read("org/other", "new", "a.json"), None);

        // An index lacks the shards that are not beside it.
        let index = held.join("snapshots/new/m.safetensors.index.json");
        let named = r#"{"weight_map": {"x": "m-1.safetensors", "y": "m-2.safetensors"}}"#;
        std::fs::write(&index, named).unwrap();
        std::fs::write(index.with_file_name("m-1.safetensors"), "").unwrap();
        let second = index.with_file_name("m-2.safetensors");
        assert_eq!(lacks(&index).unwrap(), [second]);
    }
}
