//! The files a driver ships beside its module: the folder `<module>.share/`
//! (`tts.wasm`, `tts.share/`), a file read whole each time its program asks
//! (`system.shared`). A program that no route mounted has none.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::RwLock;

/// The most bytes a file is read of.
pub const MOST: u64 = 64 << 20;

/// What fetches a module's file where there is no file system: of the module
/// `tts.wasm` the file `name`, none where it ships none of that name.
pub type Fetch = fn(module: String, name: String) -> Fetching;

/// A file on its way.
pub type Fetching = std::pin::Pin<Box<dyn Future<Output = Result<Option<Vec<u8>>, String>> + Send>>;

/// Where a module's files are.
#[derive(Debug, Clone)]
pub enum Files {
    /// In this folder, which need not be there.
    Folder(PathBuf),
    /// Where `fetch` finds those of `module`.
    Fetched { module: String, fetch: Fetch },
}

static SHIPPED: RwLock<Option<HashMap<String, Files>>> = RwLock::new(None);

/// States where the files of each program are, by its component's digest, in
/// place of what was stated.
pub(crate) fn state(shipped: HashMap<String, Files>) {
    *SHIPPED.write().unwrap() = Some(shipped);
}

/// The files of the program whose component's digest is `program`.
pub(crate) fn of(program: &str) -> Option<Files> {
    SHIPPED.read().unwrap().as_ref()?.get(program).cloned()
}

impl Files {
    /// The files of the module that lies at `module`.
    #[must_use]
    pub fn beside(module: &Path) -> Files {
        Files::Folder(module.with_extension("share"))
    }

    /// The bytes of `name`, none where the module ships none of that name.
    ///
    /// # Errors
    ///
    /// A `name` that is no one file's name, or a file that is there and is not
    /// read, each by name and why.
    pub async fn read(self, name: String) -> Result<Option<Vec<u8>>, String> {
        let said = |why: String| format!("the shared file `{name}`: {why}");
        if name.is_empty() || name.contains(['/', '\\', ':', '\0']) || [".", ".."].contains(&&*name)
        {
            return Err(said("a name is one file's, not a path".into()));
        }
        let read = match self {
            #[cfg(not(target_arch = "wasm32"))]
            Files::Folder(folder) => {
                let name = name.clone();
                tokio::task::spawn_blocking(move || in_folder(&folder, &name))
                    .await
                    .unwrap_or_else(|why| Err(why.to_string()))
            }
            #[cfg(target_arch = "wasm32")]
            Files::Folder(_) => Ok(None),
            Files::Fetched { module, fetch } => fetch(module, name.clone()).await,
        };
        match read {
            Ok(Some(bytes)) if bytes.len() as u64 > MOST => {
                Err(said(too_large(bytes.len() as u64)))
            }
            read => read.map_err(said),
        }
    }
}

fn too_large(bytes: u64) -> String {
    format!("{bytes} bytes, past the {MOST} a program is given of one")
}

/// The file `name` of `folder`, which no link of it leads out of.
#[cfg(not(target_arch = "wasm32"))]
fn in_folder(folder: &Path, name: &str) -> Result<Option<Vec<u8>>, String> {
    use std::io::{ErrorKind, Read};
    let found = |path: &Path| match path.canonicalize() {
        Ok(path) => Ok(Some(path)),
        Err(why) if why.kind() == ErrorKind::NotFound => Ok(None),
        Err(why) => Err(why.to_string()),
    };
    let Some(folder) = found(folder)? else {
        return Ok(None);
    };
    let link = folder.join(name);
    let Some(path) = found(&link)? else {
        return match link.is_symlink() {
            true => Err("a link to nothing".into()),
            false => Ok(None),
        };
    };
    if !path.starts_with(&folder) {
        return Err("a link out of its folder".into());
    }
    let read = || -> std::io::Result<Result<Vec<u8>, String>> {
        let held = std::fs::metadata(&path)?;
        if !held.is_file() {
            return Ok(Err("no file".into()));
        }
        if held.len() > MOST {
            return Ok(Err(too_large(held.len())));
        }
        let mut bytes = Vec::with_capacity(held.len() as usize);
        std::fs::File::open(&path)?
            .take(MOST + 1)
            .read_to_end(&mut bytes)?;
        Ok(Ok(bytes))
    };
    read().map_err(|why| why.to_string())?.map(Some)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A file there, none, and a fault are three answers, and nothing but a
    /// file of the folder is read.
    #[tokio::test]
    async fn a_module_reads_the_files_of_its_own_folder_alone() {
        let dir = tempfile::tempdir().unwrap();
        let module = dir.path().join("tts.wasm");
        let asked = |name: &str| Files::beside(&module).read(name.to_string());
        assert_eq!(asked("words").await, Ok(None), "no folder");

        let folder = dir.path().join("tts.share");
        std::fs::create_dir_all(folder.join("inner")).unwrap();
        std::fs::write(folder.join("words"), b"read").unwrap();
        std::fs::write(dir.path().join("beside"), b"not read").unwrap();
        assert_eq!(asked("words").await, Ok(Some(b"read".to_vec())));
        assert_eq!(asked("others").await, Ok(None));
        for name in [
            "",
            ".",
            "..",
            "../beside",
            "inner/words",
            "/etc/hosts",
            "a\\b",
            "c:d",
        ] {
            let why = asked(name).await.unwrap_err();
            assert!(why.contains("not a path"), "{name}: {why}");
        }
        assert!(asked("inner").await.unwrap_err().contains("no file"));

        let large = std::fs::File::create(folder.join("large")).unwrap();
        large.set_len(MOST).unwrap();
        assert_eq!(
            asked("large").await.map(|read| read.map(|b| b.len())),
            Ok(Some(MOST as usize))
        );
        large.set_len(MOST + 1).unwrap();
        assert!(asked("large").await.unwrap_err().contains("past the"));

        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;
            symlink(folder.join("words"), folder.join("again")).unwrap();
            symlink(dir.path().join("beside"), folder.join("out")).unwrap();
            symlink(dir.path().join("nowhere"), folder.join("gone")).unwrap();
            assert_eq!(asked("again").await, Ok(Some(b"read".to_vec())));
            assert!(
                asked("out")
                    .await
                    .unwrap_err()
                    .contains("out of its folder")
            );
            assert!(
                asked("gone")
                    .await
                    .unwrap_err()
                    .contains("a link to nothing")
            );
        }
    }

    /// What a fetch answers is told apart as a file's is.
    #[tokio::test]
    async fn a_fetched_file_is_there_or_not_or_failed() {
        let fetch: Fetch = |module, name| {
            Box::pin(async move {
                match (module.as_str(), name.as_str()) {
                    ("tts", "words") => Ok(Some(b"read".to_vec())),
                    ("tts", "broken") => Err("503".into()),
                    _ => Ok(None),
                }
            })
        };
        let asked = |name: &str| {
            let module = "tts".to_string();
            Files::Fetched { module, fetch }.read(name.to_string())
        };
        assert_eq!(asked("words").await, Ok(Some(b"read".to_vec())));
        assert_eq!(asked("others").await, Ok(None));
        let why = asked("broken").await.unwrap_err();
        assert!(why.contains("`broken`") && why.contains("503"), "{why}");
    }
}
