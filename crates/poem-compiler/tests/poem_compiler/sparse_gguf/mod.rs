//! GGUFs that state metadata and name tensors without holding them: enough
//! for an import run in recording mode to say what it would read.

use std::path::{Path, PathBuf};

/// A GGUF metadata value.
pub enum Kv {
    U32(u32),
    Bool(bool),
    Str(String),
    /// An `int32` array.
    I32s(Vec<i32>),
}

/// Writes a GGUF at `path` stating `kvs`, naming each of `names` as a
/// one-value f32 tensor.
fn write(path: &Path, kvs: &[(&str, Kv)], names: &[String]) {
    fn s(out: &mut Vec<u8>, x: &str) {
        out.extend_from_slice(&(x.len() as u64).to_le_bytes());
        out.extend_from_slice(x.as_bytes());
    }
    let mut out = b"GGUF".to_vec();
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&(names.len() as u64).to_le_bytes());
    out.extend_from_slice(&(kvs.len() as u64).to_le_bytes());
    for (key, value) in kvs {
        s(&mut out, key);
        match value {
            Kv::U32(n) => {
                out.extend_from_slice(&4u32.to_le_bytes());
                out.extend_from_slice(&n.to_le_bytes());
            }
            Kv::Bool(b) => {
                out.extend_from_slice(&7u32.to_le_bytes());
                out.push(u8::from(*b));
            }
            Kv::Str(text) => {
                out.extend_from_slice(&8u32.to_le_bytes());
                s(&mut out, text);
            }
            Kv::I32s(xs) => {
                out.extend_from_slice(&9u32.to_le_bytes());
                out.extend_from_slice(&5u32.to_le_bytes());
                out.extend_from_slice(&(xs.len() as u64).to_le_bytes());
                for x in xs {
                    out.extend_from_slice(&x.to_le_bytes());
                }
            }
        }
    }
    for (i, name) in names.iter().enumerate() {
        s(&mut out, name);
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&1u64.to_le_bytes());
        out.extend_from_slice(&0u32.to_le_bytes());
        out.extend_from_slice(&(i as u64 * 32).to_le_bytes());
    }
    while !out.len().is_multiple_of(32) {
        out.push(0);
    }
    let len = out.len() as u64 + names.len() as u64 * 32;
    std::fs::write(path, &out).unwrap();
    std::fs::OpenOptions::new()
        .write(true)
        .open(path)
        .unwrap()
        .set_len(len)
        .unwrap();
}

/// Writes a GGUF at `path` holding `tensors` (name, shape slowest axis
/// first, whether bf16 or f32) as a hole: a checkpoint read by its names,
/// shapes and types, its bytes never read.
pub fn sized(path: &Path, tensors: &[(String, Vec<u64>, bool)]) -> ztensor::Source {
    fn s(out: &mut Vec<u8>, x: &str) {
        out.extend_from_slice(&(x.len() as u64).to_le_bytes());
        out.extend_from_slice(x.as_bytes());
    }
    let mut out = b"GGUF".to_vec();
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    out.extend_from_slice(&0u64.to_le_bytes());
    let mut at = 0u64;
    for (name, shape, bf16) in tensors {
        s(&mut out, name);
        out.extend_from_slice(&(shape.len() as u32).to_le_bytes());
        for n in shape.iter().rev() {
            out.extend_from_slice(&n.to_le_bytes());
        }
        let (kind, width) = if *bf16 { (30u32, 2) } else { (0, 4) };
        out.extend_from_slice(&kind.to_le_bytes());
        out.extend_from_slice(&at.to_le_bytes());
        at += (shape.iter().product::<u64>() * width).next_multiple_of(32);
    }
    while !out.len().is_multiple_of(32) {
        out.push(0);
    }
    let len = out.len() as u64 + at;
    std::fs::write(path, &out).unwrap();
    std::fs::OpenOptions::new()
        .write(true)
        .open(path)
        .unwrap()
        .set_len(len)
        .unwrap();
    ztensor_compat::index(path).unwrap()
}

/// A scratch directory, removed when dropped.
pub struct Scratch(pub PathBuf);

impl Scratch {
    pub fn new(tag: &str) -> Scratch {
        let dir = std::env::temp_dir().join(format!("pie-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Scratch(dir)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// The reads the deployment `id` (weights `w`, one rank) asks of a GGUF
/// stating `kvs`: grown, name by name, until its import asks for no tensor
/// the GGUF does not name.
pub fn reads(dir: &Path, id: &str, w: poem::Dtype, kvs: &[(&str, Kv)]) -> Vec<String> {
    written(dir, id, w, kvs, &[]).1
}

/// A GGUF stating `kvs` and naming the tensors the older package's `id`
/// reads of it, `seed` named first (a spelling of several it would take):
/// its path.
pub fn sparse(dir: &Path, id: &str, kvs: &[(&str, Kv)], seed: &[String]) -> PathBuf {
    written(dir, id, poem::Dtype::Bf16, kvs, seed).0
}

fn written(
    dir: &Path,
    id: &str,
    w: poem::Dtype,
    kvs: &[(&str, Kv)],
    seed: &[String],
) -> (PathBuf, Vec<String>) {
    let package = poem_compiler::catalog::package_of(id).expect("a package holds the model");
    let deploy = poem::star::Deploy {
        weights: vec![w.into()],
        kv: poem::Dtype::Bf16,
        tp: 1,
        ep: 1,
        parts: Vec::new(),
        drafter: None,
        yarn: None,
        tap: None,
        layers: None,
        experts: None,
    };
    let mut names: Vec<String> = seed.to_vec();
    loop {
        let path = dir.join(format!("{id}-{}.gguf", names.len()));
        write(&path, kvs, &names);
        let src = ztensor_compat::index(&path).unwrap();
        let (read, log) =
            poem::import::recording(|| package.import(id, &deploy, &src, poem::Platform::Metal));
        match read {
            Ok(_) => return (path, log),
            Err(poem::import::Error::Missing(name)) => {
                let first = name.split("` or `").next().unwrap().to_string();
                assert!(
                    !names.contains(&first),
                    "`{first}` is named and still missing"
                );
                names.push(first);
            }
            Err(why) => panic!("`{id}` does not read the GGUF: {why}"),
        }
    }
}

/// The reads `import` asks of a GGUF stating `kvs`, as [`reads`] grows
/// them: for a program, whose import is not a package's.
pub fn reads_by<T>(
    dir: &Path,
    tag: &str,
    kvs: &[(&str, Kv)],
    import: impl Fn(&ztensor::Source) -> Result<T, poem::import::Error>,
) -> Vec<String> {
    let mut names: Vec<String> = Vec::new();
    loop {
        let path = dir.join(format!("{tag}-{}.gguf", names.len()));
        write(&path, kvs, &names);
        let src = ztensor_compat::index(&path).unwrap();
        let (read, log) = poem::import::recording(|| import(&src));
        match read {
            Ok(_) => return log,
            Err(poem::import::Error::Missing(name)) => {
                let first = name.split("` or `").next().unwrap().to_string();
                assert!(
                    !names.contains(&first),
                    "`{first}` is named and still missing"
                );
                names.push(first);
            }
            Err(why) => panic!("`{tag}` does not read the GGUF: {why}"),
        }
    }
}
