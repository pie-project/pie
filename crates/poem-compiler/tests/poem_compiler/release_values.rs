//! A release's quantized planes given values and imported to another dtype:
//! what the import lands, set against each code times its block's scale.
//! Fixtures are safetensors headers over holes (each value zero) but for
//! the tensors a test seeds.

use std::io::{Read, Seek, Write};
use std::path::{Path, PathBuf};

use checkpoint::executor::sink::MemorySink;

/// A tensor of a fixture: its name, shape and safetensors dtype.
pub type Held = (String, Vec<u64>, &'static str);

/// A directory of its own under the system's temporary one, removed when
/// dropped.
pub struct Scratch(pub PathBuf);

impl Scratch {
    pub fn new(label: &str) -> Scratch {
        static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("{label}-{}-{n}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        Scratch(dir)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// A safetensors file of `tensors` at `path`, each zero (its data a hole).
pub fn write_sparse(path: &Path, tensors: &[Held]) {
    write_sparse_stating(path, tensors, &[]);
}

/// [`write_sparse`], its header stating `metadata` (`__metadata__`).
pub fn write_sparse_stating(path: &Path, tensors: &[Held], metadata: &[(&str, &str)]) {
    let mut header = serde_json::Map::new();
    if !metadata.is_empty() {
        let stated: serde_json::Map<String, serde_json::Value> = (metadata.iter())
            .map(|(k, v)| ((*k).to_string(), serde_json::Value::from(*v)))
            .collect();
        header.insert("__metadata__".into(), stated.into());
    }
    let mut at = 0u64;
    for (name, shape, dtype) in tensors {
        let width = match *dtype {
            "F32" | "U32" => 4,
            "I64" => 8,
            "U8" | "I8" | "F8_E4M3" | "F8_E8M0" => 1,
            _ => 2,
        };
        let end = at + shape.iter().product::<u64>() * width;
        header.insert(
            name.clone(),
            serde_json::json!({"dtype": dtype, "shape": shape, "data_offsets": [at, end]}),
        );
        at = end;
    }
    let mut text = serde_json::to_string(&header).unwrap();
    while !text.len().is_multiple_of(8) {
        text.push(' ');
    }
    let mut file = std::fs::File::create(path).unwrap();
    file.write_all(&(text.len() as u64).to_le_bytes()).unwrap();
    file.write_all(text.as_bytes()).unwrap();
    file.set_len(8 + text.len() as u64 + at).unwrap();
}

/// The header entry of `name` in the safetensors file `path`: its shape and
/// its data's span from the file's start.
fn span(path: &Path, name: &str) -> (Vec<u64>, std::ops::Range<u64>) {
    let mut file = std::fs::File::open(path).unwrap();
    let mut len = [0u8; 8];
    file.read_exact(&mut len).unwrap();
    let len = u64::from_le_bytes(len);
    let mut text = vec![0u8; usize::try_from(len).unwrap()];
    file.read_exact(&mut text).unwrap();
    let header: serde_json::Value = serde_json::from_slice(&text).unwrap();
    let entry = &header[name];
    assert!(entry.is_object(), "the fixture holds no `{name}`");
    let shape = entry["shape"]
        .as_array()
        .unwrap()
        .iter()
        .map(|d| d.as_u64().unwrap())
        .collect();
    let offsets = entry["data_offsets"].as_array().unwrap();
    let base = 8 + len;
    (
        shape,
        base + offsets[0].as_u64().unwrap()..base + offsets[1].as_u64().unwrap(),
    )
}

/// The shape `path` stores `name` at.
pub fn stored(path: &Path, name: &str) -> Vec<u64> {
    span(path, name).0
}

/// The bytes `path` stores `name` as.
pub fn bytes(path: &Path, name: &str) -> Vec<u8> {
    let range = span(path, name).1;
    let mut file = std::fs::File::open(path).unwrap();
    file.seek(std::io::SeekFrom::Start(range.start)).unwrap();
    let mut out = vec![0u8; usize::try_from(range.end - range.start).unwrap()];
    file.read_exact(&mut out).unwrap();
    out
}

/// Writes the tensor `name`'s `i`th byte as `value(i)`.
pub fn seed(path: &Path, name: &str, value: impl Fn(usize) -> u8) {
    let range = span(path, name).1;
    let data: Vec<u8> = (0..usize::try_from(range.end - range.start).unwrap())
        .map(value)
        .collect();
    let mut file = std::fs::OpenOptions::new().write(true).open(path).unwrap();
    file.seek(std::io::SeekFrom::Start(range.start)).unwrap();
    file.write_all(&data).unwrap();
}

/// Seeds e4m3 codes: every code but the NaNs, both signs.
pub fn seed_e4m3(path: &Path, name: &str) {
    seed(path, name, |i| {
        let code = (i.wrapping_mul(2_654_435_761) >> 7) as u8;
        if code & 0x7f == 0x7f { code ^ 1 } else { code }
    });
}

/// Seeds bytes of any value (e2m1 pairs: every code, both signs).
pub fn seed_any(path: &Path, name: &str) {
    seed(path, name, |i| (i.wrapping_mul(2_654_435_761) >> 9) as u8);
}

/// Seeds e8m0 exponents near 127, each block its own.
pub fn seed_exponents(path: &Path, name: &str) {
    seed(path, name, |i| {
        120 + (i.wrapping_mul(40_503) >> 3) as u8 % 15
    });
}

/// The e4m3 code `b`'s value.
pub fn e4m3(b: u8) -> f32 {
    let sign = if b & 0x80 != 0 { -1.0 } else { 1.0 };
    let (e, m) = (i32::from((b >> 3) & 0xf), f32::from(b & 7));
    sign * if e == 0 {
        m / 8.0 * 2f32.powi(-6)
    } else {
        (1.0 + m / 8.0) * 2f32.powi(e - 7)
    }
}

/// The e2m1 code `n`'s value (its low four bits).
pub fn e2m1(n: u8) -> f32 {
    const VALUES: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let v = VALUES[usize::from(n & 7)];
    if n & 8 != 0 { -v } else { v }
}

/// Two to the e8m0 exponent `e`.
pub fn e8m0(e: u8) -> f32 {
    2f32.powi(i32::from(e) - 127)
}

/// The safetensors files in `dir`, indexed, its configuration attached
/// where it holds a `config.json`.
fn source(dir: &Path) -> ztensor::Source {
    let mut files: Vec<PathBuf> = std::fs::read_dir(dir)
        .unwrap()
        .map(|f| f.unwrap().path())
        .filter(|p| p.extension().is_some_and(|e| e == "safetensors"))
        .collect();
    files.sort();
    if dir.join("config.json").is_file() {
        // Its configuration attached, as an import opens a release.
        return checkpoint::file::snapshot::open(dir).unwrap();
    }
    ztensor_compat::index_all(&files).unwrap()
}

/// The contract `entry` deployed at the target `weights` (its first
/// `layers` layers) imports the checkpoint in `dir` by, or why it has none.
pub fn contract_at(
    entry: &str,
    weights: poem::Dtype,
    layers: u32,
    dir: &Path,
) -> Result<checkpoint::contract::ModelContract, String> {
    contract_of(
        crate::programs::program(entry),
        weights,
        Some(layers),
        &[],
        dir,
    )
}

/// [`contract_at`] of `program`.
fn contract_of(
    program: poem::star::Program,
    weights: poem::Dtype,
    layers: Option<u32>,
    parts: &[&str],
    dir: &Path,
) -> Result<checkpoint::contract::ModelContract, String> {
    let d = poem_compiler::catalog::Deployment::of_target(
        program,
        poem::star::Deploy {
            weights: vec![poem::Precision::of(weights)],
            layers,
            parts: parts.iter().map(|p| p.to_string()).collect(),
            ..poem_compiler::catalog::one_rank(poem::Dtype::Bf16, poem::Dtype::Bf16)
        },
    )
    .map_err(|e| e.0)?;
    d.contract(&source(dir), poem::Platform::Cuda)
        .map_err(|e| format!("{e}"))
}

/// The contract `entry` (its first `layers` layers) imports the checkpoint
/// in `dir` by, each group kept at the precision the checkpoint stores it at
/// (`ztensor import` naming none), or why it has none.
pub fn contract_as_stored(
    entry: &str,
    layers: impl Into<Option<u32>>,
    dir: &Path,
) -> Result<checkpoint::contract::ModelContract, String> {
    let src = source(dir);
    let program = crate::programs::program(entry);
    let knobs = poem::star::Knobs {
        precisions: program
            .stored_precisions(&src)
            .map_err(|e| format!("{e:#}"))?,
        layers: layers.into(),
        ..poem::star::Knobs::default()
    };
    program
        .import(&src, poem::Platform::Cuda, &knobs)
        .map_err(|e| format!("{e}"))
}

/// `contract`'s plan over the checkpoint in `dir`, or why it has none.
fn plan_of(
    contract: &checkpoint::contract::ModelContract,
    dir: &Path,
) -> Result<checkpoint::plan::LoadPlan, String> {
    let held = checkpoint::file::zt::describe(&source(dir)).unwrap();
    // As `ztensor import` plans it: every conversion an import runs.
    let target = checkpoint::plan::StorageTarget {
        tile_map_mask: checkpoint::plan::CONVERT_TILE_MAP_MASK,
        ..checkpoint::plan::StorageTarget::default()
    };
    checkpoint::plan::compile_streaming(&held, contract, target).map_err(|e| format!("{e:#}"))
}

/// `contract` cut to the tensors `planes` name and what they read of the
/// contract's own, so an import of it lands those planes alone and leaves
/// the rest (the vocabulary's tables, the planes no test reads) unbuilt.
fn only(
    contract: &checkpoint::contract::ModelContract,
    planes: &[&str],
) -> checkpoint::contract::ModelContract {
    let by_name: std::collections::HashMap<&str, &checkpoint::contract::TensorContract> = contract
        .tensors
        .iter()
        .map(|t| (t.name.as_str(), t))
        .collect();
    let mut kept = std::collections::HashSet::new();
    let mut next: Vec<&str> = planes.to_vec();
    while let Some(name) = next.pop() {
        let Some(tensor) = by_name.get(name) else {
            let mut names: Vec<_> = by_name.keys().collect();
            names.sort();
            panic!("no plane `{name}` of {names:?}")
        };
        if !kept.insert(name) {
            continue;
        }
        next.extend(tensor.expr.outputs());
        next.extend(tensor.scales.as_ref().map(|s| s.of.as_str()));
        next.extend(tensor.zero_points.as_deref());
    }
    checkpoint::contract::ModelContract {
        tensors: contract
            .tensors
            .iter()
            .filter(|t| kept.contains(t.name.as_str()))
            .cloned()
            .collect(),
        ..contract.clone()
    }
}

/// The import by `contract` of the checkpoint in `dir`, run for `planes`
/// alone: the whole import must plan, and the planes land as it lands them.
fn landed(
    contract: &checkpoint::contract::ModelContract,
    dir: &Path,
    planes: &[&str],
) -> MemorySink {
    plan_of(contract, dir).unwrap_or_else(|e| panic!("{e}"));
    let plan = plan_of(&only(contract, planes), dir).unwrap_or_else(|e| panic!("{e}"));
    let mut sink = MemorySink::default();
    checkpoint::executor::Execution::new(&plan, dir)
        .streaming()
        .sink(&mut sink)
        .run()
        .unwrap_or_else(|e| panic!("the import runs: {e}"));
    sink
}

/// [`imported`] with each group kept as the checkpoint stores it.
pub fn imported_as_stored(
    entry: &str,
    layers: impl Into<Option<u32>>,
    dir: &Path,
    planes: &[&str],
) -> MemorySink {
    let contract = contract_as_stored(entry, layers, dir).unwrap_or_else(|e| panic!("{e}"));
    landed(&contract, dir, planes)
}

/// The import of `entry` (one dtype, its first `layers` layers) over the
/// checkpoint in `dir`, run for the planes `planes` names: those it lands.
pub fn imported(
    entry: &str,
    weights: poem::Dtype,
    layers: u32,
    dir: &Path,
    planes: &[&str],
) -> MemorySink {
    let contract = contract_at(entry, weights, layers, dir).unwrap_or_else(|e| panic!("{e}"));
    landed(&contract, dir, planes)
}

/// [`imported`] of `program`, uncut: a family a test holds in memory at the
/// depth it reads ([`crate::programs::sized`]).
pub fn imported_of(
    program: poem::star::Program,
    weights: poem::Dtype,
    dir: &Path,
    planes: &[&str],
) -> MemorySink {
    imported_of_parts(program, weights, &[], dir, planes)
}

/// [`imported_of`] deployed with its optional parts `parts`.
pub fn imported_of_parts(
    program: poem::star::Program,
    weights: poem::Dtype,
    parts: &[&str],
    dir: &Path,
    planes: &[&str],
) -> MemorySink {
    let contract =
        contract_of(program, weights, None, parts, dir).unwrap_or_else(|e| panic!("{e}"));
    landed(&contract, dir, planes)
}

/// The bf16 plane `plane` the import landed.
pub fn plane<'a>(sink: &'a MemorySink, plane: &str) -> &'a [u8] {
    sink.tensors.get(plane).unwrap_or_else(|| {
        let mut names: Vec<_> = sink.tensors.keys().collect();
        names.sort();
        panic!("no plane `{plane}` of {names:?}")
    })
}

/// The bf16 plane `got`'s `i`th value.
pub fn bf16(got: &[u8], i: usize) -> f32 {
    f32::from_bits(u32::from(u16::from_le_bytes([got[2 * i], got[2 * i + 1]])) << 16)
}
