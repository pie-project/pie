//! The equivalence gate: a program serves what the older deployment it
//! replaces does. For a deployment of the catalog (a package in the older
//! style) and the program entry meant to replace it, under the knobs that
//! deployment states, it checks that
//!
//! - each lane, every switch pinned to each of its values, hashes alike
//!   ([`poem::star::same_lanes`]);
//! - the whole graphs, unpinned, are the same ([`poem_ir::canon::difference`]);
//! - a checkpoint reads into the same import contract, the first field that
//!   differs named by its path.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use poem::Platform;
use poem::star::{Knobs, Program, Source, same_lanes};
use poem_compiler::catalog::Deployment;
use serde_json::Value;

/// What the gate found alike: the lanes it compared.
#[derive(Debug)]
pub struct Alike {
    pub lanes: usize,
    pub contract: bool,
}

/// The repository's models directory: where the catalog reads its packages,
/// and where a program's entry and the files it loads sit.
pub fn models() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models")
}

/// The knobs a program is given to serve as `d` does: its kv dtype, the dtype
/// its weights compute in, each weight's precision (its activations'
/// quantization with it), and the parts it serves, its drafter among them.
pub fn knobs(d: &Deployment) -> Result<Knobs, String> {
    let precisions = d
        .package
        .precisions(&d.model.id, &d.deploy)
        .map_err(|e| format!("`{}`: its precisions: {e:#}", d.name))?;
    let mut parts: BTreeSet<String> = d.deploy.parts.iter().cloned().collect();
    parts.extend(d.deploy.drafter.clone());
    Ok(Knobs {
        kv: Some(d.deploy.kv),
        compute: d
            .deploy
            .weights
            .first()
            .and_then(|stated| poem::compute_dtype(stated.dtype)),
        precisions,
        parts: Some(parts),
    })
}

/// Whether the program `entry` (a path under [`models`]) serves what the
/// catalog's deployment `deployment` does, read from `checkpoint` if given.
pub fn gate(
    deployment: &str,
    entry: &str,
    checkpoint: Option<&ztensor::Source>,
) -> Result<Alike, String> {
    let d = poem_compiler::catalog::deployment(deployment)
        .ok_or_else(|| format!("the catalog serves no `{deployment}`"))?;
    let program = Program::open(&Source::dir(models()), entry)
        .map_err(|e| format!("`{entry}` does not open: {e:#}"))?;
    let knobs = knobs(d)?;
    let platform = Platform::Cuda;
    let old = d
        .package
        .trace(&d.model.id, &d.deploy, &d.name, platform)
        .map_err(|e| format!("`{deployment}` does not trace: {e:#}"))?;
    let new = program
        .trace(&d.name, platform, &knobs)
        .map_err(|e| format!("`{entry}` does not trace: {e:#}"))?;
    let lanes =
        same_lanes(&old, &new).map_err(|e| format!("`{entry}` against `{deployment}`: {e}"))?;
    if let Some(how) = poem_ir::canon::difference(&old, &new) {
        return Err(format!(
            "`{entry}` against `{deployment}`: the lanes hash alike, the graphs do not: {how}"
        ));
    }
    let Some(src) = checkpoint else {
        return Ok(Alike {
            lanes,
            contract: false,
        });
    };
    let was = d
        .package
        .import(&d.model.id, &d.deploy, src, platform)
        .map_err(|e| format!("`{deployment}` does not import the checkpoint: {e}"))?;
    let is = program
        .import(src, platform, &knobs)
        .map_err(|e| format!("`{entry}` does not import the checkpoint: {e}"))?;
    if let Some(how) = contract_difference(&was, &is) {
        return Err(format!(
            "`{entry}` reads the checkpoint otherwise than `{deployment}`: {how}"
        ));
    }
    Ok(Alike {
        lanes,
        contract: true,
    })
}

/// The first way contract `b` differs from `a`, by its path: a tensor one
/// holds and the other does not, else the first field of a tensor (keyed by
/// its name) or of the contract that differs.
pub fn contract_difference(
    a: &checkpoint::contract::ModelContract,
    b: &checkpoint::contract::ModelContract,
) -> Option<String> {
    let (a, b) = (
        serde_json::to_value(a).expect("a contract serializes"),
        serde_json::to_value(b).expect("a contract serializes"),
    );
    first_difference("contract", &a, &b)
}

fn first_difference(path: &str, a: &Value, b: &Value) -> Option<String> {
    if a == b {
        return None;
    }
    match (a, b) {
        (Value::Object(x), Value::Object(y)) => {
            let keys: BTreeSet<&String> = x.keys().chain(y.keys()).collect();
            keys.into_iter().find_map(|k| {
                let at = format!("{path}.{k}");
                match (x.get(k), y.get(k)) {
                    (Some(p), Some(q)) => first_difference(&at, p, q),
                    (p, q) => Some(format!("{at}: {} vs {}", shown(p), shown(q))),
                }
            })
        }
        (Value::Array(x), Value::Array(y)) if named(x) && named(y) => {
            let name = |v: &Value| v.get("name").and_then(Value::as_str).map(str::to_string);
            let (xs, ys): (BTreeSet<String>, BTreeSet<String>) = (
                x.iter().filter_map(name).collect(),
                y.iter().filter_map(name).collect(),
            );
            if let Some(only) = xs.difference(&ys).next() {
                return Some(format!("{path}[{only}]: held by the older deployment only"));
            }
            if let Some(only) = ys.difference(&xs).next() {
                return Some(format!("{path}[{only}]: held by the program only"));
            }
            x.iter().find_map(|p| {
                let n = name(p)?;
                let q = y.iter().find(|q| name(q).as_deref() == Some(n.as_str()))?;
                first_difference(&format!("{path}[{n}]"), p, q)
            })
        }
        (Value::Array(x), Value::Array(y)) => {
            if x.len() != y.len() {
                return Some(format!("{path}: {} vs {} entries", x.len(), y.len()));
            }
            x.iter()
                .zip(y)
                .enumerate()
                .find_map(|(i, (p, q))| first_difference(&format!("{path}[{i}]"), p, q))
        }
        _ => Some(format!("{path}: {a} vs {b}")),
    }
}

/// Whether every entry of `items` is an object with a `name`.
fn named(items: &[Value]) -> bool {
    !items.is_empty()
        && items
            .iter()
            .all(|v| v.get("name").is_some_and(Value::is_string))
}

fn shown(v: Option<&Value>) -> String {
    v.map_or_else(|| "absent".to_string(), Value::to_string)
}

/// A Qwen 3.5 model's dimensions, as its spec and its entry state them.
pub struct Qwen35 {
    pub vocab: u64,
    pub hidden: u64,
    pub layers: u64,
    pub attn_every: u64,
    pub q_heads: u64,
    pub kv_heads: u64,
    pub head_dim: u64,
    pub k_heads: u64,
    pub v_heads: u64,
    pub k_dim: u64,
    pub v_dim: u64,
    pub conv_kernel: u64,
    pub inter: u64,
    pub tied: bool,
}

/// A Hugging Face Qwen 3.5 checkpoint of dimensions `c`, its tensors spelled
/// as Transformers spells them (`scripts/tiny_qwen35.py`), its values zero:
/// what a contract reads is the tensors' names, extents and encodings.
pub fn qwen35_hf(dir: &Path, c: &Qwen35) -> ztensor::Source {
    let p = "model.language_model.";
    let mut tensors: Vec<(String, Vec<u64>, ztensor::Leaf)> = Vec::new();
    let mut put = |name: String, shape: Vec<u64>| tensors.push((name, shape, ztensor::Leaf::BF16));
    put(format!("{p}embed_tokens.weight"), vec![c.vocab, c.hidden]);
    put(format!("{p}norm.weight"), vec![c.hidden]);
    if !c.tied {
        put("lm_head.weight".to_string(), vec![c.vocab, c.hidden]);
    }
    let qkv = 2 * c.k_heads * c.k_dim + c.v_heads * c.v_dim;
    let mut f32s = Vec::new();
    for l in 0..c.layers {
        let n = |leaf: &str| format!("{p}layers.{l}.{leaf}");
        put(n("input_layernorm.weight"), vec![c.hidden]);
        put(n("post_attention_layernorm.weight"), vec![c.hidden]);
        if (l + 1) % c.attn_every == 0 {
            put(
                n("self_attn.q_proj.weight"),
                vec![2 * c.q_heads * c.head_dim, c.hidden],
            );
            put(
                n("self_attn.k_proj.weight"),
                vec![c.kv_heads * c.head_dim, c.hidden],
            );
            put(
                n("self_attn.v_proj.weight"),
                vec![c.kv_heads * c.head_dim, c.hidden],
            );
            put(
                n("self_attn.o_proj.weight"),
                vec![c.hidden, c.q_heads * c.head_dim],
            );
            put(n("self_attn.q_norm.weight"), vec![c.head_dim]);
            put(n("self_attn.k_norm.weight"), vec![c.head_dim]);
        } else {
            put(n("linear_attn.in_proj_qkv.weight"), vec![qkv, c.hidden]);
            put(
                n("linear_attn.in_proj_z.weight"),
                vec![c.v_heads * c.v_dim, c.hidden],
            );
            put(n("linear_attn.in_proj_b.weight"), vec![c.v_heads, c.hidden]);
            put(n("linear_attn.in_proj_a.weight"), vec![c.v_heads, c.hidden]);
            put(n("linear_attn.conv1d.weight"), vec![qkv, 1, c.conv_kernel]);
            put(n("linear_attn.dt_bias"), vec![c.v_heads]);
            f32s.push((n("linear_attn.A_log"), vec![c.v_heads]));
            put(n("linear_attn.norm.weight"), vec![c.v_dim]);
            put(
                n("linear_attn.out_proj.weight"),
                vec![c.hidden, c.v_heads * c.v_dim],
            );
        }
        put(n("mlp.gate_proj.weight"), vec![c.inter, c.hidden]);
        put(n("mlp.up_proj.weight"), vec![c.inter, c.hidden]);
        put(n("mlp.down_proj.weight"), vec![c.hidden, c.inter]);
    }
    tensors.extend(f32s.into_iter().map(|(n, s)| (n, s, ztensor::Leaf::F32)));
    tensors.sort_by(|a, b| a.0.cmp(&b.0));
    let path = dir.join("model.zt");
    let mut writer = ztensor::Writer::create(&path).expect("a fixture checkpoint is written");
    for (name, shape, leaf) in tensors {
        let width = if matches!(leaf, ztensor::Leaf::F32) {
            4
        } else {
            2
        };
        let bytes = vec![0u8; shape.iter().product::<u64>() as usize * width];
        writer
            .add(&name, shape, leaf, &bytes)
            .expect("a fixture tensor is written");
    }
    writer.finish().expect("a fixture checkpoint is finished");
    ztensor::Source::open(&path).expect("a fixture checkpoint opens")
}

/// A directory of its own under the system's temporary one, removed when
/// dropped: where a gate's fixture checkpoint is written.
pub struct Scratch(PathBuf);

impl Scratch {
    pub fn new(label: &str) -> Scratch {
        static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let n = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "pie-equivalence-{label}-{}-{n}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).expect("a scratch directory is made");
        Scratch(dir)
    }

    pub fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}
