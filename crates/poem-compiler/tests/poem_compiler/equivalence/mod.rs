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

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use poem::Platform;
use poem::star::{Knobs, Program, Source, same_lanes};
use poem_compiler::catalog::Deployment;
use serde_json::Value;

/// What the gate found alike: the lanes it compared, whether it read a
/// checkpoint's contract, and the parts whose media it compared.
#[derive(Debug)]
pub struct Alike {
    pub lanes: usize,
    pub contract: bool,
    pub media: Vec<String>,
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
        act: BTreeMap::new(),
    })
}

/// Whether the program `entry` (a path under [`models`]) serves what the
/// catalog's deployment `deployment` does, read from `checkpoint` if given.
pub fn gate(
    deployment: &str,
    entry: &str,
    checkpoint: Option<&ztensor::Source>,
    ids: Option<&Ids>,
) -> Result<Alike, String> {
    gate_with(deployment, entry, checkpoint, ids, |_| {})
}

/// The ids a released tokenizer spells its added tokens at, by their text:
/// where an older deployment's tokenizer, read from its checkpoint's
/// `tokenizer.json`, finds the markers its package names.
pub type Ids = BTreeMap<String, u32>;

/// The ids a fixture of a release's added tokens holds
/// (`tests/fixtures/<name>.json`, `{"added": {text: id}}`).
pub fn added_tokens(name: &str) -> Ids {
    let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(format!("tests/fixtures/{name}.json"));
    let text = std::fs::read_to_string(&path).expect("a fixture of added tokens is read");
    let json: Value = serde_json::from_str(&text).expect("a fixture of added tokens parses");
    json["added"]
        .as_object()
        .expect("a fixture of added tokens holds `added`")
        .iter()
        .map(|(k, v)| (k.clone(), v.as_u64().expect("an id") as u32))
        .collect()
}

/// [`gate`], the knobs the deployment states changed by `knob` first: how a
/// test sets a program against a deployment it does not serve as.
pub fn gate_with(
    deployment: &str,
    entry: &str,
    checkpoint: Option<&ztensor::Source>,
    ids: Option<&Ids>,
    knob: impl FnOnce(&mut Knobs),
) -> Result<Alike, String> {
    let d = poem_compiler::catalog::deployment(deployment)
        .ok_or_else(|| format!("the catalog serves no `{deployment}`"))?;
    let program = Program::open(&Source::dir(models()), entry)
        .map_err(|e| format!("`{entry}` does not open: {e:#}"))?;
    let mut knobs = knobs(d)?;
    // A deployment naming no drafter drafts by itself, where it can: the
    // program's part `self`.
    if d.deploy.drafter.is_none() && program.parts().any(|p| p == "self") {
        knobs
            .parts
            .get_or_insert_with(Default::default)
            .insert("self".to_string());
    }
    knob(&mut knobs);
    let media = media_difference(d, &program, &knobs, ids)
        .map_err(|how| format!("`{entry}` reads media otherwise than `{deployment}`: {how}"))?;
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
            media,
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
        media,
    })
}

/// The sizes of still a media's framing is compared at: in bounds, past
/// each pixel bound, on the factor and off it, and at the widest aspect.
const FRAMED: [(u32, u32); 12] = [
    (480, 640),
    (500, 333),
    (1, 1),
    (10, 10),
    (31, 33),
    (256, 256),
    (4096, 4096),
    (8000, 6000),
    (20000, 100),
    (100, 20000),
    (17, 3400),
    (1080, 1920),
];

/// Whether the program reads each still as `d` does, the parts compared
/// named: the patch, block and M-RoPE its package states, the frame it
/// gives each size (an error, as the older one refuses, alike), and the
/// markers its package frames a still with, each a special of the program's
/// tokenizer exactly once, at the id the release's tokenizer (`ids`) spells
/// it: a driver frames a still with these and finds their ids by name.
fn media_difference(
    d: &Deployment,
    program: &Program,
    knobs: &Knobs,
    ids: Option<&Ids>,
) -> Result<Vec<String>, String> {
    let was = d
        .package
        .image(&d.model.id, &d.deploy)
        .map_err(|e| format!("the deployment's image: {e:#}"))?;
    let is = program.media(knobs);
    let image = is
        .iter()
        .map(|(part, m)| match m {
            poem::star::Media::Image(i) => (part.clone(), i),
        })
        .next();
    match (was, image) {
        (None, None) => Ok(Vec::new()),
        (Some(_), None) => Err("the deployment reads stills and the program none".into()),
        (None, Some((part, _))) => Err(format!(
            "the program's part `{part}` reads stills and the deployment none"
        )),
        (Some(was), Some((part, is))) => {
            let (a, b) = (
                (was.patch, was.block, was.mrope),
                (is.patch, is.block, is.mrope),
            );
            if a != b {
                return Err(format!("`{part}`: (patch, block, mrope) {a:?} vs {b:?}"));
            }
            for (h, w) in FRAMED {
                let old = d
                    .package
                    .frame(&d.model.id, &d.deploy, h, w, "still")
                    .map_err(|e| format!("{e:#}"));
                let new = is.resize.frame(h, w).map_err(|e| format!("{e:#}"));
                if old.is_ok() != new.is_ok() || (old.is_ok() && old != new) {
                    return Err(format!("`{part}` frames {h} x {w} as {new:?}, not {old:?}"));
                }
            }
            let ids = ids.ok_or_else(|| {
                format!("`{part}`'s markers: the gate is given no ids of the release's tokenizer")
            })?;
            for marker in [&was.prefix, &was.placeholder, &was.suffix] {
                let held: Vec<u32> = program
                    .tokenizers()
                    .values()
                    .filter_map(|(spec, _)| spec.specials.get(marker.as_str()).copied())
                    .collect();
                let [id] = held[..] else {
                    return Err(format!(
                        "`{part}`'s marker {marker:?} is a special of {} of the program's \
                         tokenizers, not one",
                        held.len()
                    ));
                };
                let released = ids.get(marker.as_str()).copied();
                if released != Some(id) {
                    return Err(format!(
                        "`{part}`'s marker {marker:?} is pinned at {id} and the release spells \
                         it at {released:?}"
                    ));
                }
            }
            Ok(vec![part])
        }
    }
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
    /// Its vision tower's depth, width, and MLP width, if it has one.
    pub vision: Option<(u64, u64, u64)>,
    /// Whether its checkpoint holds the MTP head (`mtp.`).
    pub mtp: bool,
    /// Whether its checkpoint holds an EAGLE head (`aux.`), as a head
    /// shipped apart is merged in.
    pub eagle: bool,
}

/// How a checkpoint spells a Qwen 3.5 model's tensors.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layout {
    /// Transformers': `model.language_model.`, the tower `model.visual.`.
    Hf,
    /// MLX's: `language_model.model.`, the tower `vision_tower.`, its patch
    /// embedding channels last and each depthwise convolution `[channels,
    /// kernel, 1]`.
    Mlx,
}

/// A tensor of a fixture checkpoint: its name, shape and dtype.
type Held = (String, Vec<u64>, &'static str);

/// A Hugging Face Qwen 3.5 checkpoint of dimensions `c`, its tensors spelled
/// as Transformers spells them (`scripts/tiny_qwen35.py`; the tower as
/// `model.visual.`), its values zero: what a contract reads is the tensors'
/// names, extents and encodings.
pub fn qwen35_hf(dir: &Path, c: &Qwen35) -> ztensor::Source {
    qwen35_checkpoint(dir, c, Layout::Hf)
}

/// A Qwen 3.5 checkpoint of dimensions `c` laid out as `layout` spells it,
/// its values zero.
pub fn qwen35_checkpoint(dir: &Path, c: &Qwen35, layout: Layout) -> ztensor::Source {
    let mlx = layout == Layout::Mlx;
    let p = if mlx {
        "language_model.model."
    } else {
        "model.language_model."
    };
    let mut tensors: Vec<Held> = Vec::new();
    let mut put = |name: String, shape: Vec<u64>| tensors.push((name, shape, "BF16"));
    put(format!("{p}embed_tokens.weight"), vec![c.vocab, c.hidden]);
    put(format!("{p}norm.weight"), vec![c.hidden]);
    if !c.tied {
        let head = if mlx {
            "language_model.lm_head.weight"
        } else {
            "lm_head.weight"
        };
        put(head.to_string(), vec![c.vocab, c.hidden]);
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
            let conv = if mlx {
                vec![qkv, c.conv_kernel, 1]
            } else {
                vec![qkv, 1, c.conv_kernel]
            };
            put(n("linear_attn.conv1d.weight"), conv);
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
    if let Some((depth, th, ti)) = c.vision {
        // 16-pixel patches two frames deep, a 48-square position grid, 2x2 merges.
        let tower = if mlx {
            "vision_tower."
        } else {
            "model.visual."
        };
        let v = |leaf: &str| format!("{tower}{leaf}");
        let patch = if mlx {
            vec![th, 2, 16, 16, 3]
        } else {
            vec![th, 3, 2, 16, 16]
        };
        put(v("patch_embed.proj.weight"), patch);
        put(v("patch_embed.proj.bias"), vec![th]);
        put(v("pos_embed.weight"), vec![48 * 48, th]);
        for l in 0..depth {
            let b = |leaf: &str| v(&format!("blocks.{l}.{leaf}"));
            for (leaf, shape) in [
                ("norm1.weight", vec![th]),
                ("norm1.bias", vec![th]),
                ("attn.qkv.weight", vec![3 * th, th]),
                ("attn.qkv.bias", vec![3 * th]),
                ("attn.proj.weight", vec![th, th]),
                ("attn.proj.bias", vec![th]),
                ("norm2.weight", vec![th]),
                ("norm2.bias", vec![th]),
                ("mlp.linear_fc1.weight", vec![ti, th]),
                ("mlp.linear_fc1.bias", vec![ti]),
                ("mlp.linear_fc2.weight", vec![th, ti]),
                ("mlp.linear_fc2.bias", vec![th]),
            ] {
                put(b(leaf), shape);
            }
        }
        let merged = 4 * th;
        put(v("merger.norm.weight"), vec![th]);
        put(v("merger.norm.bias"), vec![th]);
        put(v("merger.linear_fc1.weight"), vec![merged, merged]);
        put(v("merger.linear_fc1.bias"), vec![merged]);
        put(v("merger.linear_fc2.weight"), vec![c.hidden, merged]);
        put(v("merger.linear_fc2.bias"), vec![c.hidden]);
    }
    let heads = [("mtp", c.mtp), ("aux", c.eagle)];
    for (p, _) in heads.iter().filter(|(_, held)| *held) {
        // As a release ships it: one fused `fc` over the embedding and the
        // hidden state; MTP's with its norms, EAGLE's without.
        let m = |leaf: &str| format!("{p}.{leaf}");
        let l = |leaf: &str| m(&format!("layers.0.{leaf}"));
        put(m("fc.weight"), vec![c.hidden, 2 * c.hidden]);
        if *p == "mtp" {
            put(m("pre_fc_norm_embedding.weight"), vec![c.hidden]);
            put(m("pre_fc_norm_hidden.weight"), vec![c.hidden]);
            put(m("norm.weight"), vec![c.hidden]);
        }
        put(l("input_layernorm.weight"), vec![c.hidden]);
        put(l("post_attention_layernorm.weight"), vec![c.hidden]);
        put(
            l("self_attn.q_proj.weight"),
            vec![2 * c.q_heads * c.head_dim, c.hidden],
        );
        put(
            l("self_attn.k_proj.weight"),
            vec![c.kv_heads * c.head_dim, c.hidden],
        );
        put(
            l("self_attn.v_proj.weight"),
            vec![c.kv_heads * c.head_dim, c.hidden],
        );
        put(
            l("self_attn.o_proj.weight"),
            vec![c.hidden, c.q_heads * c.head_dim],
        );
        put(l("self_attn.q_norm.weight"), vec![c.head_dim]);
        put(l("self_attn.k_norm.weight"), vec![c.head_dim]);
        put(l("mlp.gate_proj.weight"), vec![c.inter, c.hidden]);
        put(l("mlp.up_proj.weight"), vec![c.inter, c.hidden]);
        put(l("mlp.down_proj.weight"), vec![c.hidden, c.inter]);
    }
    tensors.extend(f32s.into_iter().map(|(n, s)| (n, s, "F32")));
    sparse_safetensors(&dir.join("model.safetensors"), tensors)
}

/// A safetensors file of `tensors`, each zero: its header written and its
/// data left a hole, so a model's checkpoint at full size costs its header.
fn sparse_safetensors(path: &Path, mut tensors: Vec<Held>) -> ztensor::Source {
    tensors.sort_by(|a, b| a.0.cmp(&b.0));
    let mut header = serde_json::Map::new();
    let mut at = 0u64;
    for (name, shape, dtype) in &tensors {
        let width = if *dtype == "F32" { 4 } else { 2 };
        let end = at + shape.iter().product::<u64>() * width;
        header.insert(
            name.clone(),
            serde_json::json!({"dtype": dtype, "shape": shape, "data_offsets": [at, end]}),
        );
        at = end;
    }
    let mut text = serde_json::to_string(&header).expect("a header serializes");
    while !text.len().is_multiple_of(8) {
        text.push(' ');
    }
    let mut file = std::fs::File::create(path).expect("a fixture checkpoint is written");
    use std::io::Write;
    file.write_all(&(text.len() as u64).to_le_bytes())
        .and_then(|()| file.write_all(text.as_bytes()))
        .expect("a fixture header is written");
    file.set_len(8 + text.len() as u64 + at)
        .expect("a fixture checkpoint is sized");
    drop(file);
    ztensor_compat::index(path).expect("a fixture checkpoint opens")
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
