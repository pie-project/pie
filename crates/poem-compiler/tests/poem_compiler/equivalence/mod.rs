//! The equivalence gate: a program serves what the older deployment it
//! replaces does. For a deployment of the catalog (a package in the older
//! style) and the program entry meant to replace it, under the knobs that
//! deployment states, it checks that
//!
//! - each lane, every switch pinned to each of its values, hashes alike
//!   ([`poem::star::same_lanes`]);
//! - the whole graphs, unpinned, are the same ([`poem_ir::canon::difference`]);
//! - a checkpoint reads into the same import contract, the first field that
//!   differs named by its path, and its load plans over the checkpoint.
//!
//! The knobs are the deployment's, each weight's activations' quantization
//! stated by its group (`act`), as a program is given it.
//!
//! The Qwen 3.5 family's older package is gone: its programs are tested by
//! what they read and serve ([`served`], [`loads`]) over checkpoints spelled
//! as its releases spell them, and held by their pinned digests.

pub mod audio;
pub mod chatterbox;
pub mod csm;
pub mod f5_tts;
pub mod fish_drama3;
pub mod kokoro;
pub mod omnivoice;
pub mod qwen3_tts;
pub mod stable_audio;
pub mod voxcpm2;
pub mod zonos3;

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use checkpoint::contract::ModelContract;
use poem::Platform;
use poem::star::{Knobs, Program, Source};
use poem_compiler::catalog::{Deployment, Refused, one_rank};
use serde_json::Value;

pub mod altered;
pub mod closure;
pub mod conformer;
pub mod deepseek3;
pub mod deepseek4;
pub mod diffusion;
pub mod dots3_note;
pub mod encoders;
pub mod ergo;
pub mod ernie5;
pub mod falcon;
pub mod family;
pub mod florence2;
pub mod gemma;
pub mod gigachat4;
pub mod glm4;
pub mod glm5;
pub mod glm5_next;
pub mod gpt2;
pub mod gpt_neox;
pub mod gpt_oss;
pub mod granite_docling;
pub mod haru;
pub mod hunyuan4;
pub mod infix;
pub mod inkling;
pub mod kimi_k3;
pub mod lfm2_moe;
pub mod lfm3;
pub mod llama;
pub mod llama4;
pub mod mimi;
pub mod mimo2;
pub mod minicpm5;
pub mod minimax_h3;
pub mod minimax_m2;
pub mod minimax_m3;
pub mod mistral3;
pub mod moondream2;
pub mod moonshine;
pub mod muse;
pub mod nanbeige4;
pub mod nemotron_h;
pub mod owl2;
pub mod paddleocr_vl;
pub mod phi;
pub mod pi0;
pub mod quant;
pub mod qwen;
pub mod qwen25_vl;
pub mod qwen3_asr;
pub mod qwen3_vl;
pub mod releases;
pub mod retired;
pub mod smolvla;
pub mod unlimited_ocr;
pub mod vision_encoders;
pub mod wav2vec2;
pub mod whisper;

/// What the gate found alike: whether it read a checkpoint's contract, and the parts whose media it compared.
#[derive(Debug)]
pub struct Alike {
    /// The lanes compared, one per pick of a value for every switch.
    pub lanes: usize,
    pub contract: bool,
    pub media: Vec<String>,
}

/// The repository's models directory: where the catalog reads its packages,
/// and where a program's entry and the files it loads sit.
pub use crate::programs::{models, program};

/// `entry` served from `src` as it is stored, where no older deployment is
/// left to set it against.
pub fn served(entry: &str, src: &ztensor::Source) -> Result<Deployment, Refused> {
    Deployment::of_program(program(entry), "default", src, None, None, 1, 1)
}

/// `entry` served from `src`, an import to the one dtype `weights` of it,
/// with `parts` and drafting by `drafter`.
pub fn imported(
    entry: &str,
    weights: poem::Precision,
    parts: &[&str],
    drafter: Option<&str>,
) -> Result<Deployment, Refused> {
    Deployment::of_target(
        program(entry),
        poem::star::Deploy {
            weights: vec![weights],
            parts: parts.iter().map(|p| (*p).to_string()).collect(),
            drafter: drafter.map(str::to_string),
            ..one_rank(poem::Dtype::Bf16, poem::Dtype::Bf16)
        },
    )
}

/// What `d` reads of `src`, its load planned over the checkpoint: a plane
/// read at extents its bytes do not hold (an unpack, a scale) fails here.
pub fn loads(d: &Deployment, src: &ztensor::Source) -> Result<ModelContract, String> {
    let contract = d
        .contract(src, Platform::Cuda)
        .map_err(|e| format!("does not read the checkpoint: {e}"))?;
    planned(src, &contract)?;
    Ok(contract)
}

/// The load of `contract` planned over `src`, its stated tables (a route's
/// one-hots) mounted as a load mounts them.
fn planned(src: &ztensor::Source, contract: &ModelContract) -> Result<(), String> {
    let held = checkpoint::file::zt::describe(src)
        .map_err(|e| format!("does not describe the checkpoint: {e}"))?;
    let (held, mounted) = checkpoint::plan::constant::mounted(&held, contract)
        .map_err(|e| format!("does not mount its constants: {e}"))?;
    checkpoint::plan::build::build(&held, &mounted, checkpoint::plan::StorageTarget::default())
        .map_err(|e| format!("does not plan its load of the checkpoint: {e:#}"))?;
    Ok(())
}

/// How `contract` reads the plane `name`.
pub fn read_of(contract: &ModelContract, name: &str) -> String {
    let t = contract
        .tensors
        .iter()
        .find(|t| t.name == name)
        .unwrap_or_else(|| panic!("the contract reads no `{name}`"));
    format!("{:?}", t.expr)
}

/// The knobs a program is given to serve as `d` does: its kv dtype, the dtype
/// its weights compute in, each weight's precision (its activations'
/// quantization with it), and the parts it serves, its drafter among them.
pub fn knobs(d: &Deployment) -> Result<Knobs, String> {
    let precisions = d
        .package()
        .unwrap()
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
        act: None,
        weights: None,
        layers: None,
        yarn: d.deploy.yarn,
    })
}

/// `knobs` stating each weight's activations' quantization by its group, as
/// a program is given it, where the older deployment stated it weight by
/// weight: every weight of a group quantizing its activations alike, none
/// outside a group, and a member reading them as they are only where its
/// dtype forms no acted pair with its group's quantization (a bf16
/// projection, or NVFP4 under e4m3 activations, beside FP8 ones).
pub fn acts_by_group(knobs: &mut Knobs, groups: &BTreeMap<String, String>) -> Result<(), String> {
    let mut by_group: BTreeMap<String, (String, poem_ir::ActQuant)> = BTreeMap::new();
    let mut plain: Vec<(String, poem::Dtype)> = Vec::new();
    for (name, precision) in &mut knobs.precisions {
        let Some(act) = precision.act.take() else {
            plain.push((name.clone(), precision.dtype));
            continue;
        };
        let Some(group) = groups.get(name) else {
            return Err(format!(
                "`{name}` quantizes its activations ({act:?}), and is in no group"
            ));
        };
        match by_group.get(group) {
            Some((first, was)) if *was != act => {
                return Err(format!(
                    "the group `{group}` quantizes `{first}`'s activations as {was:?} and \
                     `{name}`'s as {act:?}"
                ));
            }
            Some(_) => {}
            None => {
                by_group.insert(group.clone(), (name.clone(), act));
            }
        }
    }
    for (name, dtype) in plain {
        let Some((first, act)) = groups.get(&name).and_then(|g| by_group.get(g)) else {
            continue;
        };
        if poem::Precision::pairs(dtype, *act) {
            return Err(format!(
                "the group `{}` quantizes `{first}`'s activations as {act:?} and reads \
                 `{name}`'s ({dtype:?}) as they are",
                groups[&name]
            ));
        }
    }
    knobs.act = Some(
        by_group
            .into_iter()
            .map(|(group, (_, act))| (group, act))
            .collect(),
    );
    Ok(())
}

/// The older deployments a size's entry does not serve as by itself: one
/// stored dtype was served with its activations quantized and without, and
/// the entry states what its release's checkpoint prescribes. The other is
/// the `act` knob's to ask for. Why, then the deployments.
const ACTS_OTHERWISE: &[(&str, &[&str])] = &[
    (
        "The NVFP4 export's config quantizes its experts' activations, and it holds an input scale beside each expert.",
        &[
            "glm46-bf16-nvfp4-nvfp4-kv-bf16",
            "glm47-bf16-nvfp4-nvfp4-kv-bf16",
            "glm47-mini-bf16-nvfp4-nvfp4-kv-bf16",
            "glm53-bf16-nvfp4-e4m3tile128a8-kv-bf16",
            "glm53-bf16-nvfp4-kv-bf16",
            "glm53-mini-bf16-nvfp4-e4m3tile128a8-kv-bf16",
            "glm53-mini-bf16-nvfp4-kv-bf16",
            "minimax-m25-bf16-nvfp4-kv-bf16",
            "minimax-m25-mini-bf16-nvfp4-kv-bf16",
            "minimax-m27-bf16-nvfp4-kv-bf16",
            "gemma4-26b-a4b-bf16-nvfp4-kv-e4m3",
            "qwen3-30b-a3b-nvfp4-nvfp4-kv-bf16",
            "qwen3-30b-a3b-mini-nvfp4-nvfp4-kv-bf16",
            "qwen38-flash-next-bf16-nvfp4-kv-bf16",
            "qwen38-flash-next-mini-bf16-nvfp4-kv-bf16",
            "qwen4-35b-a3b-bf16-nvfp4-kv-bf16",
            "qwen4-35b-a3b-mini-bf16-nvfp4-kv-bf16",
        ],
    ),
    (
        "The NVFP4 export holds an input scale beside each expert, where its config says nothing or was not read.",
        &[
            "qwen3-235b-a22b-nvfp4-nvfp4-kv-bf16",
            "qwen3-235b-a22b-2507-nvfp4-nvfp4-kv-bf16",
            "qwen3-235b-a22b-2507-mini-nvfp4-nvfp4-kv-bf16",
            "qwen3-coder-480b-a35b-nvfp4-nvfp4-kv-bf16",
            "qwen3-coder-480b-a35b-mini-nvfp4-nvfp4-kv-bf16",
        ],
    ),
    (
        "The NVFP4 export's config quantizes its experts' activations; its tensors were not read.",
        &[
            "glm45-air-bf16-nvfp4-nvfp4-kv-bf16",
            "glm45-air-mini-bf16-nvfp4-nvfp4-kv-bf16",
        ],
    ),
    (
        "No NVFP4 export of this size was found: served as the exports of its family's other sizes are.",
        &[
            "glm45-bf16-nvfp4-nvfp4-kv-bf16",
            "qwen3-30b-a3b-2507-nvfp4-nvfp4-kv-bf16",
            "qwen3-coder-30b-a3b-nvfp4-nvfp4-kv-bf16",
        ],
    ),
    (
        "The copies of the NVFP4 export read hold an input scale beside each expert; they were not compared with the maker's own files.",
        &[
            "muse-spark-open-bf16-nvfp4-kv-bf16",
            "muse-spark-open-mini-l8-bf16-nvfp4-kv-bf16",
        ],
    ),
    (
        "The release's config quantizes its activations (`activation_scheme: dynamic`).",
        &[
            "ernie55-flash-bf16-mxfp4-kv-bf16",
            "ernie55-flash-e4m3tile128a8-mxfp4-kv-bf16",
            "ernie55-flash-mini-bf16-mxfp4-kv-bf16",
            "glm53-mini-e4m3tile128-kv-bf16",
            "dsv41-flash-bf16-mxfp4-kv-bf16",
            "dsv41-flash-u4g64-mxfp4-kv-bf16",
            "dsv41-flash-dspark-u4g64-mxfp4-kv-bf16",
            "dsv41-flash-trunc8-u4g64-mxfp4-kv-bf16",
            "dsv41-flash-mini-bf16-mxfp4-kv-bf16",
            "dsv41-flash-mini-u4g64-mxfp4-kv-bf16",
            "dsv4-flash-mtp-bf16-mxfp4-kv-bf16",
            "dsv4-flash-bf16-mxfp4-kv-bf16",
            "dsv4-flash-mini-bf16-mxfp4-kv-bf16",
            "dsv4-flash-mini-e4m3tile128-mxfp4-kv-bf16",
            "dsv4-pro-bf16-mxfp4-kv-bf16",
            "dsv4-pro-mini-bf16-mxfp4-kv-bf16",
            "mimo26-flash-bf16-mxfp4-kv-bf16",
            "mimo26-flash-mini-bf16-mxfp4-kv-bf16",
            "mimo26-flash-l6-bf16-mxfp4-kv-bf16",
            "mimo26-pro-bf16-mxfp4-kv-bf16",
            "mimo26-pro-mini-bf16-mxfp4-kv-bf16",
        ],
    ),
    (
        "The release's config quantizes its weights alone.",
        &[
            "kimik3-mini-bf16-mxfp4a8-kv-bf16",
            "kimik3-l4-bf16-mxfp4a8-kv-bf16",
        ],
    ),
];

/// Whether the model itself, given no `act` knob, quantizes the activations
/// of what `knobs` holds as the older deployment `deployment` did (`knobs`'
/// own, by group); for one [`ACTS_OTHERWISE`] names, that it does not.
fn states_the_acts(
    deployment: &str,
    entry: &str,
    program: &Program,
    knobs: &Knobs,
) -> Result<(), String> {
    let stated = program
        .stored_acts(&knobs.precisions)
        .map_err(|e| format!("`{entry}` against `{deployment}`: {e:#}"))?;
    let apart = ACTS_OTHERWISE
        .iter()
        .find(|(_, names)| names.contains(&deployment));
    match (Some(&stated) == knobs.act.as_ref(), apart) {
        (true, None) | (false, Some(_)) => Ok(()),
        (false, None) => Err(format!(
            "`{entry}` states it quantizes the activations of {stated:?}, and `{deployment}` \
             those of {:?}",
            knobs.act
        )),
        (true, Some((why, _))) => Err(format!(
            "`{entry}` quantizes its activations as `{deployment}` did, which is set apart: {why}"
        )),
    }
}

thread_local! {
    static ROOT: RefCell<Option<PathBuf>> = const { RefCell::new(None) };
}

/// Where the gate opens a program's entry: [`models`], unless [`within`]
/// says otherwise on this thread.
fn root() -> PathBuf {
    ROOT.with(|r| r.borrow().clone()).unwrap_or_else(models)
}

/// Writes into the scratch models directory `dir` the files an entry of
/// `models` may load ([`poem::star::shared_files`]): its `lib/`, and its
/// families wherever they live.
pub fn write_shared(dir: &Path, models: &Path) {
    std::fs::create_dir_all(dir.join("lib")).expect("a scratch lib is made");
    for (name, text) in poem::star::shared_files(models).expect("the shared files are read") {
        std::fs::write(dir.join(&name), text).expect("a shared file is written");
    }
}

/// `f` run with the gate opening its programs from `dir` (a models
/// directory of altered entries, [`altered::altered_models`]) rather than
/// [`models`]: how a family gates its older deployments against a program
/// with an intended divergence taken out.
pub fn within<T>(dir: &Path, f: impl FnOnce() -> T) -> T {
    let was = ROOT.with(|r| r.replace(Some(dir.to_path_buf())));
    let out = f();
    ROOT.with(|r| *r.borrow_mut() = was);
    out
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
    gated(deployment, entry, checkpoint, ids, Precisions::Older, knob)
}

/// Where the gate's program takes each weight's precision from.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Precisions {
    /// The older deployment's, weight by weight.
    Older,
    /// What the checkpoint stores ([`Program::stored_precisions`]).
    Stored,
    /// The deployment's one dtype as the import's target, each group laid
    /// out as the model's `precisions(target)` states.
    Target,
}

/// [`gate`], the program importing to the deployment's one dtype as its
/// target: each weight's precision what the model's `precisions(target)`
/// lays out, not what the older deployment states, its activations'
/// quantization still the deployment's.
pub fn gate_by_target(
    deployment: &str,
    entry: &str,
    checkpoint: Option<&ztensor::Source>,
    ids: Option<&Ids>,
) -> Result<Alike, String> {
    gated(
        deployment,
        entry,
        checkpoint,
        ids,
        Precisions::Target,
        |_| {},
    )
}

/// [`gate`], the program serving `checkpoint` as it is stored: each
/// weight's precision what [`Program::stored_precisions`] tells of it, not
/// what the older deployment states, its activations' quantization still
/// the deployment's.
pub fn gate_as_stored(
    deployment: &str,
    entry: &str,
    checkpoint: &ztensor::Source,
    ids: Option<&Ids>,
) -> Result<Alike, String> {
    gated(
        deployment,
        entry,
        Some(checkpoint),
        ids,
        Precisions::Stored,
        |_| {},
    )
}

/// Each of `deployments` served by `entry` over the published release
/// `release` (its list in `pins/releases/`): imported as the older package
/// imports it ([`gate`]), and served as it is stored ([`gate_as_stored`]).
pub fn serves_release(release: &str, entry: &str, deployments: &[&str], ids: Option<&Ids>) {
    let dir = Scratch::new(release);
    let src = retired::release(release).write(dir.path());
    for &deployment in deployments {
        for alike in [
            gate(deployment, entry, Some(&src), ids),
            gate_as_stored(deployment, entry, &src, ids),
        ] {
            let alike = alike.unwrap_or_else(|e| panic!("{release}: {e}"));
            assert!(alike.contract, "{release}: {deployment}: {alike:?}");
        }
    }
}

/// Each of `deployments` served by `entry` over the published release
/// `release`, whose codes it widens to the dtype it states: as the older
/// package reads it ([`gate`]), as the program's one target
/// ([`gate_by_target`]) and as stored ([`gate_as_stored`]).
pub fn widens_release(release: &str, entry: &str, deployments: &[&str]) {
    let dir = Scratch::new(release);
    let src = retired::release(release).write(dir.path());
    for &deployment in deployments {
        for alike in [
            gate(deployment, entry, Some(&src), None),
            gate_by_target(deployment, entry, Some(&src), None),
            gate_as_stored(deployment, entry, &src, None),
        ] {
            let alike = alike.unwrap_or_else(|e| panic!("{release}: {e}"));
            assert!(alike.contract, "{release}: {deployment}: {alike:?}");
        }
    }
}

/// Imports `src` into `entry` as it is stored and plans its load: the dtype
/// each weight is told to be held at, for a release no older deployment
/// reads.
pub fn imports_as_stored(
    src: &ztensor::Source,
    entry: &str,
) -> Result<BTreeMap<String, poem::Dtype>, String> {
    let program = poem_compiler::catalog::open_spelled(&poem::star::Source::dir(models()), entry)
        .map_err(|e| format!("{e:#}"))?;
    let precisions = (program.stored_precisions(src)).map_err(|e| format!("{e:#}"))?;
    let told = precisions
        .iter()
        .map(|(n, p)| (n.clone(), p.dtype))
        .collect();
    let knobs = Knobs {
        precisions,
        ..Knobs::default()
    };
    let is = (program.import(src, Platform::Cuda, &knobs))
        .map_err(|e| format!("`{entry}` does not import the checkpoint: {e}"))?;
    planned(src, &is).map_err(|e| format!("`{entry}` {e}"))?;
    Ok(told)
}

fn gated(
    deployment: &str,
    entry: &str,
    checkpoint: Option<&ztensor::Source>,
    ids: Option<&Ids>,
    precisions: Precisions,
    knob: impl FnOnce(&mut Knobs),
) -> Result<Alike, String> {
    let program = poem_compiler::catalog::open_spelled(&Source::dir(root()), entry)
        .map_err(|e| format!("`{entry}` does not open: {e:#}"))?;
    gate_program(
        deployment, entry, &program, checkpoint, ids, precisions, knob,
    )
}

/// [`gate`] of a program opened already (one edited in memory, say), named
/// `entry` in what it reports, its precisions taken as `precisions` says.
pub fn gate_program(
    deployment: &str,
    entry: &str,
    program: &Program,
    checkpoint: Option<&ztensor::Source>,
    ids: Option<&Ids>,
    precisions: Precisions,
    knob: impl FnOnce(&mut Knobs),
) -> Result<Alike, String> {
    let d = retired::older(deployment)?;
    let mut knobs = d.knobs()?;
    // A deployment naming no drafter drafts by itself, where it can: the
    // program's part `self`.
    if d.deploy.drafter.is_none() && program.parts().any(|p| p == "self") {
        knobs
            .parts
            .get_or_insert_with(Default::default)
            .insert("self".to_string());
    }
    acts_by_group(&mut knobs, program.groups())
        .map_err(|why| format!("`{entry}` against `{deployment}`: {why}"))?;
    states_the_acts(&d.name, entry, program, &knobs)?;
    match precisions {
        Precisions::Older => {}
        Precisions::Stored => {
            let src = checkpoint.expect("a program serves a checkpoint as stored");
            knobs.precisions = program
                .stored_precisions(src)
                .map_err(|e| format!("`{entry}` tells no precisions of the checkpoint: {e:#}"))?;
        }
        Precisions::Target => {
            let [one] = d.deploy.weights[..] else {
                return Err(format!(
                    "`{deployment}` stores its weights at {} dtypes, which no one target is",
                    d.deploy.weights.len()
                ));
            };
            knobs.precisions.clear();
            knobs.weights = Some(one.dtype);
        }
    }
    knob(&mut knobs);
    // Served by the entry itself, with no `act` knob, where that is the same.
    let own = Knobs {
        act: None,
        ..knobs.clone()
    };
    let acts = program
        .target_acts(&own)
        .map_err(|e| format!("`{entry}` against `{deployment}`: {e:#}"))?;
    if knobs.act.as_ref() == Some(&acts) {
        knobs = own;
    }
    let media = media_difference(&d, program, &knobs, ids)
        .map_err(|how| format!("`{entry}` reads media otherwise than `{deployment}`: {how}"))?;
    let new = program
        .trace(&d.name, Platform::Cuda, &knobs)
        .map_err(|e| format!("`{entry}` does not trace: {e:#}"))?;
    let lanes = d.same_graph(&new, entry)?;
    let Some(src) = checkpoint else {
        return Ok(Alike {
            lanes,
            contract: false,
            media,
        });
    };
    let is = d.same_contract(src, entry, || {
        // A deployment the older package reads under its joins is read
        // under the program's own, as a load reads it (a reader may take
        // the joined plane apart into its legs too, where nothing joins).
        let plain = || program.import(src, Platform::Cuda, &knobs);
        if retired::reads_joined(deployment) {
            let lowering = poem_compiler::catalog::lowering_of(&new, d.deploy.tp);
            program
                .import_lowered(src, Platform::Cuda, &knobs, &retired::joined(lowering))
                .or_else(|_| plain())
        } else {
            plain()
        }
        .map_err(|e| format!("`{entry}` does not import the checkpoint: {e}"))
    })?;
    planned(src, &is).map_err(|e| format!("`{entry}` {e}"))?;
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
    d: &retired::Older,
    program: &Program,
    knobs: &Knobs,
    ids: Option<&Ids>,
) -> Result<Vec<String>, String> {
    let is = program.media(knobs);
    let image = is
        .iter()
        .map(|(part, m)| match m {
            poem::star::Media::Image(i) => (part.clone(), i),
        })
        .next();
    // Where the program widens a still to a least side before it frames it and
    // the older package does not, the older frame of the still so widened is
    // the one to agree with.
    let least = match &image {
        Some((_, i)) => match i.resize {
            poem::star::Resize::Smart { min_side, .. } => min_side.unwrap_or(0),
            _ => 0,
        },
        None => 0,
    };
    let widened = FRAMED.map(|(h, w)| {
        let by = |n: u32| (u64::from(n) * u64::from(least) / u64::from(h.min(w))) as u32;
        if h.min(w) < least {
            (by(h), by(w))
        } else {
            (h, w)
        }
    });
    let was = d.stills(&widened)?;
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
            for ((h, w), old) in FRAMED.into_iter().zip(&was.frames) {
                let new = is.resize.frame(h, w).map_err(|e| format!("{e:#}"));
                if new.as_ref().ok() != old.as_ref() {
                    return Err(format!("`{part}` frames {h} x {w} as {new:?}, not {old:?}"));
                }
                // The host counts a still's tokens; an older deployment
                // spends one a block.
                if let Some((fh, fw)) = *old {
                    let side = was.patch * was.block;
                    let spent = u64::from(fh / side) * u64::from(fw / side);
                    let counted = is.tokens(h, w).map_err(|e| format!("`{part}`: {e:#}"))?;
                    if counted != spent {
                        return Err(format!(
                            "`{part}` counts {counted} tokens for a {h} x {w} still, not {spent}"
                        ));
                    }
                }
            }
            let ids = ids.ok_or_else(|| {
                format!("`{part}`'s markers: the gate is given no ids of the release's tokenizer")
            })?;
            // A still framed by no prefix or suffix states the marker empty:
            // no marker, no id to pin.
            for marker in was.markers.iter().filter(|m| !m.is_empty()) {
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
    // Equal contracts are told so without their JSON trees: a release-size
    // contract's two trees took some thirteen gigabytes.
    if a == b {
        return None;
    }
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
#[derive(Clone, Copy)]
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
    /// Its routed experts' count and its shared expert's width, where its
    /// MLPs are routed (each expert `inter` wide).
    pub routed: Option<(u64, u64)>,
    /// The DFlash head its checkpoint holds under `aux.`, if any.
    pub dflash: Option<Dflash>,
}

/// A DFlash head's dimensions: the trunk layers it taps, its blocks, and
/// each block's attention and MLP.
#[derive(Clone, Copy, Debug)]
pub struct Dflash {
    pub taps: u64,
    pub blocks: u64,
    pub q_heads: u64,
    pub kv_heads: u64,
    pub head_dim: u64,
    pub inter: u64,
    /// DFlash2's dynamic convolution over each block's sublayers: its taps
    /// and its group's width.
    pub conv: Option<(u64, u64)>,
    /// Its readout: DFlash2's candidate selector or DSpark's Markov head,
    /// and its rank.
    pub readout: Option<(Readout, u64)>,
}

/// A block drafter's readout past its plain argmax.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Readout {
    Selector,
    Markov,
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
    /// MLX's, as mlx-community's 4-bit releases store it: each projection,
    /// the table and the head affine 4-bit codes in groups of 64 (`.weight`
    /// u32 words beside bf16 `.scales` and `.biases`), the router and the
    /// shared expert's gate 8-bit; the rest as [`Layout::Mlx`] stores it.
    MlxU4,
    /// Transformers' names as NVIDIA ModelOpt quantizes a release: each
    /// expert and the shared expert NVFP4 (`.weight` e2m1 pairs,
    /// `.weight_scale` e4m3 per 16, scalar `.weight_scale_2` and
    /// `.input_scale`), each attention and recurrence projection FP8 (e4m3
    /// under one `.weight_scale`), the rest bf16.
    ModelOpt,
    /// Qwen3-Next's release: `model.`, each GDN's q, k, v and z fused head
    /// by head (`in_proj_qkvz`) and its beta and alpha (`in_proj_ba`),
    /// experts expert by expert, no tower.
    Next,
    /// Qwen3-Next's FP8 release: [`Layout::Next`], each attention and
    /// recurrence projection, expert and the shared expert e4m3 beside f32
    /// `.weight_scale_inv` factors a 128-square block; `in_proj_ba`, the
    /// router and the shared expert's gate bf16.
    NextFp8,
    /// [`Layout::Next`] as mlx-community's 4-bit recipe stores it
    /// ([`Layout::MlxU4`]'s codes under the release's names).
    NextMlxU4,
    /// Transformers' names as Qwen's FP8 releases store them: each
    /// attention and recurrence projection, expert, shared expert and
    /// dense MLP e4m3 beside f32 `.weight_scale_inv` factors a 128-square
    /// block, as [`Layout::NextFp8`]; the rest bf16.
    HfFp8,
}

/// A tensor of a fixture checkpoint: its name, shape and dtype.
pub type Held = (String, Vec<u64>, &'static str);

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
    qwen35_checkpoint_with(dir, c, layout, |_| {})
}

/// [`qwen35_checkpoint`], its tensors' names, shapes and dtypes edited by
/// `edit` before it is written.
pub fn qwen35_checkpoint_with(
    dir: &Path,
    c: &Qwen35,
    layout: Layout,
    edit: impl FnOnce(&mut Vec<Held>),
) -> ztensor::Source {
    let mlx = matches!(layout, Layout::Mlx | Layout::MlxU4);
    let modelopt = layout == Layout::ModelOpt;
    let next = matches!(layout, Layout::Next | Layout::NextFp8 | Layout::NextMlxU4);
    // MLX's shapes (its convolutions channels last, its experts banked),
    // under whichever names.
    let mlx_shaped = mlx || layout == Layout::NextMlxU4;
    // Expert by expert, as a quantizer of each linear stores them.
    let by_expert = modelopt || next || layout == Layout::HfFp8;
    let p = if mlx {
        "language_model.model."
    } else if next {
        "model."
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
            if next {
                put(
                    n("linear_attn.in_proj_qkvz.weight"),
                    vec![qkv + c.v_heads * c.v_dim, c.hidden],
                );
                put(
                    n("linear_attn.in_proj_ba.weight"),
                    vec![2 * c.v_heads, c.hidden],
                );
            } else {
                put(n("linear_attn.in_proj_qkv.weight"), vec![qkv, c.hidden]);
                put(
                    n("linear_attn.in_proj_z.weight"),
                    vec![c.v_heads * c.v_dim, c.hidden],
                );
                put(n("linear_attn.in_proj_b.weight"), vec![c.v_heads, c.hidden]);
                put(n("linear_attn.in_proj_a.weight"), vec![c.v_heads, c.hidden]);
            }
            let conv = if mlx_shaped {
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
        match c.routed {
            None => {
                put(n("mlp.gate_proj.weight"), vec![c.inter, c.hidden]);
                put(n("mlp.up_proj.weight"), vec![c.inter, c.hidden]);
                put(n("mlp.down_proj.weight"), vec![c.hidden, c.inter]);
            }
            Some((experts, shared)) => {
                put(n("mlp.gate.weight"), vec![experts, c.hidden]);
                if mlx_shaped {
                    let e = |leg: &str| n(&format!("mlp.switch_mlp.{leg}.weight"));
                    put(e("gate_proj"), vec![experts, c.inter, c.hidden]);
                    put(e("up_proj"), vec![experts, c.inter, c.hidden]);
                    put(e("down_proj"), vec![experts, c.hidden, c.inter]);
                } else if by_expert {
                    // Expert by expert, as ModelOpt exports them.
                    for i in 0..experts {
                        let e = |leg: &str| n(&format!("mlp.experts.{i}.{leg}.weight"));
                        put(e("gate_proj"), vec![c.inter, c.hidden]);
                        put(e("up_proj"), vec![c.inter, c.hidden]);
                        put(e("down_proj"), vec![c.hidden, c.inter]);
                    }
                } else {
                    // Transformers' fused banks.
                    put(
                        n("mlp.experts.gate_up_proj"),
                        vec![experts, 2 * c.inter, c.hidden],
                    );
                    put(n("mlp.experts.down_proj"), vec![experts, c.hidden, c.inter]);
                }
                let e = |leg: &str| n(&format!("mlp.shared_expert.{leg}.weight"));
                put(e("gate_proj"), vec![shared, c.hidden]);
                put(e("up_proj"), vec![shared, c.hidden]);
                put(e("down_proj"), vec![c.hidden, shared]);
                put(n("mlp.shared_expert_gate.weight"), vec![1, c.hidden]);
            }
        }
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
    if let Some(d) = c.dflash {
        // As z-lab ships it, merged in: one fused `fc` over the taps.
        let h = c.hidden;
        put("aux.hidden_norm.weight".to_string(), vec![h]);
        put("aux.fc.weight".to_string(), vec![h, d.taps * h]);
        put("aux.norm.weight".to_string(), vec![h]);
        for l in 0..d.blocks {
            let n = |leaf: &str| format!("aux.layers.{l}.{leaf}");
            put(n("input_layernorm.weight"), vec![h]);
            put(
                n("self_attn.q_proj.weight"),
                vec![d.q_heads * d.head_dim, h],
            );
            put(
                n("self_attn.k_proj.weight"),
                vec![d.kv_heads * d.head_dim, h],
            );
            put(
                n("self_attn.v_proj.weight"),
                vec![d.kv_heads * d.head_dim, h],
            );
            put(
                n("self_attn.o_proj.weight"),
                vec![h, d.q_heads * d.head_dim],
            );
            put(n("self_attn.q_norm.weight"), vec![d.head_dim]);
            put(n("self_attn.k_norm.weight"), vec![d.head_dim]);
            put(n("post_attention_layernorm.weight"), vec![h]);
            put(n("mlp.gate_proj.weight"), vec![d.inter, h]);
            put(n("mlp.up_proj.weight"), vec![d.inter, h]);
            put(n("mlp.down_proj.weight"), vec![h, d.inter]);
            if let Some((taps, group)) = d.conv {
                for which in ["attention_conv", "mlp_conv"] {
                    put(n(&format!("{which}.base_kernel")), vec![2 * taps, h]);
                    put(
                        n(&format!("{which}.kernel_projection.weight")),
                        vec![2 * taps * (h / group), h],
                    );
                }
            }
        }
        match d.readout {
            None => {}
            Some((Readout::Selector, rank)) => {
                let p = |leaf: &str| format!("aux.candidate_selector.{leaf}");
                put(p("hidden_projection.weight"), vec![rank, h]);
                put(p("predecessor_codebook"), vec![c.vocab, rank]);
                put(p("successor_codebook"), vec![c.vocab, rank]);
            }
            Some((Readout::Markov, rank)) => {
                put(
                    "aux.markov_head.markov_w1.weight".to_string(),
                    vec![c.vocab, rank],
                );
                put(
                    "aux.markov_head.markov_w2.weight".to_string(),
                    vec![c.vocab, rank],
                );
            }
        }
    }
    tensors.extend(f32s.into_iter().map(|(n, s)| (n, s, "F32")));
    if modelopt {
        tensors = modelopt_quantized(tensors);
    }
    if matches!(layout, Layout::MlxU4 | Layout::NextMlxU4) {
        tensors = mlx_quantized(tensors);
    }
    if layout == Layout::NextFp8 {
        tensors = block_fp8(tensors, "model.layers.");
    }
    if layout == Layout::HfFp8 {
        tensors = block_fp8(tensors, "model.language_model.layers.");
    }
    edit(&mut tensors);
    sparse_safetensors(&dir.join("model.safetensors"), tensors)
}

/// `tensors` as mlx-community's 4-bit recipe stores them: each matrix of the
/// trunk and its head (not a norm, not a convolution) affine codes in groups
/// of 64, 8-bit for the router and the shared expert's gate, 4-bit else.
fn mlx_quantized(tensors: Vec<Held>) -> Vec<Held> {
    let mut out = Vec::new();
    for (name, shape, dtype) in tensors {
        let matrix = name.ends_with(".weight")
            && shape.len() >= 2
            && !name.contains("norm")
            && !name.contains("conv1d")
            && !name.starts_with("vision_tower.")
            // A draft head merged in, as its maker ships it: bf16.
            && !name.starts_with("aux.");
        if !matrix {
            out.push((name, shape, dtype));
            continue;
        }
        let bits =
            if name.ends_with("mlp.gate.weight") || name.ends_with("shared_expert_gate.weight") {
                8
            } else {
                4
            };
        let stem = name
            .strip_suffix(".weight")
            .expect("a matrix is named `.weight`")
            .to_string();
        let (lead, cols) = shape.split_at(shape.len() - 1);
        let words: Vec<u64> = lead.iter().copied().chain([cols[0] * bits / 32]).collect();
        let groups: Vec<u64> = lead.iter().copied().chain([cols[0] / 64]).collect();
        out.push((name, words, "U32"));
        out.push((format!("{stem}.scales"), groups.clone(), "BF16"));
        out.push((format!("{stem}.biases"), groups, "BF16"));
    }
    out
}

/// `tensors` as NVIDIA ModelOpt's NVFP4 recipe stores them: each expert, the
/// shared expert and the head NVFP4 (`.weight` e2m1 pairs, `.weight_scale`
/// e4m3 a 16, scalar `.weight_scale_2` and `.input_scale`); each attention
/// and recurrence projection FP8 (e4m3 under a scalar `.weight_scale`, and
/// `.input_scale`); the rest as they were.
/// The release's block FP8, as Qwen's FP8 releases store it: each
/// projection of the trunk (its tensors under `prefix`) e4m3 beside an f32
/// `.weight_scale_inv` factor a 128-square block.
fn block_fp8(tensors: Vec<Held>, prefix: &str) -> Vec<Held> {
    const FP8: [&str; 11] = [
        "self_attn.q_proj.weight",
        "self_attn.k_proj.weight",
        "self_attn.v_proj.weight",
        "self_attn.o_proj.weight",
        "linear_attn.in_proj_qkvz.weight",
        "linear_attn.in_proj_qkv.weight",
        "linear_attn.in_proj_z.weight",
        "linear_attn.out_proj.weight",
        ".gate_proj.weight",
        ".up_proj.weight",
        ".down_proj.weight",
    ];
    let mut out = Vec::new();
    for (name, shape, dtype) in tensors {
        if name.starts_with(prefix) && FP8.iter().any(|t| name.ends_with(t)) {
            let blocks = vec![shape[0].div_ceil(128), shape[1].div_ceil(128)];
            out.push((format!("{name}_scale_inv"), blocks, "F32"));
            out.push((name, shape, "F8_E4M3"));
        } else {
            out.push((name, shape, dtype));
        }
    }
    out
}

fn modelopt_quantized(tensors: Vec<Held>) -> Vec<Held> {
    const NVFP4: [&str; 4] = [
        ".gate_proj.weight",
        ".up_proj.weight",
        ".down_proj.weight",
        "lm_head.weight",
    ];
    const FP8: [&str; 7] = [
        "self_attn.q_proj.weight",
        "self_attn.k_proj.weight",
        "self_attn.v_proj.weight",
        "self_attn.o_proj.weight",
        "linear_attn.in_proj_qkv.weight",
        "linear_attn.in_proj_z.weight",
        "linear_attn.out_proj.weight",
    ];
    let mut out = Vec::new();
    for (name, shape, dtype) in tensors {
        let stem = name.strip_suffix(".weight").unwrap_or(&name).to_string();
        // The trunk's MLPs, routed or dense, and the head.
        let mlp = name.starts_with("model.language_model.layers.") && name.contains(".mlp.");
        if (mlp || name == "lm_head.weight") && NVFP4.iter().any(|t| name.ends_with(t)) {
            let (rows, cols) = (shape[0], shape[1]);
            out.push((name, vec![rows, cols / 2], "U8"));
            out.push((
                format!("{stem}.weight_scale"),
                vec![rows, cols / 16],
                "F8_E4M3",
            ));
            out.push((format!("{stem}.weight_scale_2"), vec![], "F32"));
            out.push((format!("{stem}.input_scale"), vec![], "F32"));
        } else if FP8.iter().any(|t| name.ends_with(t)) {
            out.push((name, shape, "F8_E4M3"));
            out.push((format!("{stem}.weight_scale"), vec![], "F32"));
            out.push((format!("{stem}.input_scale"), vec![], "F32"));
        } else {
            out.push((name, shape, dtype));
        }
    }
    out
}

/// A safetensors file of `tensors`, each zero: its header written and its
/// data left a hole, so a model's checkpoint at full size costs its header.
pub fn sparse_safetensors(path: &Path, mut tensors: Vec<Held>) -> ztensor::Source {
    tensors.sort_by(|a, b| a.0.cmp(&b.0));
    let mut header = serde_json::Map::new();
    let mut at = 0u64;
    for (name, shape, dtype) in &tensors {
        let width = match *dtype {
            "I64" => 8,
            "F32" | "U32" => 4,
            "U8" | "F8_E4M3" | "I8" | "F8_E8M0" => 1,
            _ => 2,
        };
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
