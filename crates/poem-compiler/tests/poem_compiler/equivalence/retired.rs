//! The older deployments whose package is gone, by what it made of them.
//!
//! A family's program is held to its older package by the gate
//! ([`super::gate`]): the same graph, the same reading of a checkpoint. When
//! the package is deleted its side of the gate stays, as pins
//! (`pins/retired/<package>.json`): the knobs each deployment stated, the
//! digest of its graph, the stills it read, and the digest of the contract it
//! made of each checkpoint the tests spell. [`Older`] is one such deployment,
//! read from its package while the catalog has it and from its pins after, so
//! a family's tests say the same thing before and after.
//!
//! `PIE_RETIRE=record` writes the pins of every deployment a test gates, from
//! its package, and reads a deleted package's as they stand; `PIE_RETIRE=pins`
//! reads them where the package is still there, to see the tests answer alike
//! before it goes.

use std::collections::{BTreeMap, BTreeSet};
use std::io::Write;
use std::path::PathBuf;
use std::sync::{LazyLock, Mutex};

use checkpoint::contract::ModelContract;
use poem::star::{Deploy, Knobs};
use poem::{Platform, Precision};
use poem_compiler::catalog::{Deployment, one_rank};
use serde_json::{Value, json};

use super::diffusion::Tensors;

/// An older deployment, from its package or from the pins it left.
pub struct Older {
    pub name: String,
    pub model: Model,
    pub deploy: Deploy,
    package: String,
    held: Held,
}

/// The model an older deployment serves.
pub struct Model {
    pub id: String,
}

enum Held {
    Package(&'static Deployment),
    Pins(Value),
}

/// The stills an older deployment reads: its front end's numbers, its
/// markers, and the frame it gives each size asked of it (`None`, a size it
/// refuses).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Stills {
    pub patch: u32,
    pub block: u32,
    pub mrope: bool,
    pub markers: [String; 3],
    pub frames: Vec<Option<(u32, u32)>>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    /// The package where it is there, the pins where it is not.
    Serve,
    /// As [`Mode::Serve`], writing what the packages there answer: a
    /// deleted package's pins are read, never written again.
    Record,
    Pins,
}

fn mode() -> Mode {
    match std::env::var("PIE_RETIRE").as_deref() {
        Err(_) => Mode::Serve,
        Ok("record") => Mode::Record,
        Ok("pins") => Mode::Pins,
        Ok(other) => panic!("PIE_RETIRE={other:?} is neither `record` nor `pins`"),
    }
}

fn dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/poem_compiler/pins/retired")
}

/// Every package's pins, by package and then by deployment.
type Pins = BTreeMap<String, BTreeMap<String, Value>>;

fn read() -> Pins {
    let Ok(files) = std::fs::read_dir(dir()) else {
        return Pins::new();
    };
    files
        .map(|file| file.expect("a file of pins").path())
        .map(|path| {
            let text = std::fs::read_to_string(&path).expect("the pins are read");
            let pins = serde_json::from_str(&text)
                .unwrap_or_else(|e| panic!("{} does not parse: {e}", path.display()));
            let package = path
                .file_stem()
                .expect("a package's pins")
                .to_string_lossy();
            (package.into_owned(), pins)
        })
        .collect()
}

static PINS: LazyLock<Pins> = LazyLock::new(read);
static RECORDED: LazyLock<Mutex<Pins>> = LazyLock::new(|| Mutex::new(read()));

impl Older {
    fn of(d: &'static Deployment) -> Option<Older> {
        Some(Older {
            name: d.name.clone(),
            model: Model {
                id: d.model.id.clone(),
            },
            deploy: d.deploy.clone(),
            package: d.package()?.name().to_string(),
            held: Held::Package(d),
        })
    }

    fn pinned(package: &str, name: &str, pin: &Value) -> Older {
        let text = |key: &str| {
            pin[key]
                .as_str()
                .unwrap_or_else(|| panic!("`{name}`: {key}"))
        };
        let texts = |key: &str| -> Vec<String> {
            let held = pin[key]
                .as_array()
                .unwrap_or_else(|| panic!("`{name}`: {key}"));
            held.iter()
                .map(|v| v.as_str().expect("a word").to_string())
                .collect()
        };
        let kv = poem::star::dtype_of(text("kv")).expect("a pinned kv dtype");
        let weights: Vec<Precision> = texts("weights").iter().map(|w| precision(w)).collect();
        Older {
            name: name.to_string(),
            model: Model {
                id: text("model").to_string(),
            },
            deploy: Deploy {
                parts: texts("parts"),
                drafter: pin["drafter"].as_str().map(str::to_string),
                yarn: pin["yarn"].as_u64().map(|y| y as u32),
                weights,
                ..one_rank(kv, kv)
            },
            package: package.to_string(),
            held: Held::Pins(pin.clone()),
        }
    }

    /// The package it was a deployment of.
    pub fn package(&self) -> &str {
        &self.package
    }

    fn pins(&self) -> &Value {
        match &self.held {
            Held::Pins(pin) => pin,
            Held::Package(_) => unreachable!("`{}` is read from its package", self.name),
        }
    }

    /// Writes `facts` among the deployment's pins, each alike wherever it is
    /// recorded twice.
    fn record(&self, facts: impl FnOnce() -> Vec<(String, Value)>) {
        if mode() != Mode::Record {
            return;
        }
        let d = &self.deploy;
        assert!(
            (d.tp, d.ep, d.layers, d.experts) == (1, 1, None, None) && d.tap.is_none(),
            "`{}`: pins state no rank count, tap or cut",
            self.name
        );
        let stated = [
            ("model", json!(self.model.id)),
            ("kv", json!(word(Precision::of(d.kv)))),
            (
                "weights",
                json!(d.weights.iter().map(|w| word(*w)).collect::<Vec<_>>()),
            ),
            ("parts", json!(d.parts)),
            ("drafter", json!(d.drafter)),
            ("yarn", json!(d.yarn)),
        ]
        .map(|(key, value)| (key.to_string(), value));
        let facts = facts();
        let mut all = RECORDED.lock().expect("the recorded pins are poisoned");
        let family = all.entry(self.package.clone()).or_default();
        let pin = family.entry(self.name.clone()).or_insert_with(|| json!({}));
        for (key, value) in stated.into_iter().chain(facts) {
            let (at, key) = match key.split_once('/') {
                Some((group, key)) => (&mut pin[group], key.to_string()),
                None => (&mut *pin, key),
            };
            if at.is_null() {
                *at = json!({});
            }
            let was = at.get(&key).cloned();
            assert!(
                was.is_none() || was.as_ref() == Some(&value),
                "`{}`: `{key}` is pinned as {was:?} and now is {value}",
                self.name
            );
            at[key] = value;
        }
        let mut text = String::from("{\n");
        for (at, (name, pin)) in family.iter().enumerate() {
            let end = if at + 1 == family.len() { "\n" } else { ",\n" };
            text += &format!("{}: {pin}{end}", json!(name));
        }
        std::fs::create_dir_all(dir()).expect("the pins' directory is made");
        std::fs::write(dir().join(format!("{}.json", self.package)), text + "}\n")
            .expect("the pins are written");
    }

    /// Whether the deployment's load of `src` is planned, from its contract:
    /// planned while the package is here, and pinned as `planned` or the
    /// refusal, which is read after it. A checkpoint no pin was taken of
    /// panics.
    pub fn loads(&self, src: &ztensor::Source) -> Result<(), String> {
        let held = spelled(src);
        let planned = match &self.held {
            Held::Pins(pin) => {
                let was = pin["loads"][&held]
                    .as_str()
                    .unwrap_or_else(|| panic!("`{}`: no load of `{held}` is pinned", self.name));
                return if was == PLANNED {
                    Ok(())
                } else {
                    Err(was.to_string())
                };
            }
            Held::Package(d) => super::loads(d, src).map(drop),
        };
        self.record(|| {
            let was = planned
                .as_ref()
                .map_or_else(Clone::clone, |()| PLANNED.into());
            vec![(format!("loads/{held}"), json!(was))]
        });
        planned
    }

    /// The reads the older package asks of a checkpoint (`read`, named
    /// `what`): read while the package is here, and pinned by their count
    /// and digest, which are read after it.
    pub fn reads(&self, what: &str, read: impl FnOnce() -> Vec<String>) -> Reads {
        if let Held::Pins(pin) = &self.held {
            let held = &pin["reads"][what];
            let count = (held["count"].as_u64())
                .unwrap_or_else(|| panic!("`{}`: no reads of {what} are pinned", self.name));
            let digest = held["digest"].as_str().expect("a pinned digest");
            return Reads {
                count: count as usize,
                digest: digest.to_string(),
            };
        }
        let reads = Reads::of(&read());
        self.record(|| {
            let held = json!({"count": reads.count, "digest": reads.digest});
            vec![(format!("reads/{what}"), held)]
        });
        reads
    }

    /// The knobs the deployment stated, each weight's activations'
    /// quantization beside its dtype.
    pub fn knobs(&self) -> Result<Knobs, String> {
        match &self.held {
            Held::Package(d) => {
                let knobs = super::knobs(d)?;
                self.record(|| vec![("precisions".into(), folded(&knobs.precisions))]);
                Ok(knobs)
            }
            Held::Pins(pin) => {
                let mut parts: BTreeSet<String> = self.deploy.parts.iter().cloned().collect();
                parts.extend(self.deploy.drafter.clone());
                let weights = self.deploy.weights.first();
                Ok(Knobs {
                    kv: Some(self.deploy.kv),
                    compute: weights.and_then(|stated| poem::compute_dtype(stated.dtype)),
                    precisions: unfolded(&pin["precisions"]),
                    parts: Some(parts),
                    yarn: self.deploy.yarn,
                    ..Knobs::default()
                })
            }
        }
    }

    /// The stills the deployment reads, framed at each of `sizes`.
    pub fn stills(&self, sizes: &[(u32, u32)]) -> Result<Option<Stills>, String> {
        let d = match &self.held {
            Held::Package(d) => *d,
            Held::Pins(pin) => {
                let Some(held) = pin["stills"].as_object() else {
                    assert!(
                        pin.get("stills").is_some(),
                        "`{}`: no stills pinned",
                        self.name
                    );
                    return Ok(None);
                };
                let number = |key: &str| held[key].as_u64().expect("a number") as u32;
                let frames: Vec<Option<(u32, u32)>> =
                    serde_json::from_value(held["frames"].clone()).expect("the pinned frames");
                assert_eq!(
                    frames.len(),
                    sizes.len(),
                    "`{}`: the sizes framed",
                    self.name
                );
                return Ok(Some(Stills {
                    patch: number("patch"),
                    block: number("block"),
                    mrope: held["mrope"].as_bool().expect("a flag"),
                    markers: serde_json::from_value(held["markers"].clone()).expect("the markers"),
                    frames,
                }));
            }
        };
        let package = d.package().expect("an older deployment's package");
        let markers = package
            .markers(&d.model.id, &d.deploy)
            .map_err(|e| format!("the deployment's markers: {e:#}"))?;
        let stills = package
            .image(&d.model.id, &d.deploy)
            .map_err(|e| format!("the deployment's image: {e:#}"))?
            .map(|image| Stills {
                patch: image.patch,
                block: image.block,
                mrope: image.mrope,
                markers: markers.unwrap_or_default(),
                frames: sizes
                    .iter()
                    .map(|&(h, w)| package.frame(&d.model.id, &d.deploy, h, w, "still").ok())
                    .collect(),
            });
        self.record(|| {
            let held = stills.as_ref().map(|s| {
                json!({
                    "patch": s.patch, "block": s.block, "mrope": s.mrope,
                    "markers": s.markers, "frames": s.frames,
                })
            });
            vec![("stills".into(), json!(held))]
        });
        Ok(stills)
    }

    /// The lanes `new` traces, every one as the deployment's, or the first
    /// difference: against the graph's digest alone, only that there is one.
    pub fn same_graph(&self, new: &poem::Trace, entry: &str) -> Result<usize, String> {
        let name = &self.name;
        let d = match &self.held {
            Held::Package(d) => *d,
            Held::Pins(pin) => {
                let was = pin["graph"].as_str().expect("a pinned graph");
                let is = graph(new);
                if was != is {
                    return Err(format!(
                        "`{entry}` against `{name}`: the graph is {is}, and the older one's {was}"
                    ));
                }
                return poem::star::same_lanes(new, new)
                    .map_err(|e| format!("`{entry}` against `{name}`: {e}"));
            }
        };
        let old = d
            .package()
            .expect("an older deployment's package")
            .trace(&d.model.id, &d.deploy, &d.name, Platform::Cuda)
            .map_err(|e| format!("`{name}` does not trace: {e:#}"))?;
        self.record(|| vec![("graph".into(), json!(graph(&old)))]);
        let lanes = poem::star::same_lanes(&old, new)
            .map_err(|e| format!("`{entry}` against `{name}`: {e}"))?;
        if let Some(how) = poem_ir::canon::difference(&old, new) {
            return Err(format!(
                "`{entry}` against `{name}`: the lanes hash alike, the graphs do not: {how}"
            ));
        }
        Ok(lanes)
    }

    /// Whether the deployment reads `src` into the contract `is` gives, the
    /// program's own; the first difference, where it does not. A checkpoint
    /// no pin was taken of panics: no test may pass for want of one.
    pub fn same_contract(
        &self,
        src: &ztensor::Source,
        entry: &str,
        is: impl FnOnce() -> Result<ModelContract, String>,
    ) -> Result<ModelContract, String> {
        let name = &self.name;
        let refused = |why: &str| format!("`{name}` does not import the checkpoint: {why}");
        let d = match &self.held {
            Held::Package(d) => *d,
            Held::Pins(_) => {
                let is = is()?;
                let held = spelled(src);
                let was = self.pins()["contracts"][&held]
                    .as_str()
                    .unwrap_or_else(|| panic!("`{name}`: no contract of `{held}` is pinned"));
                if was == REFUSED {
                    return Err(refused("as its package did"));
                }
                let digest = contract(&is);
                if was != digest {
                    return Err(format!(
                        "`{entry}` reads the checkpoint otherwise than `{name}`: its contract \
                         is {digest}, and the older one's {was}"
                    ));
                }
                return Ok(is);
            }
        };
        // Each imported as it stands, but for the deployments a plain import
        // cannot read ([`JOINED`]).
        let package = d.package().expect("an older deployment's package");
        let was = package
            .import(&d.model.id, &d.deploy, src, Platform::Cuda)
            .or_else(|first| {
                if !reads_joined(name) {
                    return Err(first);
                }
                let joins = joined(d.lowering(Platform::Cuda));
                package.import_lowered(&d.model.id, &d.deploy, src, Platform::Cuda, &joins)
            });
        self.record(|| {
            let digest = was.as_ref().map_or(REFUSED.to_string(), contract);
            vec![(format!("contracts/{}", spelled(src)), json!(digest))]
        });
        let was = was.map_err(|e| refused(&e.to_string()))?;
        let is = is()?;
        match super::contract_difference(&was, &is) {
            Some(how) => Err(format!(
                "`{entry}` reads the checkpoint otherwise than `{name}`: {how}"
            )),
            None => Ok(is),
        }
    }
}

/// What a checkpoint the older package refused is pinned as.
const REFUSED: &str = "refused";

/// What a load the older package planned is pinned as.
const PLANNED: &str = "planned";

/// The older deployments whose checkpoint a plain import cannot read on one
/// side or the other: a reader takes one plane (a bank of MXFP4 or NVFP4
/// experts, gate and up stored together) apart into a join's legs, and reads
/// only under that join. They are imported again with the joins the compiler
/// makes of their own trace, as a load imports them. Every other deployment's
/// refusal stands as it was first given. Tiling and cuts lay the planes out
/// otherwise, and the contract read is not theirs to change.
const JOINED: [&str; 12] = [
    "gptoss-120b-bf16-mxfp4-kv-bf16",
    "gptoss-120b-bf16-mxfp4-kv-e4m3",
    "gptoss-120b-mini-e64-bf16-mxfp4-kv-bf16",
    "gptoss-20b-bf16-mxfp4-kv-bf16",
    "gptoss-20b-bf16-mxfp4-kv-e4m3",
    "gptoss-20b-mini-bf16-mxfp4-kv-bf16",
    "muse-spark-open-bf16-nvfp4-kv-bf16",
    "muse-spark-open-bf16-nvfp4a4-kv-bf16",
    "muse-spark-open-bf16-nvfp4a4-kv-e4m3",
    "muse-spark-open-mini-l8-bf16-nvfp4-kv-bf16",
    "muse-spark-open-mini-l8-bf16-nvfp4a4-kv-bf16",
    "muse-spark-open-mini-l8-bf16-nvfp4a4-kv-e4m3",
];

/// Whether `deployment` is read only under its trace's joins.
pub fn reads_joined(deployment: &str) -> bool {
    JOINED.contains(&deployment)
}

/// A lowering's joins and no more of it.
pub fn joined(lowering: poem::Lowering) -> poem::Lowering {
    poem::Lowering {
        joins: lowering.joins,
        ..Default::default()
    }
}

/// The older deployment `name`.
pub fn older(name: &str) -> Result<Older, String> {
    let live = || {
        poem_compiler::catalog::repository()
            .deployment(name)
            .and_then(Older::of)
    };
    let pinned = || {
        PINS.iter()
            .find_map(|(package, pins)| pins.get(name).map(|pin| Older::pinned(package, name, pin)))
    };
    let found = match mode() {
        Mode::Serve | Mode::Record => live().or_else(pinned),
        Mode::Pins => pinned(),
    };
    found.ok_or_else(|| format!("the catalog serves no `{name}`"))
}

/// Every older deployment of `package`.
pub fn older_of(package: &str) -> Vec<Older> {
    let live = || -> Vec<Older> {
        poem_compiler::catalog::repository()
            .deployments()
            .filter(|d| d.package().is_some_and(|p| p.name() == package))
            .filter_map(Older::of)
            .collect()
    };
    let pinned = || -> Vec<Older> {
        PINS.get(package).map_or(Vec::new(), |pins| {
            pins.iter()
                .map(|(name, pin)| Older::pinned(package, name, pin))
                .collect()
        })
    };
    match mode() {
        Mode::Serve | Mode::Record => Some(live())
            .filter(|l| !l.is_empty())
            .unwrap_or_else(pinned),
        Mode::Pins => pinned(),
    }
}

/// A list of reads, as it is pinned: how many, and their digest in order.
#[derive(Debug, PartialEq, Eq)]
pub struct Reads {
    pub count: usize,
    pub digest: String,
}

impl Reads {
    pub fn of(reads: &[String]) -> Reads {
        let mut hasher = blake3::Hasher::new();
        for read in reads {
            hasher.update(read.as_bytes());
            hasher.update(b"\n");
        }
        Reads {
            count: reads.len(),
            digest: hex(hasher.finalize()),
        }
    }
}

fn hex(hash: blake3::Hash) -> String {
    hash.to_hex()[..16].to_string()
}

fn graph(trace: &poem::Trace) -> String {
    hex(blake3::hash(poem_ir::canon::normal(trace).as_bytes()))
}

/// `value` with each list of named things by name, the order they are listed
/// in being nothing [`super::contract_difference`] tells apart.
fn by_name(value: &mut Value) {
    match value {
        Value::Array(held) => {
            held.iter_mut().for_each(by_name);
            if super::named(held) {
                held.sort_by_cached_key(|v| v["name"].as_str().map(str::to_string));
            }
        }
        Value::Object(held) => held.values_mut().for_each(by_name),
        _ => {}
    }
}

fn contract(contract: &ModelContract) -> String {
    let mut value = serde_json::to_value(contract).expect("a contract serializes");
    by_name(&mut value);
    let mut hasher = blake3::Hasher::new();
    serde_json::to_writer(&mut hasher, &value).expect("a contract is hashed");
    hex(hasher.finalize())
}

/// A checkpoint as an import tells it from another: each tensor's name,
/// shape and encoding, whatever file holds it.
fn spelled(src: &ztensor::Source) -> String {
    let held = checkpoint::file::zt::describe(src).expect("the checkpoint is described");
    let mut tensors: Vec<String> = held
        .tensors
        .iter()
        .map(|t| format!("{} {:?} {:?}\n", t.name, t.shape, t.encoding))
        .collect();
    tensors.sort_unstable();
    let mut hasher = blake3::Hasher::new();
    for tensor in tensors {
        hasher
            .write_all(tensor.as_bytes())
            .expect("a name is hashed");
    }
    hex(hasher.finalize())
}

fn word(precision: Precision) -> String {
    let spelled = poem::star::precision_word(precision);
    assert_eq!(
        poem::star::precision_of(&spelled),
        Some(precision),
        "a precision reads back as it is spelled"
    );
    spelled
}

fn precision(word: &str) -> Precision {
    poem::star::precision_of(word).unwrap_or_else(|| panic!("no precision is spelled `{word}`"))
}

/// The tensors of the release `deployment` serves, as the list taken of them
/// (`pins/releases/<deployment>.json`) holds them, whose `from` says what it
/// was taken of: the release's own headers, or, for a release that is not
/// public and a miniature that has none, the older package's trace. `spelled`
/// spells them from that trace; `PIE_RETIRE=record` writes a list so where
/// there is none, and never over one.
pub fn listed(deployment: &str, spelled: impl FnOnce() -> Tensors) -> Tensors {
    static LIST: Mutex<()> = Mutex::new(());
    let _one = LIST.lock().expect("the releases' lock is poisoned");
    let file = dir().with_file_name("releases");
    let file = file.join(format!("{deployment}.json"));
    if !file.exists() {
        let tensors = spelled();
        if mode() == Mode::Record {
            let words = (tensors.0.iter())
                .map(|(name, shape, dtype)| {
                    let shape: Vec<String> = shape.iter().map(u64::to_string).collect();
                    (name.clone(), format!("{dtype} {}", shape.join(",")))
                })
                .collect();
            let held = by_runs(&words);
            let lines: Vec<String> = (held.as_object().expect("words").iter())
                .map(|(word, names)| format!("{}: {names}", json!(word)))
                .collect();
            let from = "the older package's trace, its names spelled by hand";
            let text = format!(
                "{{\"from\": {},\n\"tensors\": {{\n{}\n}}}}\n",
                json!(from),
                lines.join(",\n")
            );
            std::fs::create_dir_all(file.parent().expect("a directory"))
                .and_then(|()| std::fs::write(&file, text))
                .expect("the release's list is written");
        }
        return tensors;
    }
    release(deployment)
}

/// The tensors `pins/releases/<name>.json` lists.
pub fn release(name: &str) -> Tensors {
    let file = dir()
        .with_file_name("releases")
        .join(format!("{name}.json"));
    let text = std::fs::read_to_string(&file).expect("the release's list is read");
    let list: Value = serde_json::from_str(&text)
        .unwrap_or_else(|e| panic!("{} does not parse: {e}", file.display()));
    let mut tensors = Tensors::default();
    for (name, word) in named(&list["tensors"]) {
        let (dtype, shape) = word.split_once(' ').expect("a dtype and a shape");
        let dtype = *(["BF16", "F16", "F32", "I64", "U8", "U32", "F8_E4M3"].iter())
            .find(|d| **d == dtype)
            .unwrap_or_else(|| panic!("`{name}` is stored as {dtype}"));
        let shape: Vec<u64> = (shape.split(',').filter(|n| !n.is_empty()))
            .map(|n| n.parse().expect("an extent"))
            .collect();
        tensors.put_as(name, &shape, dtype);
    }
    tensors
}

/// `name` with each of its numbers taken out, and the numbers.
fn numbered(name: &str) -> (String, Vec<u32>) {
    let (mut shape, mut numbers) = (String::new(), Vec::new());
    for (at, part) in name.split('.').enumerate() {
        if at > 0 {
            shape.push('.');
        }
        match part.parse::<u32>() {
            Ok(n) if n.to_string() == part => {
                shape.push('#');
                numbers.push(n);
            }
            _ => shape.push_str(part),
        }
    }
    (shape, numbers)
}

/// Each weight's precision, a run of layers that states one name alike
/// written once: `{precision: {"layers.#.mlp.up": [["3-61"]]}}`, each list a
/// run of every number the name holds.
fn folded(precisions: &BTreeMap<String, Precision>) -> Value {
    by_runs(&(precisions.iter().map(|(name, p)| (name.clone(), word(*p)))).collect())
}

/// Each name's word, as [`folded`] writes a weight's precision.
fn by_runs(words: &BTreeMap<String, String>) -> Value {
    let mut by_shape: BTreeMap<(String, String), BTreeSet<Vec<u32>>> = BTreeMap::new();
    for (name, word) in words {
        let (shape, numbers) = numbered(name);
        let at = by_shape.entry((word.clone(), shape)).or_default();
        at.insert(numbers);
    }
    let mut out: BTreeMap<String, BTreeMap<String, Vec<Vec<String>>>> = BTreeMap::new();
    for ((word, shape), numbers) in by_shape {
        let mut runs: Vec<Vec<(u32, u32)>> = numbers
            .into_iter()
            .map(|n| n.into_iter().map(|n| (n, n)).collect())
            .collect();
        let width = runs.first().map_or(0, Vec::len);
        for axis in (0..width).rev() {
            runs.sort_by_key(|run| {
                let rest: Vec<_> = (run.iter().enumerate())
                    .filter(|(at, _)| *at != axis)
                    .map(|(_, r)| *r)
                    .collect();
                (rest, run[axis])
            });
            let mut merged: Vec<Vec<(u32, u32)>> = Vec::new();
            for run in runs {
                if let Some(last) = merged.last_mut()
                    && last[axis].1 + 1 == run[axis].0
                    && (0..width).all(|at| at == axis || last[at] == run[at])
                {
                    last[axis].1 = run[axis].1;
                } else {
                    merged.push(run);
                }
            }
            runs = merged;
        }
        runs.sort_unstable();
        let spelled = |(from, to): (u32, u32)| match from == to {
            true => from.to_string(),
            false => format!("{from}-{to}"),
        };
        let runs = runs
            .into_iter()
            .map(|run| run.into_iter().map(spelled).collect())
            .collect();
        out.entry(word).or_default().insert(shape, runs);
    }
    let out = json!(out);
    assert_eq!(&named(&out), words, "the names read back");
    out
}

/// The precisions [`folded`] wrote.
fn unfolded(folded: &Value) -> BTreeMap<String, Precision> {
    (named(folded).into_iter())
        .map(|(name, word)| (name, precision(&word)))
        .collect()
}

/// The word of each name [`by_runs`] wrote.
fn named(folded: &Value) -> BTreeMap<String, String> {
    let held: BTreeMap<String, BTreeMap<String, Vec<Vec<String>>>> =
        serde_json::from_value(folded.clone()).expect("names by their runs");
    let mut out = BTreeMap::new();
    for (word, shapes) in held {
        for (shape, runs) in shapes {
            for run in runs {
                let mut names = vec![String::new()];
                let mut run = run.iter();
                for (at, part) in shape.split('.').enumerate() {
                    let dot = if at > 0 { "." } else { "" };
                    let parts: Vec<String> = match part {
                        "#" => {
                            let run = run.next().expect("a run for each number");
                            let (from, to) = run.split_once('-').unwrap_or((run, run));
                            let number = |n: &str| n.parse::<u32>().expect("a run's end");
                            (number(from)..=number(to)).map(|n| n.to_string()).collect()
                        }
                        part => vec![part.to_string()],
                    };
                    names = names
                        .iter()
                        .flat_map(|name| parts.iter().map(move |p| format!("{name}{dot}{p}")))
                        .collect();
                }
                for name in names {
                    out.insert(name, word.clone());
                }
            }
        }
    }
    out
}

#[test]
fn precisions_written_by_runs_read_back() {
    let (wide, narrow) = (precision("bf16"), precision("nvfp4a4"));
    let mut precisions = BTreeMap::from([("embed".to_string(), wide)]);
    for layer in [0, 1, 2, 5, 6] {
        for expert in 0..4 {
            let held = if layer == 5 && expert == 2 {
                wide
            } else {
                narrow
            };
            precisions.insert(format!("layers.{layer}.experts.{expert}.up"), held);
        }
    }
    let written = folded(&precisions);
    assert_eq!(unfolded(&written), precisions);
    assert_eq!(
        written["nvfp4a4"]["layers.#.experts.#.up"],
        json!([["0-2", "0-3"], ["5", "0-1"], ["5", "3"], ["6", "0-3"]])
    );
}
