//! Catalog language models with random bf16 weights, loaded through the
//! engine and fired as the runtime fires them: the bitwise gates between
//! two builds read what these fires answer.

#![allow(dead_code)]

use std::path::PathBuf;

use backend_xla::{DeviceBoot, Xla};
use engine::Engine;
use engine::fire::{FrameSubmission, Lane, Readout, Step};
use engine::load::{Budgets, Checkpoint, LoadRequest, Loaded, Residency};
use poem::{Platform, Request};

use crate::common_dit::contract_for;

pub const PAGE: u32 = 16;
pub const SLOTS: u32 = 4;

/// Load budgets the speed probe sets for the loads it makes.
static KNOBS: std::sync::Mutex<Vec<(String, u32)>> = std::sync::Mutex::new(Vec::new());

/// Sets load budget `name` (`SLOTS`, `LANES`, `TOKENS`) for later loads.
pub fn set_knob(name: &str, v: u32) {
    let mut knobs = KNOBS.lock().expect("the knobs");
    knobs.retain(|(n, _)| n != name);
    knobs.push((name.to_string(), v));
}

/// Drops what [`set_knob`] set `name` to.
pub fn clear_knob(name: &str) {
    KNOBS.lock().expect("the knobs").retain(|(n, _)| n != name);
}

/// What [`set_knob`] set `name` to, if anything.
pub fn set_knob_of(name: &str) -> Option<u32> {
    KNOBS
        .lock()
        .expect("the knobs")
        .iter()
        .find(|(n, _)| n == name)
        .map(|&(_, v)| v)
}

/// A load budget: what [`set_knob`] set, else `PIE_XLA_TEST_<name>`, else
/// `default`.
fn knob(name: &str, default: u32) -> u32 {
    let set = KNOBS
        .lock()
        .expect("the knobs")
        .iter()
        .find(|(n, _)| n == name)
        .map(|&(_, v)| v);
    set.or_else(|| {
        std::env::var(format!("PIE_XLA_TEST_{name}"))
            .ok()
            .and_then(|v| v.parse().ok())
    })
    .unwrap_or(default)
}

/// Working sets a load seats.
pub fn slots() -> u32 {
    knob("SLOTS", SLOTS)
}

fn fnv(name: &str) -> u64 {
    name.bytes().fold(0xcbf2_9ce4_8422_2325, |hash, byte| {
        (hash ^ u64::from(byte)).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

/// A checkpoint of `trace`'s own planes seeded by name and `seed`: norms
/// near one, the rest small (backend-metal's fixture writer).
pub fn write_checkpoint(path: &std::path::Path, trace: &poem_ir::Trace, seed: u64) {
    let mut writer = ztensor::Writer::create(path).expect("the fixture writes");
    let mut planes: Vec<_> = trace.params.iter().collect();
    // A packed plane (gpt-oss's MXFP4 experts) is stored as the bf16 it is
    // quantized from, at the shape it has before the load packs it, and its
    // scales are the load's own (backend-cuda `golden_logits::seeded_planes`).
    let packed = |dtype: poem::Dtype| {
        !matches!(
            dtype,
            poem::Dtype::Bf16 | poem::Dtype::F32 | poem::Dtype::I64 | poem::Dtype::I32
        )
    };
    let made: std::collections::BTreeSet<String> = planes
        .iter()
        .filter(|param| packed(param.dtype))
        .flat_map(|param| {
            [
                poem::scales_name(&param.name),
                poem::biases_name(&param.name),
                poem::global_scales_name(&param.name),
            ]
        })
        .collect();
    planes.retain(|param| !made.contains(&param.name));
    planes.sort_by(|a, b| a.name.cmp(&b.name));
    for param in planes {
        let shape = poem::Weight::of_plane(param).shape;
        let count = shape.iter().product::<u64>() as usize;
        let norm = crate::norm_plane::is_norm_plane(&param.name);
        let mut state = fnv(&param.name) ^ seed;
        let mut next = || {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            state >> 33
        };
        let unit = |bits: u64| (bits as f32 / (1u64 << 31) as f32) - 0.5;
        let value = |bits: u64| {
            if norm {
                1.0 + 0.05 * unit(bits)
            } else {
                0.08 * unit(bits)
            }
        };
        let (leaf, bytes): (ztensor::Leaf, Vec<u8>) = match param.dtype {
            poem::Dtype::Bf16 => (
                ztensor::Leaf::BF16,
                (0..count)
                    .flat_map(|_| ((value(next()).to_bits() >> 16) as u16).to_le_bytes())
                    .collect(),
            ),
            poem::Dtype::F32 => (
                ztensor::Leaf::F32,
                (0..count)
                    .flat_map(|_| value(next()).to_le_bytes())
                    .collect(),
            ),
            other if packed(other) => (
                ztensor::Leaf::BF16,
                (0..count)
                    .flat_map(|_| ((value(next()).to_bits() >> 16) as u16).to_le_bytes())
                    .collect(),
            ),
            other => panic!(
                "`{}` is {other:?}, not a dtype the fixture seeds",
                param.name
            ),
        };
        writer
            .add(param.name.as_str(), shape, leaf, &bytes)
            .unwrap_or_else(|why| panic!("`{}`: {why}", param.name));
    }
    writer.finish().expect("the fixture finishes");
}

pub struct Model {
    pub engine: Xla,
    pub loaded: Loaded,
    pub facts: poem_ir::Facts,
    pub vocab: u32,
    pub context: u32,
    dir: PathBuf,
}

impl Drop for Model {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

/// Removes the fixtures of loads whose process is gone (`pie-xla-llm-
/// <model>-<pid>-<nanos>` under the temp dir): a killed test runs no drop,
/// and a model's checkpoint is gigabytes (13 GB a GLM-5 next miniature).
fn sweep_fixtures() {
    let Ok(entries) = std::fs::read_dir(std::env::temp_dir()) else {
        return;
    };
    for entry in entries.flatten() {
        let name = entry.file_name();
        let Some(name) = name.to_str() else { continue };
        let Some(rest) = name.strip_prefix("pie-xla-llm-") else {
            continue;
        };
        // `<model>-<pid>-<nanos>`: the pid is the field before the last
        let mut fields = rest.rsplitn(3, '-');
        let (Some(_nanos), Some(pid), Some(_model)) = (fields.next(), fields.next(), fields.next())
        else {
            continue;
        };
        let Ok(pid) = pid.parse::<u32>() else {
            continue;
        };
        if pid != std::process::id() && !std::path::Path::new(&format!("/proc/{pid}")).exists() {
            let _ = std::fs::remove_dir_all(entry.path());
        }
    }
}

impl Model {
    /// Model `name` of the catalog, cut to `layers` where stated, its
    /// weights drawn from `seed`, seated at `context` tokens.
    pub fn load(name: &str, layers: Option<u32>, context: u32, seed: u64) -> Model {
        Model::load_with(name, layers, context, seed, None)
    }

    /// [`Model::load`] with a slot file under `disk` (1 MiB of kv slots).
    pub fn load_with(
        name: &str,
        layers: Option<u32>,
        context: u32,
        seed: u64,
        disk: Option<&std::path::Path>,
    ) -> Model {
        Model::load_full(
            name,
            layers,
            context,
            &|p, t| write_checkpoint(p, t, seed),
            disk,
            false,
            0,
        )
    }

    /// [`Model::load`] told whether its weights are held
    /// (`Residency::weights_held`: held, nothing streams).
    pub fn load_held(name: &str, layers: Option<u32>, context: u32, seed: u64) -> Model {
        Model::load_full(
            name,
            layers,
            context,
            &|p, t| write_checkpoint(p, t, seed),
            None,
            true,
            0,
        )
    }

    /// [`Model::load_held`] with `extra` chunks more in its pool: the pool
    /// a streaming load of the same model takes.
    pub fn load_held_grown(
        name: &str,
        layers: Option<u32>,
        context: u32,
        seed: u64,
        extra: u32,
    ) -> Model {
        Model::load_full(
            name,
            layers,
            context,
            &|p, t| write_checkpoint(p, t, seed),
            None,
            true,
            extra,
        )
    }

    /// The model (cut to `layers` where given), its checkpoint the planes
    /// `write` lays: another backend's seeding, to compare served logits
    /// across backends.
    pub fn load_written(
        name: &str,
        layers: Option<u32>,
        context: u32,
        write: &dyn Fn(&std::path::Path, &poem_ir::Trace),
    ) -> Model {
        Model::load_full(name, layers, context, write, None, false, 0)
    }

    fn load_full(
        name: &str,
        layers: Option<u32>,
        context: u32,
        write: &dyn Fn(&std::path::Path, &poem_ir::Trace),
        disk: Option<&std::path::Path>,
        held: bool,
        extra: u32,
    ) -> Model {
        // A deployment named: its model at its dtypes (gpt-oss's experts in
        // mxfp4 beside bf16 weights); a model named: every plane in bf16.
        let (model_id, base) = match poem_compiler::catalog::deployment(name) {
            Some(d) => (d.model.id.as_str(), d.deploy.clone()),
            None => (
                name,
                poem_compiler::catalog::one_rank(poem::Dtype::Bf16, poem::Dtype::Bf16),
            ),
        };
        let deploy = poem::star::Deploy { layers, ..base };
        // A program held at a mix of precisions no one target is (gpt-oss's
        // MXFP4 experts beside its trunk's): its groups stated after
        // the name's `@`, its cut before it.
        let cut = match (layers, name.split_once('@')) {
            (Some(l), Some((named, groups))) => format!("{named}-l{l}@{groups}"),
            (Some(l), None) => format!("{name}-l{l}"),
            (None, _) => name.to_string(),
        };
        let trace = match poem_compiler::testing::mixed(&cut) {
            Some(mixed) => mixed.trace(Platform::Xla),
            None => poem_compiler::catalog::traced(model_id, &deploy, name, Platform::Xla)
                .unwrap_or_else(|why| panic!("`{name}` traces: {}", why.0)),
        };
        sweep_fixtures();
        let dir = std::env::temp_dir().join(format!(
            "pie-xla-llm-{name}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos())
        ));
        std::fs::create_dir_all(&dir).expect("a scratch directory");
        let path = dir.join("weights.zt");
        // A deployment serving a plane in another form than its floats
        // (gpt-oss's MXFP4 experts) loads from a serving artifact alone: its
        // artifact is imported from the seeded floats, by the plan's own
        // names (backend-cuda `golden_logits::fixture_as`).
        let encoded = trace.params.iter().any(|param| {
            true && !matches!(
                param.dtype,
                poem::Dtype::Bf16 | poem::Dtype::F32 | poem::Dtype::I64 | poem::Dtype::I32
            )
        });
        if encoded {
            let floats = dir.join("floats.zt");
            write(&floats, &trace);
            let source = ztensor::Source::open(&floats).expect("the seeded floats open");
            let contract = poem::import::own_contract(&source, &trace.params, 1, Platform::Xla)
                .expect("the seeded floats are read by the plan's own names");
            drop(source);
            checkpoint::testkit::artifact::import(
                &floats,
                &contract,
                &checkpoint::layout::Records::of("xla"),
                &[],
                &path,
            )
            .unwrap_or_else(|why| panic!("{name} imports: {why}"));
        } else {
            write(&path, &trace);
        }
        let vocab = trace
            .params
            .iter()
            .find(|p| p.name.contains("embed"))
            .and_then(|p| p.shape.first().copied())
            .map_or(1000, |v| u32::try_from(v).unwrap_or(1000));
        let facts = trace.facts.clone();
        let boot = DeviceBoot {
            pool_extra_chunks: extra,
            // `PIE_XLA_TEST_PROFILES=<dir>`: a user's profiles over the
            // device's (a decision turned off to isolate it)
            profiles: std::env::var_os("PIE_XLA_TEST_PROFILES").map(std::path::PathBuf::from),
            ..DeviceBoot::default()
        };
        let mut engine = Xla::new(boot, contract_for);
        let residency = Residency {
            // `PIE_XLA_TEST_EXTRA_MIB` grows the pool past what the
            // scenario needs: readouts must not depend on the pool's size.
            device_kv_budget: crate::common::kv_budget(
                &trace,
                context,
                slots(),
                slots() * context / PAGE,
            )
            .map(|bytes| {
                bytes
                    + std::env::var("PIE_XLA_TEST_EXTRA_MIB")
                        .ok()
                        .and_then(|v| v.parse::<u64>().ok())
                        .map_or(0, |mib| mib << 20)
            }),
            disk_kv_dir: disk.map(std::path::Path::to_path_buf),
            disk_kv_budget: disk.map(|_| 64 << 20),
            weights_held: held,
            // `set_knob("HOST_PROGRAMS_MIB", n)`: the warm ladder holds
            // n MiB of programs in host memory, parking the rest
            host_programs: set_knob_of("HOST_PROGRAMS_MIB").map(|mib| u64::from(mib) << 20),
            ..Residency::default()
        };
        let loaded = engine
            .load(LoadRequest {
                trace,
                checkpoint: Checkpoint::Path(path),
                budgets: Budgets {
                    max_lanes: knob("LANES", 8),
                    max_tokens: knob("TOKENS", 128),
                    buckets: Vec::new(),
                    max_adapters: 0,
                    page_size: PAGE,
                    max_context: context,
                    context_from: Default::default(),
                    slots: slots(),
                    max_patches: None,
                    max_images: None,
                    max_voxels: None,
                    max_clips: None,
                },
                residency,
                ordinal: 0,
                frames_in_flight: u8::try_from(knob("FRAMES", 1)).unwrap_or(1),
                steps: Default::default(),
                contract: None,
            })
            .unwrap_or_else(|why| {
                // (the checkpoint goes with a load that fails too)
                let _ = std::fs::remove_dir_all(&dir);
                panic!("the model loads: {why:?}")
            });
        Model {
            engine,
            loaded,
            facts,
            vocab: vocab.max(2),
            context,
            dir,
        }
    }

    pub fn word(&self, rows: u32) -> u64 {
        self.facts.word(&Request::new(rows, false))
    }

    /// Submits one step and settles it: each lane's readout values.
    pub fn fire(&mut self, lanes: Vec<Lane>) -> Vec<Vec<f32>> {
        let mut ticket = self
            .engine
            .submit(&FrameSubmission::of(Step {
                lanes,
                attachments: Vec::new(),
                media: Vec::new(),
                voxels: Vec::new(),
                shape: None,
            }))
            .expect("the frame fires");
        self.engine
            .settle_frame(&mut ticket)
            .expect("the frame settles");
        ticket.steps[0]
            .readouts
            .iter()
            .map(|r| r.values.clone())
            .collect()
    }
}

/// `n` token ids below `vocab`, drawn from `seed`.
pub fn tokens(seed: u64, n: usize, vocab: u32) -> Vec<u32> {
    let mut s = seed ^ 0x2545_f491_4f6c_dd1d;
    (0..n)
        .map(|_| {
            s = s
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((s >> 33) % u64::from(vocab)) as u32
        })
        .collect()
}

/// A lane's readout as bits, for a bitwise gate.
pub fn bits(values: &[f32]) -> Vec<u32> {
    values.iter().map(|v| v.to_bits()).collect()
}

/// The runtime's part in a pool this load states shared (`ChunkFacts`
/// shapes unpinned): chunks handed to shapes as they fill, slots taken from
/// the top of each chunk down, so no slot sits where an identity map would
/// put it.
#[derive(Debug, Default)]
pub struct Refs {
    pub facts: Option<engine::chunk::ChunkFacts>,
    /// The load's facts as stated, shared pool or not: the shapes a lane's
    /// tables name.
    stated: engine::chunk::ChunkFacts,
    next_chunk: u32,
    open: std::collections::BTreeMap<u32, (u32, u32)>,
}

impl Refs {
    pub fn of(model: &Model) -> Refs {
        Refs::of_facts(model.loaded.caps.chunks.clone())
    }

    pub fn of_facts(facts: engine::chunk::ChunkFacts) -> Refs {
        let stated = facts.clone();
        let facts = Some(facts).filter(|facts| {
            !facts.shapes.is_empty() && facts.shapes.iter().all(|s| s.pinned.is_none())
        });
        let next_chunk = 0;
        Refs {
            facts,
            stated,
            next_chunk,
            open: Default::default(),
        }
    }

    pub fn shared(&self) -> bool {
        self.facts.is_some()
    }

    /// A fresh slot ref of shape `id`.
    pub fn take(&mut self, id: engine::chunk::ShapeId) -> u32 {
        let facts = self.facts.as_ref().expect("a shared pool");
        let spc = facts.shape(id).expect("a stated shape").slots_per_chunk;
        let (chunk, used) = match self.open.get(&id.0) {
            Some(&(chunk, used)) if used < spc => (chunk, used),
            _ => {
                while facts.is_reserved(self.next_chunk) {
                    self.next_chunk += 1;
                }
                let chunk = self.next_chunk;
                self.next_chunk += 1;
                assert!(chunk < facts.total_chunks, "the pool ran out of chunks");
                (chunk, 0)
            }
        };
        self.open.insert(id.0, (chunk, used + 1));
        chunk * spc + (spc - 1 - used)
    }

    pub fn shapes(
        &self,
        want: impl Fn(&engine::chunk::SlotShape) -> bool,
    ) -> Vec<engine::chunk::SlotShape> {
        self.facts.as_ref().map_or_else(Vec::new, |f| {
            f.shapes.iter().filter(|s| want(s)).cloned().collect()
        })
    }
}

/// One sequence the gates drive: the slot the runtime seats it at, how
/// many rows it holds and, in a shared pool, its slot refs.
#[derive(Clone, Debug, Default)]
pub struct Seq {
    pub slot: u32,
    pub held: u32,
    /// The rows folded into the rings (`lane_fold`).
    pub folded: u32,
    /// The window-buffer slot of each page that holds buffered rows.
    pub buffered: std::collections::BTreeMap<u32, u32>,
    pub kv: Vec<u32>,
    pub window: Vec<u32>,
    pub record: Vec<(engine::chunk::ShapeId, Vec<[u32; 2]>)>,
}

impl Seq {
    pub fn new(slot: u32) -> Seq {
        Seq {
            slot,
            ..Seq::default()
        }
    }

    pub fn lane(&mut self, model: &Model, refs: &mut Refs, tokens: Vec<u32>) -> Lane {
        let word = model.word(tokens.len() as u32);
        self.lane_of(model.context, word, refs, tokens)
    }

    /// [`Seq::lane`] of a windowed load folding `fold` rows (CONTRACT-BC
    /// 21): the rows past `folded + fold` stay in window-buffer slots, the
    /// lane's table of them from its base. The caller adds the rows to
    /// `held` once the fire is done, as for [`Seq::lane`].
    pub fn lane_fold(
        &mut self,
        model: &Model,
        refs: &mut Refs,
        tokens: Vec<u32>,
        fold: u32,
    ) -> Lane {
        use engine::chunk::{SlotKind, SlotRole};
        let rows = tokens.len() as u32;
        let mut lane = self.lane(model, refs, tokens);
        let buffer = refs
            .shapes(|s| s.role == SlotRole::WindowBuffer)
            .into_iter()
            .next()
            .expect("a windowed load's window buffer");
        let SlotKind::List { tokens: page, .. } = buffer.kind else {
            unreachable!()
        };
        let page = page.max(1);
        let after = self.held + rows;
        let folded = self.folded + fold;
        assert!(folded <= after, "a fold past the lane's rows");
        let carrying = self.held > self.folded;
        let base = if carrying { self.folded } else { folded } / page * page;
        let end = if carrying || after > folded {
            after.div_ceil(page)
        } else {
            base / page
        };
        let table: Vec<u32> = (base / page..end)
            .map(|p| {
                *self
                    .buffered
                    .entry(p)
                    .or_insert_with(|| refs.take(buffer.id))
            })
            .collect();
        lane.tables.push((buffer.id, table));
        lane.kv.folded = self.folded;
        lane.window = Some(engine::fire::WindowFold {
            base,
            fold: engine::fire::FoldLen::Host(fold),
            lineage: engine::fire::Lineage::Set,
        });
        // the slots wholly folded are free after the fire
        self.buffered.retain(|&p, _| (p + 1) * page > folded);
        self.folded = folded;
        lane
    }

    /// The lane as the runtime fires it: legacy page ids in a degenerate
    /// pool, slot refs (`tables`, `fixed`) in a shared one.
    pub fn lane_of(&mut self, context: u32, word: u64, refs: &mut Refs, tokens: Vec<u32>) -> Lane {
        use engine::chunk::{SlotKind, SlotRole};
        let rows = tokens.len() as u32;
        let after = self.held + rows;
        let need = after.div_ceil(PAGE) as usize;
        let mut lane = Lane {
            slot: self.slot,
            word,
            tokens,
            readout: Readout::Last,
            ..Lane::default()
        };
        lane.kv.held = self.held;
        if !refs.shared() {
            // A pool the load fixed: the slot's own pages, as its kv list's
            // table (a lane's pages are its tables, and nothing else).
            let kv = refs
                .stated
                .shapes
                .iter()
                .find(|s| {
                    matches!(s.kind, SlotKind::List { window: None, .. })
                        && s.role == SlotRole::State
                })
                .expect("a kv list")
                .id;
            lane.tables.push((
                kv,
                (0..need as u32)
                    .map(|p| self.slot * (context / PAGE) + p)
                    .collect(),
            ));
            return lane;
        }
        for list in refs.shapes(|s| {
            matches!(s.kind, SlotKind::List { window: None, .. }) && s.role == SlotRole::State
        }) {
            while self.kv.len() < need {
                let r = refs.take(list.id);
                self.kv.push(r);
            }
            lane.tables.push((list.id, self.kv[..need].to_vec()));
        }
        for list in refs.shapes(|s| {
            matches!(
                s.kind,
                SlotKind::List {
                    window: Some(_),
                    ..
                }
            )
        }) {
            let SlotKind::List {
                tokens,
                window: Some(w),
                ..
            } = list.kind
            else {
                unreachable!()
            };
            let need = after.div_ceil(tokens) as usize;
            while self.window.len() < need {
                let r = refs.take(list.id);
                self.window.push(r);
            }
            // Trimmed behind the window of the rows committed so far.
            let table: Vec<u32> = (0..need)
                .map(|i| {
                    let last = (i as u32 + 1) * tokens - 1;
                    if last + w < self.held {
                        0
                    } else {
                        self.window[i]
                    }
                })
                .collect();
            lane.tables.push((list.id, table));
        }
        // Windowed layers as ring + buffer (CONTRACT-BC 19, 21): every fire
        // folds every row it computes, so the lane names no buffer slot and
        // its folded index is every row it held before.
        let page = refs
            .shapes(|s| s.role == SlotRole::WindowBuffer)
            .first()
            .and_then(|s| match s.kind {
                SlotKind::List { tokens, .. } => Some(tokens.max(1)),
                _ => None,
            });
        if let Some(page) = page {
            lane.kv.folded = self.held;
            lane.window = Some(engine::fire::WindowFold {
                base: after / page * page,
                fold: engine::fire::FoldLen::Host(rows),
                lineage: engine::fire::Lineage::Set,
            });
        }
        if self.record.is_empty() {
            for fixed in refs.shapes(|s| {
                matches!(s.kind, SlotKind::Fixed { .. }) && s.role == engine::chunk::SlotRole::State
            }) {
                let SlotKind::Fixed { pieces } = fixed.kind else {
                    unreachable!()
                };
                let pairs = (0..pieces)
                    .map(|_| {
                        let r = refs.take(fixed.id);
                        [r, r]
                    })
                    .collect();
                self.record.push((fixed.id, pairs));
            }
        }
        lane.record = if self.record.is_empty() {
            engine::fire::LaneRecord::Unstated
        } else {
            engine::fire::LaneRecord::Pieces(self.record.clone())
        };
        lane
    }
}

/// The scenario every bitwise gate fires: two prompts, a two-lane decode,
/// then a third prompt fired beside a decode, and with `long` a prompt of
/// that many tokens (past a window) decoded on. Every readout, in order.
pub fn scenario(model: &mut Model, long: Option<u32>) -> Vec<Vec<u32>> {
    let vocab = model.vocab;
    let mut out = Vec::new();
    let mut refs = Refs::of(model);
    let mut a = Seq::new(0);
    let mut b = Seq::new(1);
    let mut c = Seq::new(2);
    let lane = a.lane(model, &mut refs, tokens(1, 37, vocab));
    out.extend(model.fire(vec![lane]).iter().map(|v| bits(v)));
    a.held += 37;
    let lane = b.lane(model, &mut refs, tokens(2, 20, vocab));
    out.extend(model.fire(vec![lane]).iter().map(|v| bits(v)));
    b.held += 20;
    for step in 0..4u64 {
        let la = a.lane(model, &mut refs, tokens(10 + step, 1, vocab));
        let lb = b.lane(model, &mut refs, tokens(20 + step, 1, vocab));
        out.extend(model.fire(vec![la, lb]).iter().map(|v| bits(v)));
        a.held += 1;
        b.held += 1;
    }
    let la = a.lane(model, &mut refs, tokens(30, 1, vocab));
    let lc = c.lane(model, &mut refs, tokens(3, 50, vocab));
    out.extend(model.fire(vec![la, lc]).iter().map(|v| bits(v)));
    a.held += 1;
    c.held += 50;
    for step in 0..2u64 {
        let la = a.lane(model, &mut refs, tokens(40 + step, 1, vocab));
        let lc = c.lane(model, &mut refs, tokens(50 + step, 1, vocab));
        out.extend(model.fire(vec![la, lc]).iter().map(|v| bits(v)));
        a.held += 1;
        c.held += 1;
    }
    if let Some(n) = long {
        let mut d = Seq::new(3);
        // Prompted in fires of at most 100 rows, then decoded beside `a`.
        let mut piece = 0u64;
        while d.held < n {
            let rows = (n - d.held).min(100);
            let lane = d.lane(model, &mut refs, tokens(60 + piece, rows as usize, vocab));
            out.extend(model.fire(vec![lane]).iter().map(|v| bits(v)));
            d.held += rows;
            piece += 1;
        }
        for step in 0..3u64 {
            let la = a.lane(model, &mut refs, tokens(70 + step, 1, vocab));
            let ld = d.lane(model, &mut refs, tokens(80 + step, 1, vocab));
            out.extend(model.fire(vec![la, ld]).iter().map(|v| bits(v)));
            a.held += 1;
            d.held += 1;
        }
    }
    out
}
