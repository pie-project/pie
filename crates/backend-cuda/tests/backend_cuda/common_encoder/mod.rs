use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use backend_cuda::Graphs;
use checkpoint::contract::ModelContract;
use checkpoint::file::emit::{self, Object};
use checkpoint::layout::Records;
use engine::channel::ChannelRegistration;
use engine::fire::{Attachment, FrameSubmission, InputFeed, Lane, Readout, Step};
use engine::load::{Budgets, Checkpoint, LoadRequest, Loaded, Residency};
use engine::program::{InstanceBinding, ProgramRegistration};
use engine::{ChannelId, InstanceId, ProgramId};
use engine::{Channels, Engine, Programs};
use eta_compiler::codegen::program::{Backend, emit_program};
use eta_compiler::plan::compile_bound;
use eta_ir::container::{ChanDType, ChannelDecl, HostRole, StageProgram, TraceContainer};
use eta_ir::op::Op;
use eta_ir::registry::{GeometryClass, Stage};
use eta_ir::types::{Dtype as EtaDtype, Shape};
use poem::{
    Dtype, ForwardHybrid, Input, Platform, RaggedMask, Request, StateRows, Trace, Weight, ops,
    trace_hybrid,
};
use poem_ir::InputAxis;

pub const WIDTH: u32 = 32;
pub const HEAD_DIM: u32 = 64;
pub const HEADS: u32 = 2;
pub const MAX_LEN: u32 = 64;
pub const NUM_BUCKETS: u32 = 32;
pub const MAX_DISTANCE: f32 = 128.0;
pub const SM_SCALE: f32 = 0.125;
pub const NAME: &str = "encoder-mini";

/// One bidirectional layer over each lane's rows: with a relative bias, or
/// with none, where a lane may state which of its group's rows each row
/// attends (a group mask, the ragged kernel's custom arm).
pub struct EncoderLayer {
    pub biased: bool,
    /// Unbiased, whether the model states its attention takes a lane's mask
    /// (`RaggedMask::Stated`) or not (`GroupBlockDiagonal`).
    pub stated: bool,
}

impl ForwardHybrid for EncoderLayer {
    fn states(&self) -> StateRows {
        StateRows::new()
    }
    fn forward(&self, inputs: Input) {
        let w = |name: &str, out: u32, inner: u32| {
            Weight::sym(name, [u64::from(out), u64::from(inner)], Dtype::Bf16)
        };
        let x = inputs.input("latents", Dtype::Bf16, InputAxis::Row, WIDTH, None);
        let table = self.biased.then(|| {
            ops::elemwise::relative_bucket_bias(
                inputs.recorder(),
                &Weight::sym(
                    "rel_bias",
                    [u64::from(NUM_BUCKETS), u64::from(HEADS)],
                    Dtype::Bf16,
                ),
                MAX_LEN,
                NUM_BUCKETS,
                MAX_DISTANCE,
                true,
            )
        });
        let q = ops::linear::matmul(&x, &w("q", HEADS * HEAD_DIM, WIDTH));
        let k = ops::linear::matmul(&x, &w("k", HEADS * HEAD_DIM, WIDTH));
        let v = ops::linear::matmul(&x, &w("v", HEADS * HEAD_DIM, WIDTH));
        let perm = inputs.row_permutation();
        // Unbiased, the rows pack by attention group: a lane's stated mask
        // is its group's.
        let indptr = if self.biased {
            inputs.lane_indptr()
        } else {
            inputs.group_indptr()
        };
        let o = ops::attn::ragged(
            &ops::gather::pack_rows(&q, &perm),
            &ops::gather::pack_rows(&k, &perm),
            &ops::gather::pack_rows(&v, &perm),
            &indptr,
            &indptr,
            HEAD_DIM,
            SM_SCALE,
            table.map_or(
                if self.stated {
                    RaggedMask::Stated
                } else {
                    RaggedMask::GroupBlockDiagonal
                },
                |table| ops::attn::relative_bias(&table, MAX_LEN, None).unwrap(),
            ),
        )
        .unwrap();
        let o = ops::gather::unpack_rows(&o, &perm);
        let y = ops::linear::matmul(&o, &w("o", WIDTH, HEADS * HEAD_DIM));
        let out = ops::elemwise::residual_add(&x, &y);
        poem::output("hidden", &out, None);
    }
}

pub fn trace() -> Trace {
    trace_hybrid(
        NAME,
        &EncoderLayer {
            biased: true,
            stated: false,
        },
        Platform::Cuda,
    )
}

/// The layer with no bias: its lanes may state group masks.
pub fn unbiased_trace() -> Trace {
    trace_hybrid(
        NAME,
        &EncoderLayer {
            biased: false,
            stated: true,
        },
        Platform::Cuda,
    )
}

/// The layer with no bias whose attention states no lane's mask: a lane
/// stating one is refused.
pub fn unstated_trace() -> Trace {
    trace_hybrid(
        NAME,
        &EncoderLayer {
            biased: false,
            stated: false,
        },
        Platform::Cuda,
    )
}

pub fn to_bf16(x: f32) -> u16 {
    let bits = x.to_bits();
    let round = 0x7fff + ((bits >> 16) & 1);
    ((bits.wrapping_add(round)) >> 16) as u16
}

pub fn from_bf16(v: u16) -> f32 {
    f32::from_bits(u32::from(v) << 16)
}

pub fn bf(x: f32) -> f32 {
    from_bf16(to_bf16(x))
}

/// `x` rounded to f16 (nearest, ties to even) and back.
pub fn to_f16(x: f32) -> f32 {
    half::f16::from_f32(x).to_f32()
}

pub struct Lcg(u64);

impl Lcg {
    pub fn seeded(seed: u64) -> Lcg {
        Lcg(seed ^ 0x9e37_79b9_7f4a_7c15)
    }

    pub fn unit(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        let bits = (self.0 >> 40) as u32;
        (bits as f32 / 8_388_608.0) - 1.0
    }
}

pub struct Weights {
    pub planes: BTreeMap<String, (Vec<u64>, Vec<f32>)>,
    /// The planes the trace states f16, held at f16; the rest are bf16.
    pub f16: BTreeSet<String>,
}

impl Weights {
    pub fn random(trace: &Trace, seed: u64) -> Weights {
        let mut rng = Lcg::seeded(seed);
        let mut planes = BTreeMap::new();
        let mut f16 = BTreeSet::new();
        for param in &trace.params {
            let shape: Vec<u64> = param.shape.clone();
            let count: u64 = shape.iter().product();
            let fan_in = shape.last().copied().unwrap_or(1) as f32;
            let scale = 1.0 / fan_in.sqrt();
            let half = param.dtype == Dtype::F16;
            let held = |v: f32| if half { to_f16(v) } else { bf(v) };
            let values: Vec<f32> = (0..count).map(|_| held(rng.unit() * scale)).collect();
            if half {
                f16.insert(param.name.clone());
            }
            planes.insert(param.name.clone(), (shape, values));
        }
        Weights { planes, f16 }
    }

    pub fn get(&self, name: &str) -> &[f32] {
        &self
            .planes
            .get(name)
            .unwrap_or_else(|| panic!("no plane {name}"))
            .1
    }

    pub fn write(&self, dir: &Path) -> PathBuf {
        let path = dir.join(format!("cuda-{NAME}.zt"));
        let bytes: Vec<(String, Vec<u64>, Vec<u8>, ztensor::Leaf)> = self
            .planes
            .iter()
            .map(|(name, (shape, values))| {
                let half = self.f16.contains(name);
                (
                    name.clone(),
                    shape.clone(),
                    values
                        .iter()
                        .flat_map(|v| {
                            if half {
                                half::f16::from_f32(*v).to_bits().to_le_bytes()
                            } else {
                                to_bf16(*v).to_le_bytes()
                            }
                        })
                        .collect(),
                    if half {
                        ztensor::Leaf::F16
                    } else {
                        ztensor::Leaf::BF16
                    },
                )
            })
            .collect();
        let objects: Vec<Object<'_>> = bytes
            .iter()
            .map(|(name, shape, raw, leaf)| Object::leaf(name, shape.clone(), *leaf, raw))
            .collect();
        emit::write(
            &path,
            &Records::canonical(),
            &Default::default(),
            4096,
            &objects,
            |o, p, _| panic!("{o}/{p} is not streamed here"),
        )
        .expect("the artifact writes");
        path
    }
}

pub fn contract_for(trace: &Trace, path: &Path) -> Result<ModelContract, String> {
    let source = ztensor_compat::index(path).map_err(|why| why.to_string())?;
    poem::import::own_contract(&source, &trace.params, 1, Platform::Cuda)
        .map_err(|why| why.to_string())
}

fn matmul_bf16(x: &[f32], rows: usize, k: usize, w: &[f32], n: usize) -> Vec<f32> {
    let mut y = vec![0f32; rows * n];
    for r in 0..rows {
        for c in 0..n {
            let mut acc = 0f32;
            for i in 0..k {
                acc = x[r * k + i].mul_add(w[c * k + i], acc);
            }
            y[r * n + c] = bf(acc);
        }
    }
    y
}

pub fn bucket(d: i64, bidirectional: bool, mut num_buckets: i64, max_distance: f32) -> i64 {
    let mut out = 0;
    let n = if bidirectional {
        num_buckets /= 2;
        if d > 0 {
            out += num_buckets;
        }
        d.abs()
    } else {
        -d.min(0)
    };
    let max_exact = num_buckets / 2;
    if n < max_exact {
        return out + n;
    }
    let x = (n as f32 / max_exact as f32).ln();
    let ratio = (f64::from(max_distance) / max_exact as f64).ln() as f32;
    let large = max_exact + (x / ratio * (num_buckets - max_exact) as f32).trunc() as i64;
    out + large.min(num_buckets - 1)
}

fn bias(embedding: &[f32], h: usize, d: i64) -> f32 {
    let b = bucket(d, true, i64::from(NUM_BUCKETS), MAX_DISTANCE) as usize;
    embedding[b * HEADS as usize + h]
}

fn attention(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    rows: usize,
    embedding: Option<&[f32]>,
    admits: &dyn Fn(usize, usize) -> bool,
) -> Vec<f32> {
    let hd = HEAD_DIM as usize;
    let heads = HEADS as usize;
    let width = heads * hd;
    let mut o = vec![0f32; rows * width];
    for h in 0..heads {
        for i in 0..rows {
            let qi = &q[i * width + h * hd..][..hd];
            let scores: Vec<f32> = (0..rows)
                .map(|j| {
                    if !admits(i, j) {
                        return f32::NEG_INFINITY;
                    }
                    let kj = &k[j * width + h * hd..][..hd];
                    let dot = qi.iter().zip(kj).map(|(a, b)| a * b).sum::<f32>();
                    dot * SM_SCALE + embedding.map_or(0.0, |e| bias(e, h, j as i64 - i as i64))
                })
                .collect();
            let peak = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let weights: Vec<f32> = scores.iter().map(|s| (s - peak).exp()).collect();
            let mass: f32 = weights.iter().sum();
            for d in 0..hd {
                let mut acc = 0f32;
                for j in 0..rows {
                    acc += bf(weights[j] / mass) * v[j * width + h * hd + d];
                }
                o[i * width + h * hd + d] = bf(acc);
            }
        }
    }
    o
}

/// The layer on the host, `bias` naming its relative-bias plane where it
/// has one, row `i` attending key row `j` where `admits(i, j)`.
pub fn reference_with(
    weights: &Weights,
    x: &[f32],
    rows: usize,
    bias: Option<&str>,
    admits: &dyn Fn(usize, usize) -> bool,
) -> Vec<f32> {
    let w = WIDTH as usize;
    let width = (HEADS * HEAD_DIM) as usize;
    let q = matmul_bf16(x, rows, w, weights.get("q"), width);
    let k = matmul_bf16(x, rows, w, weights.get("k"), width);
    let v = matmul_bf16(x, rows, w, weights.get("v"), width);
    let o = attention(&q, &k, &v, rows, bias.map(|name| weights.get(name)), admits);
    let y = matmul_bf16(&o, rows, width, weights.get("o"), w);
    y.iter().zip(x).map(|(a, b)| bf(a + b)).collect()
}

pub fn epilogue(rows: u32) -> TraceContainer {
    let decl = |host_role: HostRole| ChannelDecl {
        shape: Shape::matrix(rows, WIDTH),
        dtype: ChanDType::Concrete(EtaDtype::F32),
        capacity: 2,
        host_role,
        seeded: false,
    };
    TraceContainer {
        names: Vec::new(),
        channels: vec![decl(HostRole::Writer), decl(HostRole::Reader)],
        ports: Vec::new(),
        stages: vec![StageProgram {
            stage: Stage::Epilogue,
            ops: vec![Op::ChanTake(0), Op::ChanPut { chan: 1, value: 0 }],
        }],
        externs: Vec::new(),
        inputs: Vec::new(),
    }
}

pub struct LaneHandles {
    pub instance: InstanceId,
    pub latent: ChannelId,
    pub rows: u32,
}

pub struct Rig {
    pub engine: backend_cuda::Cuda,
    pub loaded: Loaded,
    pub facts: poem_ir::Facts,
    pub programs: BTreeMap<u32, ProgramId>,
    next_channel: u64,
    guest: crate::guest::Guest,
    _dir: tempfile::TempDir,
}

impl Rig {
    pub fn load(weights: &Weights, max_tokens: u32, buckets: Vec<u32>, graphs: Graphs) -> Rig {
        Rig::load_trace(trace(), weights, max_tokens, buckets, graphs)
    }

    pub fn load_trace(
        trace: Trace,
        weights: &Weights,
        max_tokens: u32,
        buckets: Vec<u32>,
        graphs: Graphs,
    ) -> Rig {
        let dir = tempfile::tempdir().expect("a scratch directory");
        let path = weights.write(dir.path());
        let boot = backend_cuda::DeviceBoot {
            knobs: backend_cuda::Knobs {
                pin: Some((graphs, None)),
                ..backend_cuda::Knobs::default()
            },
            ..backend_cuda::DeviceBoot::default()
        };
        let mut engine = backend_cuda::open(boot, contract_for).expect("the engine opens");
        let facts = trace.facts.clone();
        let loaded = engine
            .load(LoadRequest {
                trace,
                checkpoint: Checkpoint::Path(path.clone()),
                budgets: Budgets {
                    max_lanes: 8,
                    max_tokens,
                    buckets,
                    page_size: 16,
                    max_context: 64,
                    context_from: Default::default(),
                    slots: 8,
                    max_patches: None,
                    max_images: None,
                    max_voxels: None,
                    max_clips: None,
                },
                residency: Residency {
                    device_kv_budget: Some(crate::POOL),
                    ..Residency::default()
                },
                ordinal: 0,
                frames_in_flight: 1,
                steps: Default::default(),
                contract: None,
            })
            .expect("the layer loads");
        Rig {
            guest: crate::guest::Guest::on(&mut engine, &loaded.caps.chunks),
            engine,
            loaded,
            facts,
            programs: BTreeMap::new(),
            next_channel: 1,
            _dir: dir,
        }
    }

    fn program(&mut self, rows: u32) -> ProgramId {
        if let Some(id) = self.programs.get(&rows) {
            return *id;
        }
        let bound =
            crate::bound::loaded(epilogue(rows), &self.loaded.caps).expect("the epilogue binds");
        let stages = compile_bound(&bound);
        let launch = eta_compiler::codegen::launch::build(&bound, &stages);
        let backend =
            Backend::parse(backend_cuda::api::CODEGEN).expect("the engine's codegen backend");
        let registration = ProgramRegistration {
            program_hash: 0xe4c ^ u64::from(rows),
            emitted_kernels: emit_program(backend, &stages, &bound),
            emitter_version: backend.emitter_version(),
            region_analysis: eta_compiler::codegen::cuda::region_analysis::analyze_program(&stages),
            launch,
            ..Default::default()
        };
        let id = self
            .engine
            .register(&registration)
            .expect("the program registers");
        self.programs.insert(rows, id);
        id
    }

    fn channel(&mut self, shape: Vec<u32>, host_role: HostRole) -> ChannelId {
        let id = ChannelId(self.next_channel);
        self.next_channel += 1;
        self.guest.register(
            &mut self.engine,
            ChannelRegistration {
                id,
                shape,
                dtype: ChanDType::Concrete(EtaDtype::F32),
                host_role,
                seeded: false,
                extern_dir: None,
                capacity: 2,
                extern_name: Vec::new(),
                slots: Vec::new(),
                chunks: None,
            },
        );
        id
    }

    pub fn lane(&mut self, rows: u32) -> LaneHandles {
        let program = self.program(rows);
        let latent = self.channel(vec![rows, WIDTH], HostRole::Writer);
        let out = self.channel(vec![rows, WIDTH], HostRole::Reader);
        let bound = self.guest.bind(
            &mut self.engine,
            InstanceBinding {
                instance_chunks: None,
                program,
                channels: vec![latent, out],
                seeds: Vec::new(),
                geometry: GeometryClass::Host,
                device_resolved: Default::default(),
                extents: engine::program::BindExtents {
                    row_count: rows,
                    token_count: rows,
                    sampled_rows: rows,
                    query_len: rows,
                    ..engine::program::BindExtents::default()
                },
                instance_slots: Vec::new(),
                ring_slots: Vec::new(),
                adapter_slots: Vec::new(),
                scratch: engine::ScratchPlace::None,
                pair: engine::ScratchPlace::None,
                pair_generation: 0,
            },
        );
        LaneHandles {
            instance: bound.id,
            latent,
            rows,
        }
    }

    pub fn publish(&mut self, instance: InstanceId, dense: u32, values: &[f32]) {
        let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
        let accepted = self
            .engine
            .publish(instance, dense, &bytes)
            .expect("the cell publishes");
        assert!(accepted, "the ring had room");
    }
}

pub fn lane(rig: &Rig, slot: u32, handles: &LaneHandles, group: u32) -> Lane {
    Lane {
        slot,
        word: rig.facts.word(&Request::new(handles.rows, false)),
        tokens: vec![0; handles.rows as usize],
        readout: Readout::Rows((0..handles.rows).collect()),
        group: Some(group),
        // `latents`, the plan's one input.
        inputs: vec![InputFeed {
            id: 0,
            channel: handles.latent,
        }],
        ..Lane::default()
    }
}

pub fn attach(lane: u32, handles: &LaneHandles) -> Attachment {
    Attachment {
        lane,
        lanes: 1,
        instance: handles.instance,
        adapter_only: false,
        scratch: ::engine::ScratchPlace::None,
    }
}

pub fn frame(lanes: Vec<Lane>, attachments: Vec<Attachment>) -> FrameSubmission {
    FrameSubmission::of(
        engine::fire::TOP_RUNG,
        Step {
            lanes,
            attachments,
            media: Vec::new(),
            voxels: Vec::new(),
            shape: None,
        },
    )
}

pub fn assert_close(got: &[f32], want: &[f32], what: &str) {
    assert_eq!(got.len(), want.len(), "{what}: length");
    for (i, (g, w)) in got.iter().zip(want).enumerate() {
        assert!(
            (g - w).abs() <= 4.0e-2 * w.abs().max(1.0),
            "{what} at {i}: device {g} against host {w}"
        );
    }
}
