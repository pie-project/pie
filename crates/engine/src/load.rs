use std::path::PathBuf;

use serde::{Deserialize, Serialize};

use crate::caps::Capabilities;

pub mod armed;
pub mod check;
pub mod host_tier;
pub mod rung;
pub mod top;

pub use host_tier::{DeviceMemory, HostTier};

pub use rung::{
    CheckFire, FireEstimate, GemmShape, NoRung, RungFacts, Terms, TopRung, TopWhy, default_rung,
    fire_top, halved, holding, holding_top, measured_effs, model_class, past_top, pick, scored,
    shape_table, top_rung, widest,
};
pub use top::{
    Counts, Kept, Refused, choose, choose_shaped, choose_tiled, estimate, line_of, measured_line,
    rectangle,
};

/// The lanes one fire may carry on the CUDA shell `pie-server` loads (its
/// tokens are the largest rung its card holds, derived at load): the
/// worker's budget and the estimate check's served-shape load both read it.
pub const CUDA_FIRE_LANES: u32 = 512;

/// The tokens a kv page holds on the CUDA shell `pie-server` loads: the
/// planner's page.
pub const CUDA_PAGE_SIZE: u32 = 16;

/// The fire a shell with no planner to derive its rungs from the device
/// serves at most, stated before its load ([`crate::Engine::fire_ceiling`]):
/// the worker asks the load for these budgets.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct FireCeiling {
    /// The most lanes one fire carries.
    pub lanes: u32,
    /// The most tokens one fire carries.
    pub tokens: u32,
    /// The tokens a kv page holds where the shell fixes it; `None`: the
    /// load's default page.
    pub page_size: Option<u32>,
    /// What the engine makes of a load's context ([`ContextRule`]).
    pub context: ContextRule,
}

/// What an engine makes of a load's context.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum ContextRule {
    /// It serves the context it is given, or refuses the load.
    #[default]
    Fixed,
    /// A stated context is the positions its program is built for.
    Binds,
    /// It serves the context the model declares, shortened to what the
    /// device budget holds beside the weights, where none is stated.
    Fits,
}

/// Where a load's `max_context` came from.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub enum ContextFrom {
    /// Neither stated nor declared: the default length.
    #[default]
    Default,
    /// The operator stated it: served as stated, or the load is refused.
    Stated,
    /// The model declares it: an engine whose rule [`ContextRule::Fits`]
    /// shortens it to what the device holds rather than refusing the load.
    Declared,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Budgets {
    pub max_lanes: u32,
    pub max_tokens: u32,
    pub buckets: Vec<u32>,
    pub page_size: u32,
    pub max_context: u32,
    /// Where `max_context` came from ([`ContextFrom`]).
    #[serde(default)]
    pub context_from: ContextFrom,
    pub slots: u32,
    #[serde(default)]
    pub max_patches: Option<u32>,
    #[serde(default)]
    pub max_images: Option<u32>,
    #[serde(default)]
    pub max_voxels: Option<u32>,
    #[serde(default)]
    pub max_clips: Option<u32>,
}

impl Budgets {
    /// The budgets a shell with no planner loads at: the `ceiling` its engine
    /// states and the stated context (a stated 0 is unstated; at least one
    /// page). Unstated, the context the model declares, where the engine fits
    /// it to the device; else the default length, or the declared one where it
    /// is shorter.
    #[must_use]
    pub fn of_ceiling(
        ceiling: FireCeiling,
        max_context: Option<u32>,
        declared: Option<u32>,
    ) -> Budgets {
        let defaults = Budgets::default();
        let page_size = ceiling.page_size.unwrap_or(defaults.page_size);
        let stated = max_context.filter(|&len| len > 0);
        let declared = declared
            .filter(|&len| ceiling.context == ContextRule::Fits || len < defaults.max_context);
        let (context, context_from) = match (stated, declared) {
            (Some(len), _) => (len, ContextFrom::Stated),
            (None, Some(len)) => (len, ContextFrom::Declared),
            (None, None) => (defaults.max_context, ContextFrom::Default),
        };
        Budgets {
            max_lanes: ceiling.lanes,
            max_tokens: ceiling.tokens,
            page_size,
            max_context: context.max(page_size),
            context_from,
            slots: 0,
            ..defaults
        }
    }
}

impl Default for Budgets {
    fn default() -> Budgets {
        Budgets {
            max_lanes: 256,
            max_tokens: 8192,
            buckets: Vec::new(),
            page_size: 16,
            max_context: 4096,
            context_from: ContextFrom::Default,
            slots: 256,
            max_patches: None,
            max_images: None,
            max_voxels: None,
            max_clips: None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum Checkpoint {
    Path(PathBuf),
    /// Remote shard weight resolution: uses `local_path` zero-copy when present
    /// locally, otherwise streams only this rank's projected `TensorRecipe` slices
    /// from Head's `SliceStreamServer` at `stream_addr` into `<cache_dir>/blobs/`.
    Remote {
        local_path: PathBuf,
        stream_addr: String,
        model_tag: String,
    },
    None,
}

/// What a load may take of its device: all of it, less what is held
/// already, and no more than `[engine.memory] budget_device` when the
/// operator states one (sharing a device with another process is the one
/// thing a load cannot derive). No share of the device is set aside for
/// what a backend's driver allocates beside the load: an engine sizes its
/// pool once that is on the device, or keeps a share of its own.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Allowance {
    /// `[engine.memory] budget_device`, in bytes.
    pub budget: Option<u64>,
}

impl Allowance {
    /// The whole device: no budget stated.
    pub const WHOLE: Allowance = Allowance { budget: None };

    /// Of a device of `total` bytes, `held` of which are taken already (by
    /// this process or another): what this load may still take.
    #[must_use]
    pub fn room(self, total: u64, held: u64) -> u64 {
        let room = total.saturating_sub(held);
        self.budget.map_or(room, |budget| room.min(budget))
    }

    /// Of a device of `total` bytes: what a load may take of all of it.
    #[must_use]
    pub fn ceiling(self, total: u64) -> u64 {
        self.room(total, 0)
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Residency {
    /// What the load may take of its device.
    #[serde(default)]
    pub device: Allowance,
    /// The bytes the kv pages and recurrent-state slots take, where a test
    /// or bench fixes them; `None` (what every served load states: no
    /// config key reaches it) fills what `device` leaves.
    #[serde(default)]
    pub device_kv_budget: Option<u64>,
    /// The tokens the device's kv pages hold, where the operator fixes them
    /// (`[engine.memory] kv_device_tokens`): the pool holds exactly the
    /// pages they fill, beside what its other shapes take, and the load is
    /// refused where the allowance cannot hold that. `None` fills what
    /// `device` leaves. An engine that cannot size its pool by it refuses
    /// it.
    #[serde(default)]
    pub device_kv_tokens: Option<u64>,
    /// `None`: every seat at full context, and at least one device pool.
    #[serde(default)]
    pub host_kv_budget: Option<u64>,
    /// The host memory the load holds its compiled programs in, where a
    /// test fixes it; `None` (what every served load states: no config key
    /// reaches it) is the host's free memory. A program past it is parked
    /// in the backend's disk cache and loaded on the first fire of its
    /// shape.
    #[serde(default)]
    pub host_programs: Option<u64>,
    /// `None` takes the engine's lane ceiling.
    #[serde(default)]
    pub kv_seats: Option<u32>,
    /// Bytes of slot files under `disk_kv_dir` kv pages may be suspended
    /// into below host memory, shared by the ranks; zero: no disk tier.
    /// `None`: the engine derives it from what can be parked, within the
    /// free disk under `disk_kv_dir` less the platform's reserve
    /// ([`crate::disk::derived_budget`], [`crate::disk::room`]).
    #[serde(default)]
    pub disk_kv_budget: Option<u64>,
    #[serde(default)]
    pub disk_kv_dir: Option<PathBuf>,
    /// Hands the kv planes to other workers to read in place
    /// ([`crate::Peers::export`]): the engine commits them whole
    /// at load and keeps them mapped for its life.
    #[serde(default)]
    pub kv_export: bool,
    /// Whether the weights an engine states as weight shapes start held:
    /// the first weight residency names every atom before any fire
    /// (`WeightResidency::held`) where the runtime's pool seats them all.
    /// Live demand comes before that cache (REDESIGN 2.7a, rule 1): the
    /// runtime may later offer a residency that is not held, and moves no
    /// slot until the engine took it. An engine that refuses the offer
    /// keeps the set held for the load (and may then keep no host copy and
    /// choose its kernels once); one that takes it streams from then on.
    #[serde(default)]
    pub weights_held: bool,
    /// Whether the load is refused, by name and with what it lacks, where its
    /// engine would stream weights rather than hold them all on the device
    /// (`[engine.memory] stream_weights = false`).
    pub weights_stay: bool,
    /// The most host memory a load pins for a copy of routed experts its
    /// device reads in place (`[engine.memory] pinned_experts`): zero pins
    /// none. `None`: half of what the host has free at load. An engine that
    /// pins none, or streams experts by a rule of its own, reads nothing
    /// here.
    #[serde(default)]
    pub pinned_experts: Option<u64>,
    /// The adapters the load seats beside its weights.
    #[serde(default)]
    pub adapters: crate::Adapters,
}

impl Default for Residency {
    fn default() -> Residency {
        Residency::uncapped()
    }
}

/// The weight bytes a load keeps on the device, and off it: the routed
/// experts and token-id tables a weight cache streams, which the dense
/// weights never are.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Tiers {
    pub device: u64,
    pub host: u64,
}

impl Residency {
    #[must_use]
    pub const fn uncapped() -> Residency {
        Residency {
            device: Allowance::WHOLE,
            device_kv_budget: None,
            device_kv_tokens: None,
            host_kv_budget: None,
            host_programs: None,
            kv_seats: None,
            disk_kv_budget: Some(0),
            disk_kv_dir: None,
            kv_export: false,
            weights_held: false,
            weights_stay: false,
            pinned_experts: None,
            adapters: crate::Adapters {
                served: Vec::new(),
                brought: false,
            },
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LoadRequest {
    pub trace: poem_ir::Trace,
    pub checkpoint: Checkpoint,
    pub budgets: Budgets,
    #[serde(default)]
    pub residency: Residency,
    pub ordinal: i32,
    pub frames_in_flight: u8,
    /// The runtime's step builder's rules ([`crate::StepRules`]): the engine
    /// computes the set of step compositions it will be sent from them and
    /// its own facts before its arm walk, and walks that set
    /// ([`crate::StepShapes::of`], CONTRACT-BC 24).
    #[serde(default)]
    pub steps: crate::StepRules,
    /// How the checkpoint lands as the trace's params, where the process
    /// opening it cannot make it: a stage a joined process serves, which
    /// holds no program. `None`: the backend makes it from the trace and
    /// the checkpoint.
    pub contract: Option<checkpoint::contract::ModelContract>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Loaded {
    pub facts: LoadFacts,
    pub caps: Capabilities,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Reload {
    pub checkpoint: PathBuf,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Reloaded {
    pub planes: u32,
    pub bytes: u64,
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct LoadFacts {
    pub trace_name: String,
    pub weight_bytes: u64,
    pub weights_resident: bool,
    #[serde(default)]
    pub weights_from_cache: bool,
    pub arena_bytes: u64,
    pub pool_bytes: u64,
    pub input_bytes: u64,
    #[serde(default)]
    pub pool_committed_bytes: u64,
    #[serde(default)]
    pub pool_high_water_bytes: u64,
}

/// The pairs an engine whose f16 products read f16 weights only serves:
/// every product computing in another dtype, and one computing in f16 over
/// weights stored f16 (`refuse_unserved_products`'s `serves`).
#[must_use]
pub fn f16_reads_f16(compute: poem_ir::Dtype, stored: poem_ir::Dtype) -> bool {
    compute != poem_ir::Dtype::F16 || stored == poem_ir::Dtype::F16
}

/// Refuses, by the weight's name, a product computing in a dtype over a
/// weight stored in one the engine `kind` has no kernel for (`serves`, of
/// the compute dtype and the stored one): its weight is never read
/// dequantized to another width than the engine's kernels read.
pub fn refuse_unserved_products(
    kind: &str,
    trace: &poem_ir::Trace,
    serves: impl Fn(poem_ir::Dtype, poem_ir::Dtype) -> bool,
) -> crate::Result<()> {
    match trace.unserved_product(serves) {
        Some((weight, compute, stored)) => Err(crate::Error::Load(format!(
            "the {kind} engine has no product computing in {compute:?} over weights stored as \
             {stored:?}, which `{weight}` is"
        ))),
        None => Ok(()),
    }
}

/// Refuses, by the weight's name, a product over a weight held in FP8 codes on
/// an engine `kind` that multiplies such codes by e4m3 activations alone,
/// where the product reads its activations as they are.
pub fn refuse_plain_fp8_products(kind: &str, trace: &poem_ir::Trace) -> crate::Result<()> {
    match trace.plain_fp8_product() {
        Some((weight, stored)) => Err(crate::Error::Load(format!(
            "the {kind} engine multiplies FP8 codes by e4m3 activations alone, and `{weight}`, \
             stored as {stored:?}, is multiplied by activations read as they are"
        ))),
        None => Ok(()),
    }
}

/// Refuses, by the op's name, a program that computes in f16 (`dtype.f16`
/// compute, `poem_ir::Trace::computes_f16`) on an engine `kind` with no f16
/// kernels: its rows are never read at another width.
pub fn refuse_f16_compute(kind: &str, trace: &poem_ir::Trace) -> crate::Result<()> {
    match trace.computes_f16() {
        Some(op) => Err(crate::Error::Load(format!(
            "the {kind} engine has no f16 compute and `{op}` lands f16 rows; a program \
             computing in f16 runs on the cuda, rocm, metal or cpu engine"
        ))),
        None => Ok(()),
    }
}

/// Refuses, by the cache's name, a program whose kv is kept at another dtype
/// than bf16 (`-a kv_dtype=e4m3`) on an engine `kind` whose attention reads
/// bf16 rows alone.
pub fn refuse_packed_kv(kind: &str, trace: &poem_ir::Trace) -> crate::Result<()> {
    let packed = trace.caches.iter().find_map(|row| match row {
        poem_ir::CacheRow::Kv {
            name, dtype, rows, ..
        } if rows.is_some() || *dtype != poem_ir::Dtype::Bf16 => Some(name),
        _ => None,
    });
    match packed {
        Some(name) => Err(crate::Error::Load(format!(
            "the {kind} engine keeps a kv in bf16 alone, and the model is told to keep `{name}` \
             in another dtype: leave `kv_dtype` out, or serve it on the cuda or rocm engine"
        ))),
        None => Ok(()),
    }
}
