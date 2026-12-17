//! Pure value types representing compiled ETA guest-program artifacts
//! (`LibraryForms`, `LaunchPackage`, `EmittedKernel`, `RegionAnalysis`).
//!
//! Hosted in the leaf `eta-ir` crate so `crates/engine` carries the full
//! guest-program wire contract without depending on `crates/eta-compiler`.

use alloc::format;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;

use crate::container::{ChanDType, ExternDir, HostRole};
use crate::op::{ChannelIndex, tags};
use crate::registry::{Port, Stage};
use crate::types::{Dtype, RngKind, to_wire};
use crate::validate::Direction;

/// The library forms a backend's emitters serve: the planner forms a
/// library region only of a form the backend states, and leaves any other
/// dataflow to generated regions.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct LibraryForms {
    /// A temperature-scaled Gumbel draw over a top-p / top-k cut as one
    /// `NucleusSample` region (`match_draw_dataflow`).
    pub draw: bool,
    /// A lane cut over bf16 rows (an f32 row's cut is every backend's).
    pub bf16_cut: bool,
}

impl LibraryForms {
    /// Every form: what the planner forms where no backend says less.
    pub const ALL: LibraryForms = LibraryForms {
        draw: true,
        bf16_cut: true,
    };

    /// The forms both `self` and `other` serve.
    #[must_use]
    pub const fn and(self, other: LibraryForms) -> LibraryForms {
        LibraryForms {
            draw: self.draw && other.draw,
            bf16_cut: self.bf16_cut && other.bf16_cut,
        }
    }
}

impl Default for LibraryForms {
    fn default() -> LibraryForms {
        LibraryForms::ALL
    }
}

crate::declare_tagged_enum! {
    #[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
    pub enum LibraryOp {
        NucleusSample = 0, "nucleus_sample";
        TopK = 1, "top_k";
        Sort = 2, "sort";
        Scan = 3, "scan";
        MatMul = 4, "matmul";
        SecondParty = 5, "second_party";
        RankSample = 6, "rank_sample";
        LaneCut = 7, "lane_cut";
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum RegionKind {
    #[default]
    Generated,
    Library(LibraryOp),
}

crate::declare_tagged_enum! {
    #[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
    pub enum SymbolicExtent {
        RowCount = 0, "row_count";
        TokenCount = 1, "token_count";
        SampledRows = 2, "sampled_rows";
        QueryLen = 3, "query_len";
        KeyLen = 4, "key_len";
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum Dimension {
    Static(u32),
    Symbolic(SymbolicExtent),
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct FaultClass {
    pub base: u32,
    pub name: String,
    pub per_channel: bool,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[repr(u32)]
pub enum KernelKind {
    #[default]
    Singleton = 0,
    Fused = 1,
    Grouped = 2,
    Readiness = 3,
    Commit = 4,
    Streamed = 5,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct EmittedKernel {
    pub kind: KernelKind,
    pub stage_index: u32,
    pub region_index: u32,
    pub entry_name: String,
    /// The text, shared by every copy of the kernel (its program's, a
    /// registration's, an engine's compile).
    pub source: Arc<str>,
    pub error: String,
    #[cfg_attr(feature = "serde", serde(default))]
    pub steps: Vec<u32>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct DirectArgmax {
    pub node: u32,
    pub source_value: u32,
    /// The slot of the output it scans in its lane's table.
    pub output: u16,
    pub requires_single_row: bool,
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct RegionAnalysis {
    pub stage_index: u32,
    pub region_index: u32,
    pub second_party_supported: bool,
    pub generated_valid: bool,
    pub direct_argmax: Vec<DirectArgmax>,
    pub skipped: Vec<u32>,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[repr(u8)]
pub enum ValueOrigin {
    Const = 0,
    Output = 1,
    ChannelTake = 2,
    ChannelRead = 3,
    #[default]
    OpResult = 4,
}

#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct LaunchValue {
    pub id: u32,
    pub source: ValueOrigin,
    pub dtype: Dtype,
    /// The output it reads, by name.
    pub output: Option<String>,
    #[cfg_attr(feature = "serde", serde(default))]
    pub lane: u32,
    pub channel: ChannelIndex,
    pub literal_bits: u32,
    pub shape: Vec<u32>,
}

impl Default for LaunchValue {
    fn default() -> LaunchValue {
        LaunchValue {
            id: 0,
            source: ValueOrigin::OpResult,
            dtype: Dtype::F32,
            output: None,
            lane: 0,
            channel: 0,
            literal_bits: 0,
            shape: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct LaunchOp {
    pub tag: u8,
    pub result_count: u16,
    pub result_id: u32,
    pub lit_dtype: Dtype,
    pub dtype: Dtype,
    pub pred_tag: u8,
    pub pred_payload: u32,
    pub rng_kind: RngKind,
    pub lit_bits: u32,
    pub channel: Option<ChannelIndex>,
    pub name_index: u32,
    pub imm: u32,
    pub imm2: u32,
    pub imm3: u32,
    pub args: Vec<u32>,
    pub shape: Vec<u32>,
}

impl LaunchOp {
    /// Every value the op reads, by the wire's rule ([`crate::wire::reads`]).
    pub fn reads(&self) -> impl Iterator<Item = u32> + '_ {
        crate::wire::reads(self.tag, &self.args, self.pred_payload)
    }

    /// The op this launch op is, its value ids the package's.
    #[must_use]
    pub fn to_op(&self) -> Option<crate::op::Op> {
        crate::wire::OpWire {
            tag: self.tag,
            chan: self.channel.map_or(-1, i64::from),
            name_idx: u16::try_from(self.name_index).ok()?,
            args: self.args.clone(),
            results: u32::from(self.result_count),
            imm: self.imm,
            imm2: self.imm2,
            imm3: self.imm3,
            pred_tag: self.pred_tag,
            pred_payload: self.pred_payload,
            lit_dtype: to_wire(self.lit_dtype)?,
            lit_bits: self.lit_bits,
            dtype: to_wire(self.dtype)?,
            shape: self.shape.clone(),
            kind: self.rng_kind as u8,
        }
        .to_op()
    }
}

impl Default for LaunchOp {
    fn default() -> LaunchOp {
        LaunchOp {
            tag: 0,
            result_count: 0,
            result_id: 0,
            lit_dtype: Dtype::F32,
            dtype: Dtype::F32,
            pred_tag: 0,
            pred_payload: 0,
            rng_kind: RngKind::Uniform,
            lit_bits: 0,
            channel: None,
            name_index: 0,
            imm: 0,
            imm2: 0,
            imm3: 0,
            args: Vec::new(),
            shape: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct LaunchChannel {
    pub id: ChannelIndex,
    pub capacity: u32,
    pub dtype: ChanDType,
    pub seeded: bool,
    pub host_role: HostRole,
    pub extern_dir: Option<ExternDir>,
    pub readiness: Option<Direction>,
    pub shape: Vec<u32>,
    pub extern_name: Vec<u8>,
}

impl Default for LaunchChannel {
    fn default() -> LaunchChannel {
        LaunchChannel {
            id: 0,
            capacity: 0,
            dtype: ChanDType::Concrete(Dtype::F32),
            seeded: false,
            host_role: HostRole::None,
            extern_dir: None,
            readiness: None,
            shape: Vec::new(),
            extern_name: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct LaunchPort {
    pub port: Port,
    pub is_const: bool,
    pub const_dtype: Dtype,
    pub channel: ChannelIndex,
    pub const_shape: Vec<u32>,
    pub const_data: Vec<u8>,
}

impl Default for LaunchPort {
    fn default() -> LaunchPort {
        LaunchPort {
            port: Port::EmbedTokens,
            is_const: false,
            const_dtype: Dtype::F32,
            channel: 0,
            const_shape: Vec::new(),
            const_data: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct LaunchPut {
    pub channel: ChannelIndex,
    pub value: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct LaunchStage {
    pub stage: Stage,
    pub ops: Vec<LaunchOp>,
    pub puts: Vec<LaunchPut>,
    pub takes: Vec<ChannelIndex>,
    pub reads: Vec<ChannelIndex>,
}

impl Default for LaunchStage {
    fn default() -> LaunchStage {
        LaunchStage {
            stage: Stage::Prologue,
            ops: Vec::new(),
            puts: Vec::new(),
            takes: Vec::new(),
            reads: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct LaunchRegion {
    pub kind: RegionKind,
    pub schedule: u8,
    pub nodes: Vec<u32>,
    pub inputs: Vec<u32>,
    pub outputs: Vec<u32>,
    pub sinks: Vec<LaunchPut>,
    #[cfg_attr(feature = "serde", serde(default))]
    pub row_value: Option<u32>,
    #[cfg_attr(feature = "serde", serde(default))]
    pub spent: Vec<u32>,
    #[cfg_attr(feature = "serde", serde(default))]
    pub row_alias: Option<u64>,
    #[cfg_attr(feature = "serde", serde(default))]
    pub order: Vec<u32>,
    #[cfg_attr(feature = "serde", serde(default))]
    pub splits_rows: bool,
    #[cfg_attr(feature = "serde", serde(default = "one"))]
    pub phases: u32,
    /// Values its kernels read in scratch past its inputs: the per-row and
    /// single values the chains it reads where they lie are computed from,
    /// held through its launch.
    #[cfg_attr(feature = "serde", serde(default))]
    pub holds: Vec<u32>,
    /// The reductions its streams fold as they read their rows, keeping
    /// only their second level's words ([`reduction_floats`]).
    #[cfg_attr(feature = "serde", serde(default))]
    pub folds: Vec<u32>,
}

#[cfg(feature = "serde")]
fn one() -> u32 {
    1
}

#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct LaunchPlanValue {
    pub dtype: Dtype,
    pub axes: Vec<Dimension>,
}

impl Default for LaunchPlanValue {
    fn default() -> LaunchPlanValue {
        LaunchPlanValue {
            dtype: Dtype::F32,
            axes: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct LaunchChannelRule {
    pub value: u32,
    pub local: u32,
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct StageNeeds {
    pub kernel_call: bool,
    pub page_mask: bool,
    pub lora: bool,
    pub grouped_valid: bool,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct LaunchStagePlan {
    pub signature_hash: u64,
    pub identity: u64,
    pub needs: StageNeeds,
    /// The slots one lane takes in the stage's output table, and all of them.
    pub output_slots: u32,
    pub output_pitch: u32,
    pub ops: Vec<LaunchOp>,
    pub source_ops: Vec<Vec<u32>>,
    pub value_types: Vec<LaunchPlanValue>,
    pub value_map: Vec<u32>,
    pub channel_bindings: Vec<u32>,
    pub names: Vec<String>,
    pub singleton: Vec<LaunchRegion>,
    pub fused: Vec<LaunchRegion>,
    pub used_extents: Vec<SymbolicExtent>,
    pub channel_rules: Vec<LaunchChannelRule>,
    pub error: String,
}

/// The values one fold of the canonical reduction takes in.
pub const REDUCE_CHUNK: u64 = 32;

/// The values the first level of a `width`-wide row's reduction leaves.
#[must_use]
pub const fn reduction_chunks(width: u64) -> u64 {
    width.div_ceil(REDUCE_CHUNK)
}

/// The values the second level of a `width`-wide row's reduction leaves: a
/// value a run of [`REDUCE_CHUNK`] first-level values.
#[must_use]
pub const fn reduction_runs(width: u64) -> u64 {
    reduction_chunks(reduction_chunks(width))
}

/// The floats an f32 reduction a stream folds over a `width`-wide row keeps
/// in a block's temporary arena: its second level, and room for the levels
/// above it (or a split row's two banks of it).
#[must_use]
pub const fn reduction_floats(width: u64) -> u64 {
    2 * reduction_runs(width)
}

/// The bytes a block of the generated region `region` keeps in its
/// temporary arena over rows at most `widest` wide.
#[must_use]
pub fn generated_temporary_bytes(
    plan: &LaunchStagePlan,
    region: &LaunchRegion,
    widest: u64,
) -> u64 {
    let (mut folded, mut floats, mut integers) = (0u64, 0u64, false);
    for (&node, op) in region
        .nodes
        .iter()
        .filter_map(|node| Some((node, plan.ops.get(*node as usize)?)))
    {
        if !matches!(
            op.tag,
            tags::REDUCE_SUM | tags::REDUCE_MAX | tags::REDUCE_MIN
        ) {
            continue;
        }
        let float = op
            .args
            .first()
            .and_then(|&value| plan.value_types.get(value as usize))
            .is_some_and(|value| crate::types::is_float(value.dtype));
        if float && region.folds.contains(&node) {
            folded += 1;
        } else if float {
            floats += 1;
        } else {
            integers = true;
        }
    }
    // A reduction a stream folds keeps its second level; one the block
    // reduces from a written row keeps its first (`ptir_canonical_reduce`).
    let streamed = 4u64
        .saturating_mul(reduction_floats(widest))
        .saturating_mul(folded)
        .saturating_add(
            4u64.saturating_mul(2 * reduction_chunks(widest))
                .saturating_mul(floats),
        );
    let folded = if integers {
        widest.saturating_mul(4)
    } else {
        0
    };
    streamed.max(folded)
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct LaunchPackage {
    pub values: Vec<LaunchValue>,
    pub channels: Vec<LaunchChannel>,
    pub ports: Vec<LaunchPort>,
    pub inputs: Vec<ChannelIndex>,
    pub names: Vec<String>,
    pub stages: Vec<LaunchStage>,
    pub plans: Vec<LaunchStagePlan>,
    pub fault_classes: Vec<FaultClass>,
}

/// The words an engine with no `bf16` guest dtype refuses a program by.
pub const NO_BF16: &str = "this engine has no bf16 guest dtype";

impl LaunchPackage {
    /// Whether the program takes the bf16 guest work.
    #[must_use]
    pub fn stores_bf16(&self) -> bool {
        self.plans
            .iter()
            .flat_map(|plan| &plan.ops)
            .any(|op| op.tag == tags::GUMBEL_ARGMAX)
            || self.values.iter().any(|value| value.dtype == Dtype::Bf16)
            || self
                .plans
                .iter()
                .flat_map(|plan| &plan.value_types)
                .any(|value| value.dtype == Dtype::Bf16)
            || self
                .channels
                .iter()
                .any(|channel| channel.dtype == ChanDType::Concrete(Dtype::Bf16))
            || self
                .ports
                .iter()
                .any(|port| port.const_dtype == Dtype::Bf16)
    }

    /// The refusal of an engine with no `bf16` guest dtype.
    pub fn refuse_bf16(&self) -> Result<(), String> {
        if self.stores_bf16() {
            Err(format!(
                "{NO_BF16}: the program stores a bf16 value or draws with gumbel_argmax \
                 (vocab-sized guest intermediates are bf16 by default), and this engine runs \
                 it once its guest runtime has both"
            ))
        } else {
            Ok(())
        }
    }

    #[must_use]
    pub fn plan_local(&self, global: u32) -> Option<(usize, Option<u32>)> {
        let mut base = 0u32;
        for (at, plan) in self.plans.iter().enumerate() {
            let width = u32::try_from(plan.value_map.len()).ok()?;
            if global < base + width {
                let original = (global - base) as usize;
                let mapped = plan.value_map[original];
                return Some((at, (mapped != u32::MAX).then_some(mapped)));
            }
            base += width;
        }
        None
    }
}
