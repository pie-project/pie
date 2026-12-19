use alloc::string::{String, ToString};
use alloc::vec::Vec;
use core::fmt::Write as _;

use eta_ir::op::tags;

use crate::codegen::op_view::{OpView, result_bases};
use crate::codegen::steps::{self, Call, Finish, Reduce, StepUniform};
pub use crate::codegen::steps::{REDUCE_LEVELS, SORT_ROUNDS, STEP_BYTES};
use crate::codegen::steps::{is_reduce, is_sort, reduce_levels, sort_rounds};
use crate::plan::{CompiledStage, Region};

pub const RUNTIME: &str = include_str!("../../runtime/wgsl/ptir_runtime.wgsl");

/// The pivot finish's 32-element block as [`RUNTIME`] spells it: its loads
/// then its stores, one line each.
fn pivot_block_spelled() -> String {
    let mut out = String::new();
    for k in 0..32 {
        let _ = writeln!(
            out,
            "        let v{k} = bitcast<f32>(hld(vals + t + {k}u));"
        );
    }
    for k in 0..32 {
        let _ = writeln!(
            out,
            "        hst(flags + t + {k}u, select(0u, 1u, excl < cut));"
        );
        let _ = writeln!(out, "        excl = excl + v{k};");
    }
    out
}

/// The same block as a loop: each element loaded, its flag stored and its
/// mass added in turn, the same additions in the same order.
const PIVOT_BLOCK_ROLLED: &str = "        for (var k : u32 = 0u; k < PIVOT_UNROLL; k = k + 1u) {
          let v = bitcast<f32>(hld(vals + t + k));
          hst(flags + t + k, select(0u, 1u, excl < cut));
          excl = excl + v;
        }
";

/// `source` with the pivot finish's block rolled, as the tab's runtime has
/// it: a native test compares the two forms through this.
pub fn roll_pivot(source: &str) -> String {
    source.replacen(&pivot_block_spelled(), PIVOT_BLOCK_ROLLED, 1)
}

/// The runtime a step's module carries on this target: [`RUNTIME`], but in
/// the tab with the pivot finish's block rolled, which SwiftShader in Chrome
/// otherwise grew past 11 GiB compiling. Native drivers take it as spelled.
fn runtime() -> alloc::borrow::Cow<'static, str> {
    if cfg!(target_arch = "wasm32") {
        alloc::borrow::Cow::Owned(roll_pivot(RUNTIME))
    } else {
        alloc::borrow::Cow::Borrowed(RUNTIME)
    }
}

pub const WORKGROUP: u32 = 256;

/// Words the runtime's one-row select keeps just below the temporary area
/// (`SEL_WORDS` in the runtime), which a scratch layout must leave free;
/// and a row's state in the temporary area of the select of every row
/// ([`steps::Ladder::SelectRows`]).
pub const SELECT_WORDS: u32 = 10320;

/// The workgroups a row's select spreads over at most (`SEL_GROUPS`).
pub const SELECT_GROUPS: u64 = 32;

/// The bytes the runtime keeps in a lane's temporary area while it runs a
/// node of `tag` whose first argument holds `len` elements in `rows` rows,
/// as its cells lay them: a sort, a top-k or a pivot two buffers of two
/// words an element of that argument (`sort_cell`; a pivot's `pivot_*`
/// lie within them), a reduction two buffers of two words a group of each
/// row its first level leaves (`tmp_v`; [`steps::FIRST_PARTS`], or the row's
/// elements if fewer), any other node none. Saturates past a
/// `u64`, which no scratch holds.
#[must_use]
pub const fn temporary_bytes(tag: u8, len: u64, rows: u64) -> u64 {
    if is_sort(tag) {
        len.saturating_mul(16)
    } else if is_reduce(tag) {
        let rows = if rows == 0 { 1 } else { rows };
        let row = len / rows;
        rows.saturating_mul(if row < steps::FIRST_PARTS {
            row
        } else {
            steps::FIRST_PARTS
        })
        .saturating_mul(16)
    } else {
        0
    }
}

/// Whether a node of `tag` may run the one-row select, which keeps its
/// state in the [`SELECT_WORDS`] just below the temporary area (`sel_at`):
/// a pivot's select ladder, and a one-row top-k's.
#[must_use]
pub const fn selects(tag: u8) -> bool {
    tag == tags::PIVOT_THRESHOLD || tag == tags::TOP_K
}

const BARRIER: &str = "  storageBarrier();\n";

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Refused {
    EntryName(String),
    Op { tag: u8, name: &'static str },
    NodeOutOfRange(u32),
}

impl core::fmt::Display for Refused {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::EntryName(name) => {
                write!(f, "`{name}` is not a WGSL identifier")
            }
            Self::Op { tag, name } => write!(
                f,
                "this backend emits no WGSL for `{name}` (tag {tag:#04x}), and a guest pass \
                 runs on the device whole or not at all"
            ),
            Self::NodeOutOfRange(node) => {
                write!(
                    f,
                    "the region names node {node}, which the stage does not have"
                )
            }
        }
    }
}

#[must_use]
pub fn emits(tag: u8) -> bool {
    matches!(
        tag,
        tags::EXP
            | tags::LOG
            | tags::NEG
            | tags::RECIP
            | tags::SIN
            | tags::COS
            | tags::SQRT
            | tags::RSQRT
            | tags::ABS
            | tags::SIGN
            | tags::CAST
            | tags::ADD
            | tags::SUB
            | tags::MUL
            | tags::DIV
            | tags::REM
            | tags::MAX_ELEM
            | tags::MIN_ELEM
            | tags::GT
            | tags::GE
            | tags::EQ
            | tags::NE
            | tags::LT
            | tags::LE
            | tags::AND
            | tags::OR
            | tags::NOT
            | tags::SELECT
            | tags::REDUCE_SUM
            | tags::REDUCE_MAX
            | tags::REDUCE_MIN
            | tags::REDUCE_ARGMAX
            | tags::GUMBEL_ARGMAX
            | tags::CUMSUM
            | tags::CUMPROD
            | tags::BROADCAST
            | tags::RESHAPE
            | tags::TRANSPOSE
            | tags::GATHER
            | tags::GATHER_ROW
            | tags::SCATTER_ADD
            | tags::SCATTER_SET
            | tags::IOTA
            | tags::MASK_APPLY_PACKED
            | tags::CAUSAL_MASK
            | tags::SLIDING_WINDOW_MASK
            | tags::SINK_WINDOW_MASK
            | tags::RNG
            | tags::RNG_KEYED
            | tags::CONST
            | tags::KERNEL_CALL
            | tags::SINK_CALL
            | tags::SORT_DESC
            | tags::TOP_K
            | tags::PIVOT_THRESHOLD
            | tags::MATMUL
    )
}

#[must_use]
pub fn is_boundary(tag: u8) -> bool {
    if tag == tags::OUTPUT {
        return true;
    }
    eta_ir::op::spec(tag).is_some_and(|row| row.family == eta_ir::op::Family::Channel)
}

/// The nodes of `plan` its WGSL launches, in the order it runs them: every
/// op but a boundary one (the host stages or reads its value), a reshape
/// its source covers (its result is its source's bytes), and one whose
/// result is read where it lies ([`crate::codegen::wgsl_rows`]).
#[must_use]
pub fn launched_nodes(plan: &crate::codegen::launch::LaunchStagePlan) -> Vec<u32> {
    let fusion = crate::codegen::wgsl_analysis::analyze_stage(plan);
    let rows = crate::codegen::wgsl_rows::Rows::of(plan);
    plan.ops
        .iter()
        .enumerate()
        .filter(|&(at, op)| !is_boundary(op.tag) && fusion.emits_node(at) && !rows.computes(at))
        .map(|(at, _)| at as u32)
        .collect()
}

// A compiler builds everything an entry point reaches, per pipeline, so each
// step names its op rather than calling the shared switch: natively that cuts
// a stage's build from minutes to seconds, and SwiftShader in Chrome compiled
// the shared switch per pipeline too, its GPU process growing to 11 GiB on
// the first before it was killed.
fn specialize() -> bool {
    true
}

fn step_call(at: usize, tag: u8) -> String {
    if !specialize() {
        return alloc::format!("ptir_step({at}u)");
    }
    let p = alloc::format!("{at}u");
    match tag {
        0x01..=0x0B => alloc::format!("map_unary({p}, {}u)", tag - 0x01),
        0x10..=0x15 => alloc::format!("bin_arith({p}, {}u)", tag - 0x10),
        0x1F => alloc::format!("bin_arith({p}, 6u)"),
        0x16..=0x1B => alloc::format!("cmp_op({p}, {}u)", tag - 0x16),
        0x1C..=0x1E => alloc::format!("logic_op({p}, {}u)", tag - 0x1C),
        0x20 => alloc::format!("op_select({p})"),
        0x40 => alloc::format!("op_cumulative({p}, false)"),
        0x41 => alloc::format!("op_cumulative({p}, true)"),
        0x38 => alloc::format!("op_broadcast({p})"),
        0x39 | 0xA1 => alloc::format!("op_copy({p})"),
        0x3A => alloc::format!("op_transpose({p})"),
        0x60 => alloc::format!("op_gather({p})"),
        0x61 => alloc::format!("op_gather_row({p})"),
        0x62 => alloc::format!("op_scatter({p}, true)"),
        0x63 => alloc::format!("op_scatter({p}, false)"),
        0x64 => alloc::format!("op_iota({p})"),
        0x65 => alloc::format!("op_mask_apply({p})"),
        0x66..=0x68 => alloc::format!("op_struct_mask({p}, {}u)", tag - 0x66),
        0x70 => alloc::format!("op_rng({p}, false)"),
        0x71 => alloc::format!("op_rng({p}, true)"),
        0x50 => alloc::format!("op_sort_desc_finish({p})"),
        0x51 => alloc::format!("op_top_k_finish({p})"),
        0x58 => alloc::format!("op_pivot_finish({p})"),
        0x55 => alloc::format!("op_matmul({p})"),
        0x81 => alloc::format!("op_const({p})"),
        _ => alloc::format!("ptir_step({p})"),
    }
}

fn reduce_kind(tag: u8) -> Option<&'static str> {
    match tag {
        tags::REDUCE_SUM => Some("RED_SUM"),
        tags::REDUCE_MAX => Some("RED_MAX"),
        tags::REDUCE_MIN => Some("RED_MIN"),
        tags::REDUCE_ARGMAX => Some("RED_ARGMAX"),
        tags::GUMBEL_ARGMAX => Some("RED_GUMBEL"),
        _ => None,
    }
}

fn reduce_level_call(at: usize, tag: u8, level: u32) -> String {
    if !specialize() {
        return alloc::format!("ptir_reduce_level({at}u, {level}u)");
    }
    match reduce_kind(tag) {
        Some(kind) => alloc::format!("op_reduce_level({at}u, {kind}, {level}u)"),
        None => alloc::format!("ptir_reduce_level({at}u, {level}u)"),
    }
}

fn reduce_finish_call(at: usize, tag: u8) -> String {
    if !specialize() {
        return alloc::format!("ptir_reduce_finish({at}u)");
    }
    match reduce_kind(tag) {
        Some(kind) => alloc::format!("op_reduce_finish({at}u, {kind})"),
        None => alloc::format!("ptir_reduce_finish({at}u)"),
    }
}

fn emit_op(body: &mut String, at: usize, tag: u8, rounds: u32, levels: u32) {
    if is_sort(tag) {
        let _ = writeln!(body, "  ptir_sort_seed({at}u);");
        body.push_str(BARRIER);
        for round in 0..rounds {
            let _ = writeln!(body, "  ptir_sort_round({at}u, {round}u);");
            body.push_str(BARRIER);
        }
        let _ = writeln!(body, "  ptir_sort_pre({at}u);");
        body.push_str(BARRIER);
        let _ = writeln!(body, "  {};", step_call(at, tag));
        body.push_str(BARRIER);
        let _ = writeln!(body, "  ptir_pivot_pack({at}u);");
    } else if is_reduce(tag) {
        for level in 0..levels {
            let _ = writeln!(body, "  {};", reduce_level_call(at, tag, level));
            body.push_str(BARRIER);
        }
        let _ = writeln!(body, "  {};", reduce_finish_call(at, tag));
    } else {
        let _ = writeln!(body, "  {};", step_call(at, tag));
    }
    body.push_str(BARRIER);
}

pub const ENTRY_MARKER: &str = "// ---- the entry point ----";

fn wrap(entry_name: &str, body: &str) -> String {
    let runtime = runtime();
    let mut source = String::with_capacity(runtime.len() + body.len() + 256);
    source.push_str(&runtime);
    source.push('\n');
    source.push_str(ENTRY_MARKER);
    source.push_str("\n\n@compute @workgroup_size(");
    let _ = write!(source, "{WORKGROUP}");
    source.push_str(")\nfn ");
    source.push_str(entry_name);
    source.push_str("(@builtin(local_invocation_id) lid : vec3<u32>) {\n  tid = lid.x;\n");
    let _ = writeln!(source, "  lanes = {WORKGROUP}u;");
    source.push_str("  sel_lt = lid.x;\n  sel_group = 0u;\n  sel_groups = 1u;\n");
    source.push_str(body);
    source.push_str("}\n");
    source
}

fn valid_identifier(name: &str) -> bool {
    let mut chars = name.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    if !(first.is_ascii_alphabetic() || first == '_') {
        return false;
    }
    if name.starts_with("__") {
        return false;
    }
    chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

pub fn emit_region(
    entry_name: &str,
    stage: &CompiledStage,
    region: &Region,
) -> Result<String, Refused> {
    if !valid_identifier(entry_name) {
        return Err(Refused::EntryName(entry_name.to_string()));
    }
    let ops: Vec<OpView> = OpView::of_all(&stage.normalized.ops);
    let _ = result_bases(&ops);

    let mut body = String::new();
    for &node in &region.nodes {
        let at = node.index();
        let op = ops.get(at).ok_or(Refused::NodeOutOfRange(at as u32))?;
        if !emits(op.tag) {
            return Err(Refused::Op {
                tag: op.tag,
                name: eta_ir::op::spec(op.tag).map_or("?", |row| row.name),
            });
        }
        emit_op(&mut body, at, op.tag, SORT_ROUNDS, REDUCE_LEVELS);
    }

    Ok(wrap(entry_name, &body))
}

pub fn emit_launch_stage(
    entry_name: &str,
    plan: &crate::codegen::launch::LaunchStagePlan,
) -> Result<String, Refused> {
    if !valid_identifier(entry_name) {
        return Err(Refused::EntryName(entry_name.to_string()));
    }
    let mut body = String::new();
    for at in launched_nodes(plan) {
        let at = at as usize;
        let op = &plan.ops[at];
        if !emits(op.tag) {
            return Err(Refused::Op {
                tag: op.tag,
                name: eta_ir::op::spec(op.tag).map_or("?", |row| row.name),
            });
        }
        emit_op(
            &mut body,
            at,
            op.tag,
            sort_rounds(plan, at),
            reduce_levels(plan, at),
        );
    }
    Ok(wrap(entry_name, &body))
}

/// One dispatch of a stepwise stage: call `call` of [`step_calls`] (the
/// closed set, [`steps`]) on node `node` at `rung`, with `selector`. The
/// call reads all three from the step's uniform ([`STEP_BINDING`]), so its
/// pipeline names no program: every pipeline a stage can dispatch is one of
/// [`step_calls`], and a backend builds them all before it serves.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Step {
    /// What the step is, for a reader: the prefix, the node and the rung.
    pub entry: String,
    pub node: u32,
    /// Its call's index in [`step_calls`].
    pub call: u32,
    pub rung: u32,
    pub selector: u32,
}

impl Step {
    /// What the step's uniform holds.
    #[must_use]
    /// The step's uniform, its node's temporary area at word `area` of the
    /// stage's heap as the bind lays it.
    pub fn uniform(&self, area: u32) -> StepUniform {
        StepUniform {
            node: self.node,
            rung: self.rung,
            selector: self.selector,
            area,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Stepwise {
    pub steps: Vec<Step>,
}

/// The version of what the stepwise emitter writes ([`step_calls`],
/// [`step_module`], [`emit_launch_steps`]): it moves with the emitted bytes,
/// pinned beside the other emitters' in `tests/eta_compiler/emitter_version.rs`.
/// 1: every step a call of the closed set, reading its node, rung and
/// selector from a uniform; before, each stage one module with its nodes
/// spelled in.
/// 3: every heap, descriptor, offset and op-param access is bounded by its
/// stage's cfg (the heap's words, its values, its ops), indices read from
/// the heap by their own bounds, and a refused access writes the runtimes'
/// fault status (state 3, `OUT_OF_BOUNDS`, the index, the limit).
/// 4: a step reads its tables, status and heap at the bases its record
/// states, in the two pool segments a backend binds whole (the instance's
/// slots, its heap), and its config from its config table: one bind group
/// serves every instance whose slots and heap share two segments.
/// 5: a node keeps its temporaries in an area of its own, at the heap word
/// its step's record carries (`pie_step.area`), in place of the stage's one
/// area its config table named.
/// 6: a reshape that covers its source is read as its source whatever the
/// stage's channel slots number, and launches nothing.
/// 7: `bf16` values (`DT_BF16`, wire tag 5): loaded a half of a word,
/// computed in f32, and stored rounded to nearest even a word at a time,
/// an invocation owning both elements of every word it writes.
/// 8: `gumbel_argmax` (`RED_GUMBEL`): a reduce ladder whose first level
/// makes each Gumbel-perturbed lane in f32 from the logits, the keep mask,
/// the scale and the keyed rng, with no noise row.
/// 9: a `gumbel_argmax`'s first level folds 8 lanes a job, not 32
/// (`red_fan0`), so its hashes spread over four times the invocations.
/// 10: a `gumbel_argmax` lane multiplies its logit by the op's `scale`
/// (the temperature's reciprocal) where it divided by a divisor.
/// 11: a one-row `top_k` takes the select ladder (`sel_top_k`), and every
/// NaN test reads the value's bits (`f32_is_nan`): the compiler took `x != x`
/// as false, so the sort keyed NaN first.
/// 12: the runtime's max / min combines (`cmax`, `cmin`) and the pivot's
/// monotone test read NaN off its bits too (`f32_is_nan`).
/// 13: every function that returns a value ends on a return statement
/// after its switch or if chain (FXC, which wgpu's DX12 path compiles
/// through, sees no other way out of a switch whose cases all return).
/// 14: the stepwise modules as emitted since the distributed-serving merge
/// (a01199c32), which changed their text without a bump.
/// 15: values read where they lie (`wgsl_rows`): every load through the
/// chain table, and the seat at group 1.
/// 16: a top-k of every row selects each row on its own
/// (`Ladder::SelectRows`, the `rows_*` steps).
/// 17: a reduction's first level leaves `steps::FIRST_PARTS` partials a
/// row, each run of the row a workgroup's job (`red_level0`), every kind's:
/// not one per 32 elements (a `gumbel_argmax`'s 8).
pub const WGSL_STEP_EMITTER_VERSION: u16 = 17;

/// The binding of the record a step module reads its node, rung, selector
/// and bases from ([`StepUniform`]), beside the runtime's (0, 1 and 4): a
/// backend binds each step's at its own dynamic offset.
pub const STEP_BINDING: u32 = 6;

const NODE: &str = "pie_step.node";
const RUNG: &str = "pie_step.rung";
const SELECTOR: &str = "pie_step.selector";

/// The ops this backend steps: every one it emits but a boundary op.
fn stepped(tag: u8) -> bool {
    emits(tag) && !is_boundary(tag)
}

/// The closed set's calls, in [`step_calls`]' order.
fn calls() -> Vec<Call> {
    steps::calls_of(stepped)
}

/// The jobs call `call` of [`step_calls`] runs at `rung` over its node's
/// first operand (`len` elements in `rows` rows): its grid-stride loop's
/// bound, where that is not the operand's length. A reduction's level runs
/// a job a group of `fan` inputs it folds (`op_reduce_level`: `rows *
/// n_out`), and its finish a job a row (`op_reduce_finish`). `None` for a
/// call whose loop bound is its widest value's length, which a stage's grid
/// is already sized by. The WGSL these mirror is pinned
/// (`the_job_counts_mirror_the_runtime`): a change there fails that test.
#[must_use]
pub fn step_jobs(call: u32, rung: u32, len: u32, rows: u32) -> Option<u64> {
    let rows = rows.max(1);
    let row = len / rows;
    match calls().get(call as usize)? {
        // The first level a workgroup a job (`red_level0`): a row's
        // `FIRST_PARTS` runs.
        Call::ReduceLevel(_) if rung == 0 => {
            if row <= 1 {
                return Some(0);
            }
            Some(u64::from(rows) * u64::from(row).min(steps::FIRST_PARTS) * u64::from(WORKGROUP))
        }
        Call::ReduceLevel(_) => {
            // `red_n_in`: the row folded by each level below this one.
            let mut n_in = u64::from(row);
            for level in 0..rung {
                n_in = if level == 0 {
                    n_in.min(steps::FIRST_PARTS)
                } else {
                    n_in.div_ceil(32)
                };
            }
            if n_in <= 1 {
                return Some(0);
            }
            Some(u64::from(rows) * n_in.div_ceil(32))
        }
        Call::ReduceFinish(_) => Some(u64::from(rows)),
        // Every row's select across `SEL_GROUPS` workgroups a row, as many
        // as the grid holds: each step of the ladder on one grid, so each
        // reckons a row's groups alike (`rows_groups` in the runtime).
        Call::RowsHist | Call::RowsPick | Call::RowsTally | Call::RowsPlace | Call::RowsTop => {
            Some(u64::from(rows) * SELECT_GROUPS * u64::from(WORKGROUP))
        }
        _ => None,
    }
}

fn reduce_name(reduce: Reduce) -> &'static str {
    match reduce {
        Reduce::Sum => "RED_SUM",
        Reduce::Max => "RED_MAX",
        Reduce::Min => "RED_MIN",
        Reduce::Argmax => "RED_ARGMAX",
        Reduce::GumbelArgmax => "RED_GUMBEL",
    }
}

/// `call` in WGSL: the runtime function it runs, on the uniform's node,
/// rung and selector. Where the ops are not named (Dawn, which reuses the
/// compile of the runtime's switch), a call that runs one op's step runs
/// the switch instead.
fn call_text(call: Call) -> String {
    let (p, k, j) = (NODE, RUNG, SELECTOR);
    let flag = |name: &str| alloc::format!("{name}({p}, {j} != 0u)");
    let named = specialize();
    let body = match call {
        Call::ReduceLevel(reduce) if named => {
            alloc::format!("op_reduce_level({p}, {}, {k})", reduce_name(reduce))
        }
        Call::ReduceLevel(_) => alloc::format!("ptir_reduce_level({p}, {k})"),
        Call::ReduceFinish(reduce) if named => {
            alloc::format!("op_reduce_finish({p}, {})", reduce_name(reduce))
        }
        Call::ReduceFinish(_) => alloc::format!("ptir_reduce_finish({p})"),
        Call::SortSeed { .. } => alloc::format!("ptir_sort_seed({p})"),
        Call::SortRound { .. } => alloc::format!("ptir_sort_round({p}, {k})"),
        Call::SortPre { .. } => alloc::format!("ptir_sort_pre({p})"),
        Call::PivotPack { .. } => alloc::format!("ptir_pivot_pack({p})"),
        Call::SelInit => alloc::format!("sel_init({p})"),
        Call::SelHist => alloc::format!("sel_hist({p}, {k})"),
        Call::SelPick => alloc::format!("sel_pick({p}, {k})"),
        Call::SelRankMask => alloc::format!("sel_rank_mask({p})"),
        Call::SelTally => alloc::format!("sel_tally({p})"),
        Call::SelPlace => alloc::format!("sel_place({p})"),
        Call::SelWalk => alloc::format!("sel_walk({p})"),
        Call::SelTopK => alloc::format!("sel_top_k({p})"),
        Call::RowsHist => alloc::format!("rows_hist({p}, {k})"),
        Call::RowsPick => alloc::format!("rows_pick({p}, {k})"),
        Call::RowsTally => alloc::format!("rows_tally({p})"),
        Call::RowsPlace => alloc::format!("rows_place({p})"),
        Call::RowsTop => alloc::format!("rows_top({p})"),
        Call::RowsFinish => alloc::format!("rows_finish({p})"),
        _ if !named => alloc::format!("ptir_step({p})"),
        Call::Unary => alloc::format!("map_unary({p}, {j})"),
        Call::Arith => alloc::format!("bin_arith({p}, {j})"),
        Call::Compare => alloc::format!("cmp_op({p}, {j})"),
        Call::Logic => alloc::format!("logic_op({p}, {j})"),
        Call::Select => alloc::format!("op_select({p})"),
        Call::Cumulative => flag("op_cumulative"),
        Call::Broadcast => alloc::format!("op_broadcast({p})"),
        Call::Copy => alloc::format!("op_copy({p})"),
        Call::Transpose => alloc::format!("op_transpose({p})"),
        Call::Gather => alloc::format!("op_gather({p})"),
        Call::GatherRow => alloc::format!("op_gather_row({p})"),
        Call::Scatter => flag("op_scatter"),
        Call::Iota => alloc::format!("op_iota({p})"),
        Call::MaskApply => alloc::format!("op_mask_apply({p})"),
        Call::StructMask => alloc::format!("op_struct_mask({p}, {j})"),
        Call::Rng => flag("op_rng"),
        Call::Matmul => alloc::format!("op_matmul({p})"),
        Call::Const => alloc::format!("op_const({p})"),
        Call::Finish { finish, .. } => match finish {
            Finish::SortDesc => alloc::format!("op_sort_desc_finish({p})"),
            Finish::TopK => alloc::format!("op_top_k_finish({p})"),
            Finish::Pivot => alloc::format!("op_pivot_finish({p})"),
        },
    };
    let guarded = matches!(
        call,
        Call::SortSeed { guarded: true }
            | Call::SortRound { guarded: true }
            | Call::SortPre { guarded: true }
            | Call::Finish { guarded: true, .. }
            | Call::PivotPack { guarded: true }
    );
    if guarded {
        // The ladder runs only for a row the select handed over.
        alloc::format!("  if (sel_ladder_idle()) {{ return; }}\n  {body};\n")
    } else {
        alloc::format!("  {body};\n")
    }
}

/// Every call a stepwise stage can dispatch, each once, in WGSL: the steps
/// of every ladder of every op this backend emits ([`steps::calls_of`]). A
/// stage's steps index it, so the pipelines a shell builds from it are
/// every one a guest program can run.
#[must_use]
pub fn step_calls() -> Vec<String> {
    calls().into_iter().map(call_text).collect()
}

/// The module of call `call` of [`step_calls`]: the runtime, the step's
/// uniform, and one entry point, `entry`, that runs the call across the
/// whole grid.
#[must_use]
pub fn step_module(entry: &str, call: &str) -> String {
    let runtime = runtime();
    let mut source = String::with_capacity(runtime.len() + 1024);
    source.push_str(&runtime);
    source.push('\n');
    // The words [`StepUniform::bytes`] lays.
    source.push_str(
        "struct PieStep {\n  node : u32,\n  rung : u32,\n  selector : u32,\n  area : u32,\n  \
         status_base : u32,\n  descs_base : u32,\n  params_base : u32,\n  offs_base : u32,\n  \
         cfg_base : u32,\n  heap_base : u32,\n  pad1 : u32,\n  pad2 : u32,\n}\n",
    );
    let _ = writeln!(
        source,
        "@group(0) @binding({STEP_BINDING}) var<uniform> pie_step : PieStep;"
    );
    source.push_str(ENTRY_MARKER);
    source.push('\n');
    wrap_step(&mut source, entry, call);
    source
}

/// `call` as one step's own text: what it runs, spelled with its node,
/// rung and selector in place of the uniform's reads.
#[must_use]
pub fn spelled(call: &str, step: &Step) -> String {
    let flag = if step.selector != 0 { "true" } else { "false" };
    call.replace(NODE, &alloc::format!("{}u", step.node))
        .replace(&alloc::format!("{SELECTOR} != 0u"), flag)
        .replace(SELECTOR, &alloc::format!("{}u", step.selector))
        .replace(RUNG, &alloc::format!("{}u", step.rung))
}

fn wrap_step(source: &mut String, entry_name: &str, call: &str) {
    source.push_str("\n@compute @workgroup_size(");
    let _ = write!(source, "{WORKGROUP}");
    source.push_str(")\nfn ");
    source.push_str(entry_name);
    source.push_str(
        "(@builtin(global_invocation_id) gid : vec3<u32>,\n   \
         @builtin(local_invocation_id) lid : vec3<u32>,\n   \
         @builtin(workgroup_id) wid : vec3<u32>,\n   \
         @builtin(num_workgroups) grid : vec3<u32>) {\n  tid = gid.x;\n",
    );
    let _ = writeln!(source, "  lanes = grid.x * {WORKGROUP}u;");
    source.push_str("  sel_lt = lid.x;\n  sel_group = wid.x;\n  sel_groups = grid.x;\n");
    // The step's bases, its heap bound ([`RUNTIME`]'s `hld` / `hst`) and
    // its node's temporary area's first word, read once: the area from the
    // record, as uniform as the node, with no table load ahead of it.
    source.push_str(
        "  b_status = pie_step.status_base;\n  b_descs = pie_step.descs_base;\n  \
         b_params = pie_step.params_base;\n  b_offs = pie_step.offs_base;\n  \
         b_heap = pie_step.heap_base;\n  \
         lim_heap = tables[pie_step.cfg_base + CFG_HEAP_WORDS];\n  \
         tmp_base = pie_step.area;\n  \
         b_cfg = pie_step.cfg_base;\n  \
         b_chain = select(0u, b_params + tables[b_cfg + CFG_OP_COUNT] * PARAM_WORDS, \
         tables[b_cfg + CFG_CHAINS] != 0u);\n",
    );
    source.push_str(call);
    source.push_str("  heap_flush();\n}\n");
}

/// `plan`'s launches as steps of the closed set; a node no call serves is
/// refused by its op's name.
pub fn emit_launch_steps(
    prefix: &str,
    plan: &crate::codegen::launch::LaunchStagePlan,
) -> Result<Stepwise, Refused> {
    if !valid_identifier(prefix) {
        return Err(Refused::EntryName(prefix.to_string()));
    }
    let calls = calls();
    let mut out = Vec::new();
    for at in launched_nodes(plan) {
        let at = at as usize;
        let op = &plan.ops[at];
        let refused = || Refused::Op {
            tag: op.tag,
            name: eta_ir::op::spec(op.tag).map_or("?", |row| row.name),
        };
        if !emits(op.tag) {
            return Err(refused());
        }
        let ladder = steps::ladder_of(plan, at, op.tag);
        for step in steps::steps_of(op.tag, ladder).ok_or_else(refused)? {
            let index = calls
                .iter()
                .position(|listed| *listed == step.call)
                .ok_or_else(refused)?;
            out.push(Step {
                entry: alloc::format!("{prefix}_{at}_{}", step.suffix),
                node: at as u32,
                call: index as u32,
                rung: step.rung,
                selector: step.selector,
            });
        }
    }
    Ok(Stepwise { steps: out })
}

#[cfg(test)]
mod tests {
    use super::{RUNTIME, emits};
    use alloc::format;
    use eta_ir::op::OP_TABLE;

    #[test]
    fn every_emitted_tag_has_a_runtime_arm() {
        for row in OP_TABLE {
            let arm = format!("case {:#04X}u:", row.tag).replace("0X", "0x");
            let armed =
                RUNTIME.contains(&arm) || RUNTIME.contains(&arm.to_uppercase().replace("0X", "0x"));
            assert_eq!(
                emits(row.tag),
                armed,
                "`{}` (tag {:#04x}): emits() says {}, the runtime says {}",
                row.name,
                row.tag,
                emits(row.tag),
                armed
            );
        }
    }
}

#[cfg(test)]
mod stepwise_tests {
    use super::{
        ENTRY_MARKER, RUNTIME, Stepwise, emit_launch_stage, emit_launch_steps, spelled, step_calls,
        step_module,
    };
    use crate::codegen::launch::{LaunchOp, LaunchPlanValue, LaunchStagePlan};
    use crate::plan::Dimension;
    use alloc::string::{String, ToString};
    use alloc::vec;
    use alloc::vec::Vec;
    use eta_ir::op::tags;
    use eta_ir::types::Dtype;

    fn value(dims: &[Dimension]) -> LaunchPlanValue {
        LaunchPlanValue {
            dtype: Dtype::F32,
            axes: dims.to_vec(),
        }
    }

    fn op(tag: u8, result_id: u32, args: &[u32]) -> LaunchOp {
        LaunchOp {
            tag,
            result_count: 1,
            result_id,
            args: args.to_vec(),
            ..LaunchOp::default()
        }
    }

    fn plan(ops: Vec<LaunchOp>, values: Vec<LaunchPlanValue>) -> LaunchStagePlan {
        LaunchStagePlan {
            ops,
            value_types: values,
            ..LaunchStagePlan::default()
        }
    }

    fn calls(source: &str) -> Vec<String> {
        source
            .split_once(ENTRY_MARKER)
            .map_or(source, |(_, after)| after)
            .lines()
            .filter_map(|line| {
                let line = line.trim();
                [
                    "ptir_",
                    "op_",
                    "map_unary(",
                    "bin_arith(",
                    "cmp_op(",
                    "logic_op(",
                ]
                .iter()
                .any(|head| line.starts_with(head))
                .then(|| line.to_string())
            })
            .collect()
    }

    /// What `many`'s steps run, each with its node and rung spelled in.
    fn run(many: &Stepwise) -> String {
        let calls = step_calls();
        many.steps
            .iter()
            .map(|step| spelled(&calls[step.call as usize], step))
            .collect()
    }

    /// Every op the guest IR carries is refused at admission (this backend
    /// emits no WGSL for it), a boundary the host serves, or has a call of
    /// the closed set for every step of every ladder it can take; where the
    /// ops are named, none of those calls is the runtime's whole switch, a
    /// driver's seconds for every op at once. The negative control: a set
    /// short of any one call fails.
    #[test]
    fn the_closed_set_holds_every_step_of_every_op() {
        use eta_ir::op::OP_TABLE;
        let calls = super::calls();
        assert_eq!(super::steps::unlisted(&calls, super::stepped), None);
        let stepped = OP_TABLE
            .iter()
            .filter(|row| super::stepped(row.tag))
            .count();
        assert!(stepped > 40, "{stepped} ops take steps");
        if super::specialize() {
            for call in step_calls() {
                assert!(
                    !call.contains("ptir_step("),
                    "`{}` is the whole switch",
                    call.trim()
                );
            }
        }
        for gone in 0..calls.len() {
            let mut short = calls.clone();
            let call = short.remove(gone);
            assert!(
                super::steps::unlisted(&short, super::stepped).is_some(),
                "the set without {call:?} still passes"
            );
        }
    }

    #[test]
    fn wgsl_1_every_case() {
        the_two_shapes_sequence_the_same_calls();
        a_stepwise_entry_point_carries_no_barrier();
    }

    fn the_two_shapes_sequence_the_same_calls() {
        let stage = plan(
            vec![
                op(tags::IOTA, 0, &[]),
                op(tags::EXP, 1, &[0]),
                op(tags::REDUCE_SUM, 2, &[1]),
                op(tags::SORT_DESC, 3, &[1]),
                op(tags::DIV, 4, &[1, 2]),
            ],
            (0..5)
                .map(|_| value(&[Dimension::Static(64)]))
                .collect::<Vec<_>>(),
        );

        let one = emit_launch_stage("whole", &stage).expect("the one-workgroup shape emits");
        let many = emit_launch_steps("step", &stage).expect("the stepwise shape emits");

        assert_eq!(
            calls(&one),
            calls(&run(&many)),
            "the two shapes ask the runtime for different work"
        );
        assert_eq!(
            many.steps.len(),
            calls(&run(&many)).len(),
            "every step is one dispatch of one call"
        );
    }

    fn a_stepwise_entry_point_carries_no_barrier() {
        let stage = plan(
            vec![op(tags::IOTA, 0, &[]), op(tags::REDUCE_SUM, 1, &[0])],
            vec![
                value(&[Dimension::Static(64)]),
                value(&[Dimension::Static(1)]),
            ],
        );
        let many = emit_launch_steps("s", &stage).expect("emits");
        let calls = step_calls();
        for step in &many.steps {
            let module = step_module("s", &calls[step.call as usize]);
            assert!(
                !module[RUNTIME.len()..].contains("Barrier("),
                "a stepwise entry point must not pretend a barrier orders the grid"
            );
        }
        assert!(
            emit_launch_stage("whole", &stage)
                .expect("emits")
                .contains("storageBarrier()"),
            "the one-workgroup shape still orders its steps in the shader"
        );
    }

    /// The select of every row reads the workgroup and the grid only through
    /// `rows_grid` (a `workgroupUniformLoad` of each): a private variable's
    /// load is not uniform to WGSL's uniformity analysis, so a barrier under
    /// a loop bounded by one is refused by a strict compiler (the browser's)
    /// over the whole runtime, which every step module carries.
    #[test]
    fn the_select_of_every_row_bounds_its_barriers_uniformly() {
        let mut functions = 0;
        for function in RUNTIME.split("\nfn ").skip(1) {
            let name = function.split('(').next().unwrap_or_default();
            if !name.starts_with("rows_") || name == "rows_grid" {
                continue;
            }
            functions += 1;
            let body = function.split("\n}\n").next().unwrap_or_default();
            for private in ["sel_group", "sel_groups"] {
                let reads = body.match_indices(private).any(|(at, _)| {
                    !body[at + private.len()..]
                        .starts_with(|c: char| c == '_' || c.is_alphanumeric())
                });
                assert!(!reads, "{name} reads {private} outside rows_grid");
            }
        }
        assert!(
            functions >= 6,
            "the rows_* functions this reads: {functions}"
        );
    }
}
