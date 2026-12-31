#[cfg(any(test, feature = "test-support"))]
pub use super::compat::attn::{attend, logit_softcap, merge_lse, sink};
use super::conv::{expect_grid, expect_voxels};
use super::*;
use crate::forward::Input;
use poem_ir::{Blocks, Relative, VoxelSegment};

/// Unified paged attention plan (`StructKind::AttnPlan`).
pub fn plan(
    inputs: &Input,
    q_heads: u32,
    kv_heads: u32,
    head_dim: u32,
    window: Option<u32>,
) -> Value {
    let key = format!(
        "attn.plan {:?} {q_heads} {kv_heads} {head_dim} {window:?}",
        inputs.rows()
    );
    inputs.recorder().once(key, || {
        let kv_indptr = inputs.kv_indptr();
        let kv_indices = inputs.kv_indices();
        let last_page_len = inputs.last_page_len();
        let kv_len = inputs.kv_len();
        let r = kv_indptr.rec();
        let plan = r.fresh(Ty::Struct(StructKind::AttnPlan));
        r.push(
            Attn::Plan {
                kv_indptr: kv_indptr.id(),
                kv_indices: kv_indices.id(),
                last_page_len: last_page_len.id(),
                kv_len: kv_len.id(),
                q_heads,
                kv_heads,
                head_dim,
                window,
                plan: plan.id(),
            },
            &[&kv_indptr, &kv_indices, &last_page_len, &kv_len],
        );
        plan
    })
}

/// The blocks a selection reads, `ratio` keys each, where `selection` is
/// given; `per_head`, one run per kv head.
fn blocks(
    selection: Option<&Value>,
    ratio: Option<u32>,
    per_head: bool,
) -> anyhow::Result<Option<Blocks>> {
    match (selection, ratio) {
        (Some(_), Some(ratio)) => Ok(Some(Blocks { ratio, per_head })),
        (None, None) => Ok(None),
        _ => anyhow::bail!("a selection states its block ratio, and only a selection does"),
    }
}

/// A relative bias over `extent` positions, the scores of a row past
/// `log_scaling`'s count of keys scaled as [`Relative`] says.
fn relative(
    bias: Option<&Value>,
    extent: Option<u32>,
    log_scaling: Option<(u32, f32)>,
) -> anyhow::Result<Option<Relative>> {
    match (bias, extent) {
        (Some(_), Some(extent)) => {
            let (log_floor, log_alpha) = log_scaling.unwrap_or((0, 0.0));
            Ok(Some(Relative {
                extent,
                log_floor,
                log_alpha,
            }))
        }
        (None, None) => Ok(None),
        _ => anyhow::bail!("a relative bias states its extent, and only a bias does"),
    }
}

/// Each row's per-head log-sum-exp beside its output, where asked for.
fn lse_of(q: &Value, head_dim: u32, lse: bool) -> Option<Value> {
    lse.then(|| {
        let w = if q.rec().is_pattern() && q.width() < u64::from(head_dim) {
            1
        } else {
            q.width() / u64::from(head_dim)
        };
        q.rec().fresh(tensor(q.rows(), w, Dtype::F32))
    })
}

/// What a [`paged`] attention reads besides its query, plan and keys: each
/// left out as [`Default`] leaves it (causal, unmasked, unwindowed, no
/// `lse`).
#[derive(Clone, Copy)]
pub struct PagedOpts<'a> {
    /// The keys behind its own a row reads, every one where None.
    pub window: Option<u32>,
    /// Each row's per-head log-sum-exp beside its output.
    pub lse: bool,
    pub mask: Option<&'a Value>,
    /// Causal; else reading `ahead` keys past its own, every one its lane
    /// holds where None.
    pub causal: bool,
    pub ahead: Option<u32>,
    /// Each row's first key, where it reads none before it.
    pub floor: Option<&'a Value>,
    /// Each row's last key outright, behind its own or past it (a row's -1:
    /// its own): a causal row reads to it.
    pub ceiling: Option<&'a Value>,
    /// Block selection, `ratio` keys a block, one run per kv head where
    /// `per_head`.
    pub selection: Option<&'a Value>,
    pub ratio: Option<u32>,
    pub per_head: bool,
    /// A relative bias over `extent` positions, log-bucketed past
    /// `log_scaling`'s floor.
    pub bias: Option<&'a Value>,
    pub extent: Option<u32>,
    pub log_scaling: Option<(u32, f32)>,
}

impl Default for PagedOpts<'_> {
    fn default() -> Self {
        Self {
            window: None,
            lse: false,
            mask: None,
            causal: true,
            ahead: None,
            floor: None,
            ceiling: None,
            selection: None,
            ratio: None,
            per_head: false,
            bias: None,
            extent: None,
            log_scaling: None,
        }
    }
}

/// Unified paged attention: each row's query against its lane's paged keys,
/// as `opts` states ([`PagedOpts`]). Refused where `opts` contradicts itself.
pub fn paged(
    q: &Value,
    plan: &Value,
    pages: ValueId,
    head_dim: u32,
    kv_heads: u32,
    sm_scale: f32,
    opts: PagedOpts<'_>,
) -> anyhow::Result<(Value, Option<Value>)> {
    let PagedOpts {
        window,
        lse,
        mask,
        causal,
        ahead,
        floor,
        ceiling,
        selection,
        ratio,
        per_head,
        bias,
        extent,
        log_scaling,
    } = opts;
    anyhow::ensure!(
        causal || ceiling.is_none(),
        "a ceiling lifts a causal row's bound; a row that is not causal states `ahead` instead"
    );
    anyhow::ensure!(
        !(causal && ahead.is_some()),
        "a causal row reads no key ahead of its own, so it states no `ahead` (pass `causal = False`)"
    );
    let selected = blocks(selection, ratio, per_head)?;
    let rel = relative(bias, extent, log_scaling)?;
    let r = q.rec();
    let o = r.fresh(q.ty().clone());
    let lse = lse_of(q, head_dim, lse);
    let mut ins = vec![q, plan];
    ins.extend(mask);
    ins.extend(selection);
    ins.extend(bias);
    ins.extend(floor);
    ins.extend(ceiling);
    r.push(
        Attn::Paged {
            q: q.id(),
            plan: plan.id(),
            cache: pages,
            mask: mask.map(Value::id),
            selection: selection.map(Value::id),
            bias: bias.map(Value::id),
            floor: floor.map(Value::id),
            ceiling: ceiling.map(Value::id),
            window,
            head_dim,
            kv_heads,
            causal,
            ahead,
            sm_scale,
            selected,
            rel,
            o: o.id(),
            lse: lse.as_ref().map(Value::id),
        },
        &ins,
    );
    Ok((o, lse))
}

/// Bounded replay's floor (`attn.replay_floor`): with `mark` the rows
/// of `positions` are ones a replaying layer skips, and their lane's state
/// takes the position past them; without, each row's floor from its lane's.
pub fn replay_floor(positions: &Value, state: ValueId, mark: bool) -> Value {
    let r = positions.rec();
    let floor = r.fresh(positions.ty().clone());
    r.push(
        Attn::ReplayFloor {
            positions: positions.id(),
            state,
            mark,
            floor: floor.id(),
        },
        &[positions],
    );
    floor
}

/// [`sink`] with each row's own sink logits, one a head (`[rows, heads]`)
/// in place of a weight's one a head every row shares.
pub fn sink_rows(o: &Value, lse: &Value, sink: &Value, head_dim: u32) -> anyhow::Result<Value> {
    anyhow::ensure!(head_dim > 0, "a head of no dims holds no sink");
    let heads = o.width() / u64::from(head_dim);
    anyhow::ensure!(
        sink.width() == heads && sink.rows() == o.rows(),
        "a row's sinks are one a head ({heads}) for each of its rows"
    );
    let big = super::elemwise::fill(lse, 3.0e38);
    let abs_lse = super::elemwise::abs(lse);
    let finite = super::elemwise::lt(&abs_lse, &big);
    let ln2 = super::elemwise::fill(lse, std::f32::consts::LN_2);
    let lse_nat = super::elemwise::mul(lse, &ln2);
    let diff = super::elemwise::sub(&lse_nat, sink);
    let sig = super::elemwise::sigmoid(&diff);
    let one = super::elemwise::fill(lse, 1.0);
    let r = super::elemwise::select(&finite, &sig, &one);
    let of = super::elemwise::cast(o, Dtype::F32);
    let scaled = super::elemwise::mul(&of, &super::rows::spread(&r, head_dim));
    Ok(super::elemwise::cast(&scaled, o.dtype()))
}

/// Each row's key and value written to `pages` at its page and offset;
/// without `v`, `k` is one plane the pool reads as both.
pub fn kv_append(
    k: &Value,
    v: Option<&Value>,
    pages: ValueId,
    write_page: &Value,
    write_offset: &Value,
) {
    let r = k.rec();
    let mut ins = vec![k];
    ins.extend(v);
    ins.extend([write_page, write_offset]);
    r.push(
        Attn::KvAppend {
            k: k.id(),
            v: v.map(Value::id),
            cache: pages,
            write_page: write_page.id(),
            write_offset: write_offset.id(),
        },
        &ins,
    );
}

/// Each row's lane's last key position in `pages` (`attn.kv_ends`).
pub fn kv_ends(request_of_token: &Value, pages: ValueId) -> Value {
    let r = request_of_token.rec();
    let ends = r.fresh(tensor(request_of_token.rows(), 1u64, Dtype::I32));
    r.push(
        Attn::KvEnds {
            request_of_token: request_of_token.id(),
            cache: pages,
            ends: ends.id(),
        },
        &[request_of_token],
    );
    ends
}

/// Window attention with its sinks, each row reading the
/// `window` positions that end at its `positions` (`attn.window_sink`).
#[allow(clippy::too_many_arguments)]
pub fn window_sink(
    q: &Value,
    positions: &Value,
    request_of_token: &Value,
    pages: ValueId,
    sink: &Weight,
    window: u32,
    head_dim: u32,
    sm_scale: f32,
) -> Value {
    let r = q.rec();
    let o = r.fresh(q.ty().clone());
    r.push(
        Attn::WindowSink {
            q: q.id(),
            positions: positions.id(),
            request_of_token: request_of_token.id(),
            cache: pages,
            sink: r.weight(sink),
            window,
            head_dim,
            sm_scale,
            o: o.id(),
        },
        &[q, positions, request_of_token],
    );
    o
}

pub fn mla_plan(inputs: &Input, heads: u32, kv_lora_rank: u32) -> Value {
    let key = format!("attn.mla_plan {:?} {heads} {kv_lora_rank}", inputs.rows());
    inputs.recorder().once(key, || {
        let kv_indptr = inputs.kv_indptr();
        let kv_indices = inputs.kv_indices();
        let last_page_len = inputs.last_page_len();
        let kv_len = inputs.kv_len();
        let r = kv_indptr.rec();
        let plan = r.fresh(Ty::Struct(StructKind::MlaPlan));
        r.push(
            Attn::MlaPlan {
                kv_indptr: kv_indptr.id(),
                kv_indices: kv_indices.id(),
                last_page_len: last_page_len.id(),
                kv_len: kv_len.id(),
                heads,
                kv_lora_rank,
                plan: plan.id(),
            },
            &[&kv_indptr, &kv_indices, &last_page_len, &kv_len],
        );
        plan
    })
}

pub fn mla_split_q_b(q_b: &Value, heads: u32, nope_dim: u32, rope_dim: u32) -> (Value, Value) {
    super::gather::split_heads(q_b, heads, nope_dim, rope_dim)
}

pub fn mla_absorb_q(
    q_nope: &Value,
    kv_b: &Weight,
    heads: u32,
    kv_lora_rank: u32,
    nope_dim: u32,
    v_head_dim: u32,
) -> Value {
    let r = q_nope.rec();
    // The plan its attention reads stands ahead of it, so that the absorbed
    // query, the attention and what it absorbs out of it lie together. A model
    // that keeps no rows has no such attention.
    let inputs = Input::of(q_nope);
    if !r.is_pattern() && inputs.keeps_rows() {
        mla_plan(&inputs, heads, kv_lora_rank);
    }
    let width = u64::from(heads) * u64::from(kv_lora_rank);
    let q_latent = r.fresh(tensor(q_nope.rows(), width, q_nope.dtype()));
    r.push(
        Attn::MlaAbsorbQ {
            q_nope: q_nope.id(),
            kv_b: r.weight(kv_b),
            heads,
            kv_lora_rank,
            nope_dim,
            v_head_dim,
            q_latent: q_latent.id(),
        },
        &[q_nope],
    );
    q_latent
}

pub fn mla_absorb_out(
    latent: &Value,
    kv_b: &Weight,
    heads: u32,
    kv_lora_rank: u32,
    nope_dim: u32,
    v_head_dim: u32,
) -> Value {
    let r = latent.rec();
    let width = u64::from(heads) * u64::from(v_head_dim);
    let o = r.fresh(tensor(latent.rows(), width, latent.dtype()));
    r.push(
        Attn::MlaAbsorbOut {
            latent: latent.id(),
            kv_b: r.weight(kv_b),
            heads,
            kv_lora_rank,
            v_head_dim,
            nope_dim,
            o: o.id(),
        },
        &[latent],
    );
    o
}

pub fn mla_kv_append(
    kv_c: &Value,
    k_pe: &Value,
    pages: ValueId,
    write_page: &Value,
    write_offset: &Value,
) {
    let r = kv_c.rec();
    r.push(
        Attn::MlaKvAppend {
            kv_c: kv_c.id(),
            k_pe: Some(k_pe.id()),
            cache: pages,
            write_page: write_page.id(),
            write_offset: write_offset.id(),
        },
        &[kv_c, k_pe, write_page, write_offset],
    );
}

/// Unified absorbed MLA paged attention: each row's query (`q` absorbed, `q_pe`
/// its rotated part) against its lane's latent rows, or those `selection` picks;
/// with `lse`, each row's per-head log-sum-exp beside its output.
#[allow(clippy::too_many_arguments)]
pub fn mla_paged(
    q: &Value,
    plan: &Value,
    q_pe: &Value,
    pages: ValueId,
    heads: u32,
    kv_lora_rank: u32,
    sm_scale: f32,
    window: Option<u32>,
    lse: bool,
    selection: Option<&Value>,
) -> (Value, Option<Value>) {
    let r = q.rec();
    let width = u64::from(heads) * u64::from(kv_lora_rank);
    let o = r.fresh(tensor(q.rows(), width, q.dtype()));
    let lse_val = lse.then(|| r.fresh(tensor(q.rows(), heads, Dtype::F32)));
    let eff_window = if selection.is_some() { None } else { window };
    let op = Attn::MlaPaged {
        q: q.id(),
        plan: plan.id(),
        q_pe: q_pe.id(),
        selection: selection.map(Value::id),
        cache: pages,
        window: eff_window,
        heads,
        kv_lora_rank,
        sm_scale,
        o: o.id(),
        lse: lse_val.as_ref().map(Value::id),
    };
    let mut deps = vec![q, plan, q_pe];
    deps.extend(selection);
    r.push(op, &deps);
    (o, lse_val)
}

#[allow(clippy::too_many_arguments)]
pub fn index_topk(
    q: &Value,
    weights: Option<&Value>,
    keys: ValueId,
    heads: u32,
    head_dim: u32,
    top_k: u32,
    ratio: u32,
    score: IndexScore,
) -> Value {
    let r = q.rec();
    // A block-max ranking selects for each head on its own.
    let width = match score {
        IndexScore::Pooled => top_k,
        IndexScore::BlockMax => heads * top_k,
        IndexScore::PooledTokens => top_k * ratio.max(1) + ratio.max(1) - 1,
    };
    let selection = r.fresh(tensor(q.rows(), width, Dtype::I32));
    let mut deps = vec![q];
    deps.extend(weights);
    r.push(
        Attn::IndexTopk {
            q: q.id(),
            weights: weights.map(Value::id),
            keys,
            heads,
            head_dim,
            top_k,
            ratio,
            score,
            selection: selection.id(),
        },
        &deps,
    );
    selection
}

pub fn index_block_mean(
    boundary_pos: &Value,
    boundary_req: &Value,
    keys: ValueId,
    head_dim: u32,
    ratio: u32,
    dtype: Dtype,
) -> Value {
    let r = boundary_pos.rec();
    let entries = r.fresh(tensor(boundary_pos.rows(), head_dim, dtype));
    r.push(
        Attn::IndexBlockMean {
            boundary_pos: boundary_pos.id(),
            boundary_req: boundary_req.id(),
            keys,
            head_dim,
            ratio,
            entries: entries.id(),
        },
        &[boundary_pos, boundary_req],
    );
    entries
}

pub fn index_kv_append(k: &Value, keys: ValueId, write_page: &Value, write_offset: &Value) {
    let r = k.rec();
    r.push(
        Attn::MlaKvAppend {
            kv_c: k.id(),
            k_pe: None,
            cache: keys,
            write_page: write_page.id(),
            write_offset: write_offset.id(),
        },
        &[k, write_page, write_offset],
    );
}

/// Where the rows close entries of a pool compressing `ratio` positions
/// each.
pub fn pool_boundary(positions: &Value, row_valid: &Value, ratio: u32) -> (Value, Value, Value) {
    let r = positions.rec();
    let boundary_pos = r.fresh(tensor(Dim::Tokens, 1u64, Dtype::I32));
    let boundary_req = r.fresh(tensor(Dim::Tokens, 1u64, Dtype::I32));
    let boundary_rope = r.fresh(tensor(Dim::Tokens, 1u64, Dtype::I32));
    r.push(
        Attn::PoolBoundary {
            positions: positions.id(),
            row_valid: row_valid.id(),
            ratio,
            boundary_pos: boundary_pos.id(),
            boundary_req: boundary_req.id(),
            boundary_rope: boundary_rope.id(),
        },
        &[positions, row_valid],
    );
    (boundary_pos, boundary_req, boundary_rope)
}

pub fn pool_gather(
    boundary_pos: &Value,
    boundary_req: &Value,
    pages: ValueId,
    ape: Option<&Weight>,
    head_dim: u32,
    ratio: u32,
    dtype: Dtype,
) -> Value {
    let r = boundary_pos.rec();
    let entries = r.fresh(tensor(Dim::Tokens, head_dim, dtype));
    r.push(
        Attn::PoolGather {
            boundary_pos: boundary_pos.id(),
            boundary_req: boundary_req.id(),
            pages,
            ape: ape.map(|w| r.weight(w)),
            head_dim,
            ratio,
            entries: entries.id(),
        },
        &[boundary_pos, boundary_req],
    );
    entries
}

pub fn pool_state_write(
    kv: &Value,
    score: &Value,
    pages: ValueId,
    write_page: &Value,
    write_offset: &Value,
    head_dim: u32,
    ratio: u32,
) {
    let r = kv.rec();
    r.push(
        Attn::PoolStateWrite {
            kv: kv.id(),
            score: score.id(),
            pages,
            write_page: write_page.id(),
            write_offset: write_offset.id(),
            head_dim,
            ratio,
        },
        &[kv, score, write_page, write_offset],
    );
}

pub fn pool_kv_append(
    entries: &Value,
    boundary_pos: &Value,
    boundary_req: &Value,
    pool: ValueId,
    write_page: &Value,
    write_offset: &Value,
    ratio: u32,
) {
    let r = entries.rec();
    r.push(
        Attn::PoolKvAppend {
            entries: entries.id(),
            boundary_pos: boundary_pos.id(),
            boundary_req: boundary_req.id(),
            pool,
            write_page: write_page.id(),
            write_offset: write_offset.id(),
            ratio,
        },
        &[
            entries,
            boundary_pos,
            boundary_req,
            write_page,
            write_offset,
        ],
    );
}

/// Each row's query against the closed entries of its lane's compressed
/// pool, or the `top_k` of them `selection` picks; its output and per-head
/// log-sum-exp.
#[allow(clippy::too_many_arguments)]
pub fn pool_lse(
    q: &Value,
    positions: &Value,
    request_of_token: &Value,
    entries: ValueId,
    ratio: u32,
    heads: u32,
    head_dim: u32,
    sm_scale: f32,
    selection: Option<&Value>,
    top_k: Option<u32>,
) -> anyhow::Result<(Value, Value)> {
    anyhow::ensure!(
        selection.is_some() == top_k.is_some(),
        "a selection states how many entries it picks, and only a selection does"
    );
    let r = q.rec();
    let o = r.fresh(q.ty().clone());
    let lse_w = if r.is_pattern() && crate::pattern::Attr::is_u32_sentinel(heads) {
        1u64
    } else {
        u64::from(heads)
    };
    let lse = r.fresh(tensor(q.rows(), lse_w, Dtype::F32));
    let mut ins = vec![q, positions, request_of_token];
    ins.extend(selection);
    r.push(
        Attn::PoolLse {
            q: q.id(),
            positions: positions.id(),
            request_of_token: request_of_token.id(),
            selection: selection.map(Value::id),
            entries,
            ratio,
            top_k,
            heads,
            head_dim,
            sm_scale,
            o: o.id(),
            lse: lse.id(),
        },
        &ins,
    );
    Ok((o, lse))
}

#[allow(clippy::too_many_arguments)]
pub fn ragged(
    q: &Value,
    k: &Value,
    v: &Value,
    q_indptr: &Value,
    kv_indptr: &Value,
    head_dim: u32,
    sm_scale: f32,
    mask: RaggedMask,
) -> anyhow::Result<Value> {
    let r = q.rec();
    anyhow::ensure!(
        head_dim > 0 && q.width().is_multiple_of(u64::from(head_dim)),
        "q is {} wide, not a whole number of {head_dim}-wide heads",
        q.width()
    );
    anyhow::ensure!(
        k.width().is_multiple_of(u64::from(head_dim)) && k.width() == v.width(),
        "k ({}) and v ({}) are one shape of {head_dim}-wide heads",
        k.width(),
        v.width()
    );
    let heads = q.width() / u64::from(head_dim);
    let kv_heads = k.width() / u64::from(head_dim);
    anyhow::ensure!(
        kv_heads > 0 && heads.is_multiple_of(kv_heads),
        "{heads} query heads do not group over {kv_heads} kv heads"
    );
    anyhow::ensure!(k.rows() == v.rows(), "k and v share a row space");
    if let RaggedMask::RelativeBias {
        gate: Some(gate), ..
    } = mask
    {
        let (gate, each) = (
            r.type_of(gate),
            Ty::Tensor {
                shape: vec![q.rows(), Dim::Const(heads)],
                dtype: Dtype::F32,
            },
        );
        anyhow::ensure!(
            gate == each,
            "a relative bias' gate is {gate:?}, not one of each row of q and head, {each:?}"
        );
    }
    let o = r.fresh(q.ty().clone());
    r.push(
        Attn::Ragged {
            q: q.id(),
            k: k.id(),
            v: v.id(),
            q_indptr: q_indptr.id(),
            kv_indptr: kv_indptr.id(),
            head_dim,
            kv_heads: kv_heads as u32,
            sm_scale,
            mask,
            o: o.id(),
        },
        &[q, k, v, q_indptr, kv_indptr],
    );
    Ok(o.under(q.cond()))
}

pub fn relative_bias(
    table: &Value,
    max_len: u32,
    gate: Option<&Value>,
) -> anyhow::Result<RaggedMask> {
    anyhow::ensure!(
        max_len > 0,
        "a relative bias over no positions has no width"
    );
    anyhow::ensure!(
        table.dtype() == Dtype::F32,
        "the relative bias table is f32, not {:?}",
        table.dtype()
    );
    anyhow::ensure!(
        table.width() == 2 * u64::from(max_len) - 1,
        "the relative bias table is {} wide and max_len {max_len} reads 2 · max_len − 1",
        table.width()
    );
    anyhow::ensure!(
        matches!(table.rows(), Dim::Const(_)),
        "the relative bias table is a plan constant, `[heads, 2·max_len − 1]`, not {:?} rows",
        table.rows()
    );
    Ok(RaggedMask::RelativeBias {
        table: table.id(),
        max_len,
        gate: gate.map(|gate| {
            let rows = Input::of(gate).row_permutation();
            super::gather::pack_rows(gate, &rows).id()
        }),
    })
}

pub fn dense(
    q: &Value,
    k: &Value,
    v: &Value,
    segments: &Value,
    head_dim: u32,
    sm_scale: f32,
) -> Value {
    let r = q.rec();
    // (the wafer's attention over a row space's segments is the ragged one: a dense attention
    // over one row space, its segments each side's, is it unmasked)
    if r.platform() == poem_ir::Platform::Cerebras
        && q.rows() == k.rows()
        && k.rows() == v.rows()
        && k.width() == v.width()
        && head_dim > 0
        && q.width().is_multiple_of(u64::from(head_dim))
        && k.width().is_multiple_of(u64::from(head_dim))
        && k.width() > 0
        && (q.width() / u64::from(head_dim)).is_multiple_of(k.width() / u64::from(head_dim))
    {
        return ragged(
            q,
            k,
            v,
            segments,
            segments,
            head_dim,
            sm_scale,
            RaggedMask::None,
        )
        .expect("the shapes the guard admits are ones `ragged` reads");
    }
    let o = r.fresh(q.ty().clone());
    r.push(
        Attn::Dense {
            q: q.id(),
            k: k.id(),
            v: v.id(),
            segments: segments.id(),
            head_dim,
            sm_scale,
            o: o.id(),
        },
        &[q, k, v, segments],
    );
    o
}

pub fn voxel(
    q: &Value,
    k: &Value,
    v: &Value,
    grid: &Value,
    sm_scale: f32,
) -> anyhow::Result<Value> {
    voxel_over(q, k, v, grid, VoxelSegment::Clip, sm_scale)
}

pub fn voxel_over(
    q: &Value,
    k: &Value,
    v: &Value,
    grid: &Value,
    segment: VoxelSegment,
    sm_scale: f32,
) -> anyhow::Result<Value> {
    expect_voxels("`attn::voxel`'s query", q);
    expect_grid("`attn::voxel`'s grid", grid);
    anyhow::ensure!(
        q.ty() == k.ty() && q.ty() == v.ty(),
        "`attn::voxel` reads q, k and v at one type; got {:?}, {:?}, {:?}",
        q.ty(),
        k.ty(),
        v.ty()
    );
    anyhow::ensure!(
        matches!(q.dtype(), Dtype::Bf16 | Dtype::F16 | Dtype::F32),
        "`attn::voxel` reads bf16, f16 or f32 rows, not {:?}",
        q.dtype()
    );
    anyhow::ensure!(
        segment != VoxelSegment::Frames(0),
        "`attn::voxel` over `Frames(0)` is a block with no rows in it"
    );
    let r = q.rec();
    let o = r.fresh(q.ty().clone());
    r.push(
        Attn::Voxel {
            q: q.id(),
            k: k.id(),
            v: v.id(),
            grid: grid.id(),
            segment,
            sm_scale,
            o: o.id(),
        },
        &[q, k, v, grid],
    );
    Ok(o)
}

/// Attention over channels within each clip of `grid` (`attn.channel`): in
/// each group of `head_dim` channels, a channel attends the group's, scored
/// by their planes' product over the clip's rows divided by the square root
/// of how many rows it has. `q`, `k` and `v` are `[voxels, G·head_dim]`, bf16
/// or f32; the scores and their softmax are f32.
pub fn channel(
    q: &Value,
    k: &Value,
    v: &Value,
    grid: &Value,
    head_dim: u32,
) -> anyhow::Result<Value> {
    expect_voxels("`attn::channel`'s query", q);
    expect_grid("`attn::channel`'s grid", grid);
    anyhow::ensure!(
        q.ty() == k.ty() && q.ty() == v.ty(),
        "`attn::channel` reads q, k and v at one type; got {:?}, {:?}, {:?}",
        q.ty(),
        k.ty(),
        v.ty()
    );
    anyhow::ensure!(
        matches!(q.dtype(), Dtype::Bf16 | Dtype::F32),
        "`attn::channel` reads bf16 or f32 rows, not {:?}",
        q.dtype()
    );
    anyhow::ensure!(
        head_dim > 0 && q.width().is_multiple_of(u64::from(head_dim)),
        "`attn::channel`'s rows are {} wide, not a whole number of groups of {head_dim} channels",
        q.width()
    );
    let r = q.rec();
    let o = r.fresh(q.ty().clone());
    r.push(
        Attn::Channel {
            q: q.id(),
            k: k.id(),
            v: v.id(),
            grid: grid.id(),
            head_dim,
            o: o.id(),
        },
        &[q, k, v, grid],
    );
    Ok(o)
}

/// Attention of each voxel over the box of voxels around it
/// (`attn.voxel_window`): `q`, `k` and `v` are `[voxels, H·head_dim]`, bf16
/// or f32, their positions already turned in. `window` is the box's sides,
/// `[frames, height, width]`, each odd: centred on its voxel, moved inward at
/// the clip's edge so it holds as many voxels everywhere, and no wider than
/// the clip along an axis shorter than it.
pub fn voxel_window(
    q: &Value,
    k: &Value,
    v: &Value,
    grid: &Value,
    window: [u32; 3],
    head_dim: u32,
    sm_scale: f32,
) -> anyhow::Result<Value> {
    expect_voxels("`attn::voxel_window`'s query", q);
    expect_grid("`attn::voxel_window`'s grid", grid);
    anyhow::ensure!(
        q.ty() == k.ty() && q.ty() == v.ty(),
        "`attn::voxel_window` reads q, k and v at one type; got {:?}, {:?}, {:?}",
        q.ty(),
        k.ty(),
        v.ty()
    );
    anyhow::ensure!(
        matches!(q.dtype(), Dtype::Bf16 | Dtype::F32),
        "`attn::voxel_window` reads bf16 or f32 rows, not {:?}",
        q.dtype()
    );
    anyhow::ensure!(
        head_dim > 0 && q.width().is_multiple_of(u64::from(head_dim)),
        "`attn::voxel_window`'s rows are {} wide, not a whole number of heads of {head_dim}",
        q.width()
    );
    anyhow::ensure!(
        window.iter().all(|w| w % 2 == 1),
        "`attn::voxel_window`'s box of {window:?} stands centred on no voxel: each side is odd"
    );
    let r = q.rec();
    let o = r.fresh(q.ty().clone());
    r.push(
        Attn::VoxelWindow {
            q: q.id(),
            k: k.id(),
            v: v.id(),
            grid: grid.id(),
            window,
            head_dim,
            sm_scale,
            o: o.id(),
        },
        &[q, k, v, grid],
    );
    Ok(o)
}

/// Transformer-XL relative-position attention within each clip of `grid`
/// (`attn.rel_pos`), every head at once: `q`, `k` and `v` are
/// `[voxels, H·d]`, bf16 or f32, `bias_u` and `bias_v` f32 `[H, d]` (their rows give
/// `H`), `rel_k` the `[H·d, H·d]` (out, in) projection, at their dtype, of the relative
/// positions. A row's position is its raster offset in its clip; the
/// sinusoids (`base`, 10000 when `None`) and the relative shift are the
/// op's own. With `chunk`, a row reads its own `chunk` positions and the
/// `left_chunks` chunks before them; without, its whole clip.
#[allow(clippy::too_many_arguments)]
pub fn rel_pos(
    q: &Value,
    k: &Value,
    v: &Value,
    grid: &Value,
    rel_k: &Weight,
    bias_u: &Weight,
    bias_v: &Weight,
    sm_scale: f32,
    chunk: Option<u32>,
    left_chunks: Option<u32>,
    base: Option<f32>,
) -> anyhow::Result<Value> {
    expect_voxels("`attn::rel_pos`'s query", q);
    expect_grid("`attn::rel_pos`'s grid", grid);
    anyhow::ensure!(
        q.ty() == k.ty() && q.ty() == v.ty(),
        "`attn::rel_pos` reads q, k and v at one type; got {:?}, {:?}, {:?}",
        q.ty(),
        k.ty(),
        v.ty()
    );
    anyhow::ensure!(
        matches!(q.dtype(), Dtype::Bf16 | Dtype::F32),
        "`attn::rel_pos` reads bf16 or f32 rows, not {:?}",
        q.dtype()
    );
    let width = q.width();
    anyhow::ensure!(
        bias_u.shape.len() == 2 && bias_u.shape == bias_v.shape,
        "`attn::rel_pos`'s biases are both `[heads, head_dim]`, not {:?} and {:?}",
        bias_u.shape,
        bias_v.shape
    );
    anyhow::ensure!(
        bias_u.dtype == Dtype::F32 && bias_v.dtype == Dtype::F32,
        "`attn::rel_pos`'s biases are f32, not {:?} and {:?}",
        bias_u.dtype,
        bias_v.dtype
    );
    let (heads, head_dim) = (bias_u.shape[0], bias_u.shape[1]);
    anyhow::ensure!(
        heads > 0 && head_dim > 0 && heads * head_dim == width,
        "`attn::rel_pos`'s rows are {width} wide, not its biases' {heads} heads of {head_dim}"
    );
    anyhow::ensure!(
        width.is_multiple_of(2),
        "`attn::rel_pos`'s sinusoids pair sin and cos: {width} columns is odd"
    );
    anyhow::ensure!(
        rel_k.shape == [width, width] && rel_k.dtype == q.dtype(),
        "`attn::rel_pos`'s position projection is `[{width}, {width}]` at its rows' {:?}, not \
         {:?} {:?}",
        q.dtype(),
        rel_k.dtype,
        rel_k.shape
    );
    let chunks = match (chunk, left_chunks) {
        (None, None) => None,
        (Some(size), Some(left)) if size > 0 => Some(poem_ir::Chunks { size, left }),
        _ => anyhow::bail!(
            "`attn::rel_pos` reads by chunks with a chunk of positions and the chunks left \
             of it, both or neither; got {chunk:?} and {left_chunks:?}"
        ),
    };
    let base = base.unwrap_or(10_000.0);
    anyhow::ensure!(
        base > 1.0,
        "`attn::rel_pos`'s sinusoid base is above 1, not {base}"
    );
    let r = q.rec();
    let o = r.fresh(q.ty().clone());
    r.push(
        Attn::RelPos {
            q: q.id(),
            k: k.id(),
            v: v.id(),
            grid: grid.id(),
            rel_k: r.weight(rel_k),
            bias_u: r.weight(bias_u),
            bias_v: r.weight(bias_v),
            heads: heads as u32,
            sm_scale,
            base,
            chunks,
            o: o.id(),
        },
        &[q, k, v, grid],
    );
    Ok(o)
}

/// This layer's [`score_capture`] of `q` over `kv`, added into the row the
/// layers before it filled. The recorder reads the last one out when the
/// trace is done (`attn.scores` and `attn.scores.pages`), so a trace has one
/// key row however many layers capture.
#[allow(clippy::too_many_arguments)]
pub fn capture_scores(
    q: &Value,
    inputs: &Input,
    kv: ValueId,
    q_heads: u32,
    kv_heads: u32,
    head_dim: u32,
    sm_scale: f32,
    observe: u32,
) {
    let rec = inputs.recorder();
    let into = rec.carried(SCORE_ROW);
    let captured = score_capture(
        q,
        inputs,
        kv,
        q_heads,
        kv_heads,
        head_dim,
        sm_scale,
        observe,
        into.as_ref(),
    );
    rec.carry(SCORE_ROW, &captured);
}

/// The row a trace's score captures add into, layer after layer.
pub(crate) const SCORE_ROW: &str = "attn.scores row";

/// The attention mass a key of each lane capturing scores (`fact::scores`)
/// over the keys of `kv` the load's context holds, averaged over the lane's
/// last `observe` query rows of `q` and over its query heads, added to
/// `into`'s row (an earlier layer's) or to a zeroed one: `[capturing,
/// context]`, one row a capturing lane in lane order. No arena holds it:
/// each row lies in the reading program's guest region.
#[allow(clippy::too_many_arguments)]
pub fn score_capture(
    q: &Value,
    inputs: &Input,
    kv: ValueId,
    q_heads: u32,
    kv_heads: u32,
    head_dim: u32,
    sm_scale: f32,
    observe: u32,
    into: Option<&Value>,
) -> Value {
    let rec = inputs.recorder();
    let rows = poem_ir::Guard::and(q.cond(), rec.guard_of(&crate::fact::scores()));
    let scoring = crate::record::Refine::refined(inputs, rows);
    let plan = plan(&scoring, q_heads, kv_heads, head_dim, None);
    let q = crate::record::Refine::refined(q, scoring.rows().clone());
    let scores = rec.fresh(Ty::Tensor {
        shape: vec![Dim::Capturing, Dim::ContextTimes(1)],
        dtype: Dtype::F32,
    });
    let mut ins = vec![&q, &plan];
    ins.extend(into);
    rec.push(
        Attn::ScoreCapture {
            q: q.id(),
            plan: plan.id(),
            cache: kv,
            head_dim,
            kv_heads,
            q_heads,
            sm_scale,
            observe,
            into: into.map(Value::id),
            scores: scores.id(),
        },
        &ins,
    );
    scores
}

/// Each capturing lane's key row `keys` summed a kv page of the load's:
/// `[capturing, context pages]`.
pub fn score_pages(keys: &Value) -> Value {
    let rec = keys.rec();
    let pages = rec.fresh(Ty::Tensor {
        shape: vec![Dim::Capturing, Dim::ContextPages],
        dtype: Dtype::F32,
    });
    rec.push(
        Attn::ScorePages {
            keys: keys.id(),
            pages: pages.id(),
        },
        &[keys],
    );
    pages
}
