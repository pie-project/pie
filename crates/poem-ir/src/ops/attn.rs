use serde::{Deserialize, Serialize};

use crate::Op;
use crate::check::Expect;
use crate::operands::Part;
use crate::ops::conv::VoxelSegment;
use crate::value::ValueId;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Op)]
#[op(group = "attn")]
pub enum Attn {
    /// Unified paged attention plan (`StructKind::AttnPlan`). Backend
    /// `RegimeSplit` / dispatch chooses single-token decode vs. multi-token
    /// prefill or grouped-GQA prefill execution (Poem v3.5 N4).
    Plan {
        #[input(I32)]
        kv_indptr: ValueId,
        #[input(I32)]
        kv_indices: ValueId,
        #[input(I32)]
        last_page_len: ValueId,
        #[input(I32)]
        kv_len: ValueId,
        q_heads: u32,
        kv_heads: u32,
        head_dim: u32,
        window: Option<u32>,
        #[output]
        plan: ValueId,
    },
    /// Unified paged attention over a request's KV cache (`causal`, optional
    /// per-lane `mask`, `selection`, relative `bias`, replay `floor`, `window`,
    /// and optional per-row `lse`). Replaces split `Attn::Decode`/`Prefill`.
    Paged {
        #[input]
        q: ValueId,
        #[input(ATTN_PLAN)]
        plan: ValueId,
        #[input(CACHE)]
        cache: ValueId,
        #[input]
        mask: Option<ValueId>,
        #[input(I32)]
        selection: Option<ValueId>,
        #[input(F32)]
        bias: Option<ValueId>,
        #[input(I32)]
        floor: Option<ValueId>,
        window: Option<u32>,
        head_dim: u32,
        kv_heads: u32,
        causal: bool,
        sm_scale: f32,
        selected: Option<Blocks>,
        rel: Option<Relative>,
        #[output]
        o: ValueId,
        #[output(F32)]
        lse: Option<ValueId>,
    },
    Dense {
        #[input]
        q: ValueId,
        #[input]
        k: ValueId,
        #[input]
        v: ValueId,
        #[input(I32)]
        segments: ValueId,
        head_dim: u32,
        sm_scale: f32,
        #[output]
        o: ValueId,
    },
    Ragged {
        #[input]
        q: ValueId,
        #[input]
        k: ValueId,
        #[input]
        v: ValueId,
        #[input(I32)]
        q_indptr: ValueId,
        #[input(I32)]
        kv_indptr: ValueId,
        #[part]
        mask: RaggedMask,
        head_dim: u32,
        kv_heads: u32,
        sm_scale: f32,
        #[output]
        o: ValueId,
    },
    /// Bidirectional attention within each clip's voxel rows (or blocks of
    /// its frames), as `grid` (i32) lays them out.
    Voxel {
        #[input]
        q: ValueId,
        #[input]
        k: ValueId,
        #[input]
        v: ValueId,
        #[input(I32)]
        grid: ValueId,
        segment: VoxelSegment,
        sm_scale: f32,
        #[output]
        o: ValueId,
    },
    /// Each capturing lane's attention mass a key of the load's context
    /// ([`crate::Dim::ContextTimes`]`(1)`), averaged over its last `observe`
    /// query rows and over every query head, added to `into` (an earlier
    /// layer's, the same row) or, with none, to a zeroed row: one row a
    /// capturing lane ([`crate::Dim::Capturing`]). The last layer's is the
    /// mass summed over the layers, a key.
    ScoreCapture {
        #[input]
        q: ValueId,
        #[input(ATTN_PLAN)]
        plan: ValueId,
        #[input(CACHE)]
        cache: ValueId,
        head_dim: u32,
        kv_heads: u32,
        /// The model's query heads, every rank's: what the mass a key is
        /// averaged over, where a rank attends only its share of them.
        q_heads: u32,
        sm_scale: f32,
        observe: u32,
        #[input(F32)]
        into: Option<ValueId>,
        #[output(F32)]
        scores: ValueId,
    },
    /// Each capturing lane's key row `keys` summed a kv page of the load's:
    /// one row a capturing lane, a mass a page ([`crate::Dim::ContextPages`]).
    ScorePages {
        #[input(F32)]
        keys: ValueId,
        #[output(F32)]
        pages: ValueId,
    },
    /// Each row's key and value written at its page and offset; without
    /// `v`, `k` is one plane a pool reads as both (a shared-kv latent).
    KvAppend {
        #[input]
        k: ValueId,
        #[input]
        v: Option<ValueId>,
        #[input(CACHE)]
        cache: ValueId,
        #[input(I32)]
        write_page: ValueId,
        #[input(I32)]
        write_offset: ValueId,
    },
    MlaPlan {
        #[input(I32)]
        kv_indptr: ValueId,
        #[input(I32)]
        kv_indices: ValueId,
        #[input(I32)]
        last_page_len: ValueId,
        #[input(I32)]
        kv_len: ValueId,
        heads: u32,
        kv_lora_rank: u32,
        #[output]
        plan: ValueId,
    },
    MlaAbsorbQ {
        #[input]
        q_nope: ValueId,
        #[input]
        kv_b: ValueId,
        heads: u32,
        kv_lora_rank: u32,
        nope_dim: u32,
        v_head_dim: u32,
        #[output]
        q_latent: ValueId,
    },
    MlaAbsorbOut {
        #[input]
        latent: ValueId,
        #[input]
        kv_b: ValueId,
        heads: u32,
        kv_lora_rank: u32,
        v_head_dim: u32,
        nope_dim: u32,
        #[output]
        o: ValueId,
    },
    /// Append compressed latent rows (`kv_c`) and optional rotated key rows
    /// (`k_pe`) to a paged cache; `k_pe = None` performs an index-only key
    /// append without RoPE.
    MlaKvAppend {
        #[input]
        kv_c: ValueId,
        #[input]
        k_pe: Option<ValueId>,
        #[input(CACHE)]
        cache: ValueId,
        #[input(I32)]
        write_page: ValueId,
        #[input(I32)]
        write_offset: ValueId,
    },
    /// Unified absorbed MLA paged attention over a request's compressed latent
    /// KV cache (optional token `selection`, `window`, and per-row `lse`).
    /// Replaces split `Attn::MlaDecode`/`MlaPrefill`; backend regime dispatch
    /// chooses single-token decode vs. multi-token prefill execution.
    MlaPaged {
        #[input]
        q: ValueId,
        #[input(MLA_PLAN)]
        plan: ValueId,
        #[input]
        q_pe: ValueId,
        /// The latent rows a query reads, where a selection picks them;
        /// none reads its whole window.
        #[input(I32)]
        selection: Option<ValueId>,
        #[input(CACHE)]
        cache: ValueId,
        /// The tokens a query reads back through, itself included; none
        /// reads every row.
        #[serde(default)]
        window: Option<u32>,
        heads: u32,
        kv_lora_rank: u32,
        sm_scale: f32,
        #[output]
        o: ValueId,
        #[output(F32)]
        lse: Option<ValueId>,
    },
    IndexTopk {
        #[input]
        q: ValueId,
        #[input(CACHE)]
        keys: ValueId,
        #[input]
        weights: Option<ValueId>,
        heads: u32,
        head_dim: u32,
        top_k: u32,
        ratio: u32,
        #[serde(default)]
        score: IndexScore,
        #[output(I32)]
        selection: ValueId,
    },
    IndexBlockMean {
        #[input(I32)]
        boundary_pos: ValueId,
        #[input(I32)]
        boundary_req: ValueId,
        #[input(CACHE)]
        keys: ValueId,
        head_dim: u32,
        ratio: u32,
        #[output]
        entries: ValueId,
    },
    /// Where the rows close entries of a pool compressing `ratio` positions
    /// each.
    PoolBoundary {
        #[input(I32)]
        positions: ValueId,
        #[input(U8)]
        row_valid: ValueId,
        ratio: u32,
        #[output(I32)]
        boundary_pos: ValueId,
        #[output(I32)]
        boundary_req: ValueId,
        #[output(I32)]
        boundary_rope: ValueId,
    },
    PoolStateWrite {
        #[input]
        kv: ValueId,
        #[input]
        score: ValueId,
        #[input(CACHE)]
        pages: ValueId,
        #[input(I32)]
        write_page: ValueId,
        #[input(I32)]
        write_offset: ValueId,
        head_dim: u32,
        ratio: u32,
    },
    PoolGather {
        #[input(I32)]
        boundary_pos: ValueId,
        #[input(I32)]
        boundary_req: ValueId,
        #[input(CACHE)]
        pages: ValueId,
        #[input(F32)]
        ape: Option<ValueId>,
        head_dim: u32,
        ratio: u32,
        #[output]
        entries: ValueId,
    },
    PoolKvAppend {
        #[input]
        entries: ValueId,
        #[input(I32)]
        boundary_pos: ValueId,
        #[input(I32)]
        boundary_req: ValueId,
        #[input(CACHE)]
        pool: ValueId,
        #[input(I32)]
        write_page: ValueId,
        #[input(I32)]
        write_offset: ValueId,
    },
    PoolLse {
        #[input]
        q: ValueId,
        #[input(I32)]
        positions: ValueId,
        #[input(I32)]
        request_of_token: ValueId,
        /// The `top_k` pool entries each row reads, where a selection picks
        /// them; none reads every closed entry.
        #[input(I32)]
        selection: Option<ValueId>,
        #[input(CACHE)]
        entries: ValueId,
        ratio: u32,
        top_k: Option<u32>,
        heads: u32,
        head_dim: u32,
        sm_scale: f32,
        #[output]
        o: ValueId,
        #[output(F32)]
        lse: ValueId,
    },
    ReplayFloor {
        #[input(I32)]
        positions: ValueId,
        #[input(CACHE)]
        state: ValueId,
        mark: bool,
        #[output(I32)]
        floor: ValueId,
    },
    /// Each row's lane's last key position in `cache` (i32 a row): its kv
    /// extent less one, whatever row of the lane it is.
    KvEnds {
        #[input(I32)]
        request_of_token: ValueId,
        #[input(CACHE)]
        cache: ValueId,
        #[output(I32)]
        ends: ValueId,
    },
    /// DeepSeek's window attention with its sinks, each row reading the
    /// `window` positions that end at `positions` (not necessarily its own:
    /// a drafted block's rows each read the whole block), its output's tail
    /// not turned back.
    WindowSink {
        #[input]
        q: ValueId,
        #[input(I32)]
        positions: ValueId,
        #[input(I32)]
        request_of_token: ValueId,
        #[input(CACHE)]
        cache: ValueId,
        #[input]
        sink: ValueId,
        window: u32,
        head_dim: u32,
        sm_scale: f32,
        #[output]
        o: ValueId,
    },
}

/// The blocks a selection reads, `ratio` keys each: one run every head
/// shares, or (`per_head`) one run per kv head, each head's queries reading
/// its own.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Blocks {
    pub ratio: u32,
    pub per_head: bool,
}

/// A learned relative bias over `extent` positions: a key's distance past
/// `2^log_floor` falls into log buckets `log_alpha` wide.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Relative {
    pub extent: u32,
    pub log_floor: u32,
    pub log_alpha: f32,
}

/// How `attn.index_topk` scores a block of keys.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum IndexScore {
    /// `Σ_h relu(q_h·k)·w_h` against the one pooled key that stands for each
    /// closed block; one selection every head shares.
    #[default]
    Pooled,
    /// `max_s q_h·k_s` over the keys of each block the row sees, per head: a
    /// run of `top_k` blocks for each head, ascending, the row's own block
    /// always in it, and every visible block when they fit.
    BlockMax,
    /// `Pooled`'s ranking, its `top_k` closed blocks expanded to their raw
    /// tokens (`ratio` a block), then the row's own open block's: `top_k *
    /// ratio + ratio - 1` token indices a row, unused -1 (GLM-5.3-Flash).
    PooledTokens,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RaggedMask {
    None,
    GroupBlockDiagonal,
    /// Each row attends rows of its own group, narrowed by the mask its lane
    /// states (`forward.mask` on a kv-less lane), a lane stating none
    /// attending its whole group. Only an attention the model states so reads
    /// a lane's mask: a lane's mask over any other is refused.
    Stated,
    RelativeBias {
        table: ValueId,
        max_len: u32,
    },
}

impl Part for RaggedMask {
    fn inputs(&self, sink: &mut Vec<ValueId>) {
        match self {
            RaggedMask::RelativeBias { table, .. } => sink.push(*table),
            RaggedMask::None | RaggedMask::GroupBlockDiagonal | RaggedMask::Stated => {}
        }
    }
    fn outputs(&self, _sink: &mut Vec<ValueId>) {}
    fn ports(&self, sink: &mut Vec<(&'static str, ValueId, Expect)>) {
        match self {
            RaggedMask::RelativeBias { table, .. } => sink.push(("table", *table, Expect::F32)),
            RaggedMask::None | RaggedMask::GroupBlockDiagonal | RaggedMask::Stated => {}
        }
    }
}

/// Decoded 12-node pure-math attention sink rescaling span
/// (`models/lib/attn.poem::sink`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SinkMatch {
    pub o: ValueId,
    pub lse: ValueId,
    pub sink: ValueId,
    pub o_out: ValueId,
}

/// Decodes a 12-node pure-math `sink` prefix.
#[must_use]
pub fn decode_sink_prefix(nodes: &[crate::Node]) -> Option<(usize, SinkMatch)> {
    use crate::Operation;
    use crate::ops::{BinaryOp, Elemwise, UnaryOp};
    if nodes.len() < 12 {
        return None;
    }
    let [
        crate::Node {
            op:
                Operation::Elemwise(Elemwise::Fill {
                    like: l0,
                    width: 1,
                    value: v_big,
                    y: big,
                }),
            ..
        },
        crate::Node {
            op:
                Operation::Elemwise(Elemwise::Unary {
                    x: u_abs,
                    op: UnaryOp::Abs,
                    y: abs_lse,
                }),
            ..
        },
        crate::Node {
            op:
                Operation::Elemwise(Elemwise::Binary {
                    x: lt_x,
                    y: lt_y,
                    op: BinaryOp::Lt,
                    z: finite,
                }),
            ..
        },
        crate::Node {
            op:
                Operation::Elemwise(Elemwise::Fill {
                    like: l1,
                    width: 1,
                    value: v_ln2,
                    y: ln2,
                }),
            ..
        },
        crate::Node {
            op:
                Operation::Elemwise(Elemwise::Binary {
                    x: m0x,
                    y: m0y,
                    op: BinaryOp::Mul,
                    z: lse_nat,
                }),
            ..
        },
        crate::Node {
            op:
                Operation::Elemwise(Elemwise::Binary {
                    x: sx,
                    y: sink,
                    op: BinaryOp::Sub,
                    z: diff,
                }),
            ..
        },
        crate::Node {
            op:
                Operation::Elemwise(Elemwise::Unary {
                    x: u_sig,
                    op: UnaryOp::Sigmoid,
                    y: sig,
                }),
            ..
        },
        crate::Node {
            op:
                Operation::Elemwise(Elemwise::Fill {
                    like: l2,
                    width: 1,
                    value: v_one,
                    y: one,
                }),
            ..
        },
        crate::Node {
            op: Operation::Elemwise(Elemwise::Select { cond, a, b, y: r }),
            ..
        },
        crate::Node {
            op: Operation::Elemwise(Elemwise::Cast { x: o, y: of }),
            ..
        },
        crate::Node {
            op:
                Operation::Elemwise(Elemwise::Binary {
                    x: m1x,
                    y: m1y,
                    op: BinaryOp::Mul,
                    z: scaled,
                }),
            ..
        },
        crate::Node {
            op: Operation::Elemwise(Elemwise::Cast { x: c_in, y: o_out }),
            ..
        },
    ] = &nodes[0..12]
    else {
        return None;
    };
    if *v_big < 1.0e30
        || (*v_ln2 - std::f32::consts::LN_2).abs() > 1e-4
        || (*v_one - 1.0).abs() > 1e-5
        || u_abs != l0
        || lt_x != abs_lse
        || lt_y != big
        || l1 != l0
        || m0x != l0
        || m0y != ln2
        || sx != lse_nat
        || u_sig != diff
        || l2 != l0
        || cond != finite
        || a != sig
        || b != one
        || m1x != of
        || m1y != r
        || c_in != scaled
    {
        return None;
    }
    Some((
        12,
        SinkMatch {
            o: *o,
            lse: *l0,
            sink: *sink,
            o_out: *o_out,
        },
    ))
}

/// Decodes an exact 12-node pure-math `sink` span.
#[must_use]
pub fn decode_sink(nodes: &[crate::Node]) -> Option<SinkMatch> {
    let (len, m) = decode_sink_prefix(nodes)?;
    (len == nodes.len()).then_some(m)
}
