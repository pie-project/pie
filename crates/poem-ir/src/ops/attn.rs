use serde::{Deserialize, Serialize};

use crate::Op;
use crate::check::Expect;
use crate::operands::{Operands, Part};
use crate::ops::conv::VoxelSegment;
use crate::ops::reads::{Along, Reads, list};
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
    /// per-lane `mask`, `selection`, relative `bias`, replay `floor`, per-row
    /// `ceiling`, `window`, and optional per-row `lse`: a head's log-sum-exp
    /// of its scores in base 2, `log2 sum_k exp(s_k)`, as every `lse` here).
    /// Replaces split `Attn::Decode`/`Prefill`.
    ///
    /// The row at position `p` reads the keys from `p - window + 1` (from the
    /// first where `window` is None, from its `floor` where that lies past
    /// it) up to `p` where `causal` (to its `ceiling` where it states one,
    /// behind `p` or past it), up to
    /// `p + ahead` where not, and up to the last key its lane holds where not
    /// causal and `ahead` is None.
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
        /// Each row's last key outright, behind its own or past it (-1: its
        /// own): a causal row reads to it (a picture's row on to its
        /// picture's end, `inputs.picture_ends()`; an encoder-decoder's token
        /// to its memory's last row), its window and floor bounding it below
        /// as ever.
        #[input(I32)]
        #[serde(default, skip_serializing_if = "Option::is_none")]
        ceiling: Option<ValueId>,
        /// The row's own key and those behind it: `window` keys in all.
        window: Option<u32>,
        head_dim: u32,
        kv_heads: u32,
        causal: bool,
        /// The keys in front of the row's own. None states no bound in front
        /// of a row that is not causal; a causal row states none.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        ahead: Option<u32>,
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
    /// Attention of each voxel over the box of voxels around it: `q`, `k` and
    /// `v` are `[voxels, H·d]` (`d = head_dim`), each clip's rows as `grid`
    /// (i32) lays them out. Along an axis of `n` cells a cell `i` reads the
    /// `w = min(window, n)` cells from `clamp(i - window / 2, 0, n - w)`: the
    /// box stands centred on it, and at the clip's edge moves inward, so every
    /// voxel of a clip reads as many. A head's score is
    /// `sm_scale · q_i · k_j`, softmaxed over the box; no row of another clip
    /// is read.
    ///
    /// The result's rows may be made in any strips, bit for bit alike: a
    /// launch over a strip writes the strip's rows from those rows of `q` and
    /// reads `k` and `v` whole. A clip's first row in `grid` is counted from
    /// the fire's first voxel row, as every grid op's is: over a window of
    /// another class's rows before it, a kernel takes the row its planes
    /// begin at.
    VoxelWindow {
        #[input]
        q: ValueId,
        #[input]
        k: ValueId,
        #[input]
        v: ValueId,
        #[input(I32)]
        grid: ValueId,
        /// Its sides, `[frames, height, width]`, each odd.
        window: [u32; 3],
        head_dim: u32,
        sm_scale: f32,
        #[output]
        o: ValueId,
    },
    /// Attention over channels: `q`, `k` and `v` are `[voxels, G·d]`, each
    /// clip's rows as `grid` (i32) lays them out, and within a clip and one
    /// of its `G` groups of `d = head_dim` channels, channel `i` attends the
    /// group's channels `j`. Its score is their planes' product over the
    /// clip's `n` rows, `s(i, j) = Σ_r q[r, i] · k[r, j] / sqrt(n)`, and
    /// `o[r, i] = Σ_j softmax_j(s(i, ·)) · v[r, j]`: no row of another clip
    /// is read. The scores and their softmax are f32 whatever the planes'
    /// dtype.
    Channel {
        #[input]
        q: ValueId,
        #[input]
        k: ValueId,
        #[input]
        v: ValueId,
        #[input(I32)]
        grid: ValueId,
        head_dim: u32,
        #[output]
        o: ValueId,
    },
    /// Transformer-XL relative-position attention within each clip of
    /// `grid` (i32), all heads in one: `q`, `k` and `v` are `[voxels, H·d]`,
    /// `bias_u` and `bias_v` `[H, d]` f32 and `rel_k` `[H·d, H·d]` (out, in).
    /// A row's position is its raster offset in its clip, and row `i`
    /// scores key `j` as `sm_scale · ((q_i + u)·k_j + (q_i + v)·R(i − j))`
    /// per head, where `R(r) = rel_k · P(r)` and `P(r)` is the interleaved
    /// sinusoid of `r` (`[sin(r·f_m), cos(r·f_m)]`, `f_m = base^(−2m/(H·d))`):
    /// NeMo's `RelPositionMultiHeadAttention`, its `rel_shift` included.
    /// With `chunks`, a row reads only the keys of its own chunk and the
    /// `left` chunks before it.
    RelPos {
        #[input]
        q: ValueId,
        #[input]
        k: ValueId,
        #[input]
        v: ValueId,
        #[input(I32)]
        grid: ValueId,
        #[input]
        rel_k: ValueId,
        #[input(F32)]
        bias_u: ValueId,
        #[input(F32)]
        bias_v: ValueId,
        heads: u32,
        sm_scale: f32,
        base: f32,
        chunks: Option<Chunks>,
        #[output]
        o: ValueId,
    },
    /// Each capturing lane's attention mass a key of the load's context
    /// ([`crate::Dim::ContextTimes`]`(1)`), averaged over its last `observe`
    /// query rows and over every query head, added to `into` (an earlier
    /// layer's, the same row) or, with none, to a zeroed row: one row a
    /// capturing lane ([`crate::Dim::Capturing`]). The last layer's is the
    /// mass summed over the layers, a key. The rows are the fire's own: the
    /// last piece of a cut prompt holds them all (`OutputDecl::tail`).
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
    /// [`Attn::Plan`] for latent attention.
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
    /// Each head's query taken to the latent its keys are made from:
    /// `q_latent_h = W_kᵀ q_h`, so that `q_latent_h · c = q_h · (W_k c)`.
    /// `kv_b` (out, in) lays a head's `nope_dim` rows of `W_k`, then its
    /// `v_head_dim` of `W_v`, head after head.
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
    /// Each head's value from the latent it attended, `o_h = W_v c_h`, out of
    /// the same `kv_b` as [`Attn::MlaAbsorbQ`]'s.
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
    ///
    /// Head `h` scores key `j` as `sm_scale (q_h · kv_c_j + q_pe_h · k_pe_j)`
    /// and lands the latents' mean under those scores' softmax: DeepSeek's
    /// latent attention, its keys and values left unmade.
    MlaPaged {
        #[input]
        q: ValueId,
        #[input(MLA_PLAN)]
        plan: ValueId,
        #[input]
        q_pe: ValueId,
        /// The latent rows a query reads, by position, where a selection
        /// picks them (-1 is none); none reads its whole window.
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
    /// The `top_k` blocks of `ratio` keys each row reads, best first by
    /// `score` over the blocks its position has closed (at `ratio` 1, the
    /// keys up to its own), -1 where there are fewer. Of two that score
    /// alike the first is picked.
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
    /// The entry each row of `boundary_pos` closes: the plain mean, a column,
    /// of the `ratio` keys that end at it (Qwen 4's indexer).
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
    /// each. `boundary_req` holds each row's lane in the fire (its
    /// `request_of_token`), whichever window the row runs in, and every
    /// reader of it (`attn.pool_kv_append`, `attn.pool_gather`,
    /// `attn.index_block_mean`) looks that lane up in the whole fire's page
    /// tables. `boundary_pos` is the row's own position, the entry's last,
    /// and `boundary_rope` the entry's first, which its rotation turns by. A
    /// row that closes no entry has `boundary_pos` -1, no reader looks its
    /// request up, and what an op makes of it is unstated.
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
    /// Each row's part in the pool's entries kept until they close: `kv`, and
    /// the `score` that weighs it, column by column.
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
    /// The entry each row of `boundary_pos` closes: a column at a time, the
    /// rows `attn.pool_state_write` kept of the entry's `ratio` positions,
    /// weighed by the softmax over them of `score + ape` (`ape` a row a
    /// position of the block, none where not given). Where the kept rows are
    /// two entries wide, the block before counts through their first half and
    /// the entry's own through their second, one softmax over both; the first
    /// entry has only its own (DeepSeek-V4's overlapping compression).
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
    /// Each closing row's entry kept in `pool` as the lane's entry
    /// `boundary_pos / ratio`, an entry of `ratio` positions.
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
        ratio: u32,
    },
    /// Attention of each row over the pool entries its position has closed,
    /// or those of them `selection` picks: an entry is every head's key and
    /// its value. A row with none lands zeros and an `lse` of `-inf`, so that
    /// a merge by `lse` leaves it out.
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
    /// Where a lane's replayed rows start. Where `mark`, the rows of
    /// `positions` are ones the layers that read the floor skip, and `state`
    /// takes the position past each; where not, `floor` is the lane's
    /// `state`, the first key those layers hold: 0 where it skipped none.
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
    /// extent less one, the fire's own rows counted, whatever row of the lane
    /// it is.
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
    /// not turned back. A head's sink is one more key, of score `sink` and no
    /// value.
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

impl Attn {
    /// What a row of the output reads of each input.
    pub(super) fn reads(&self, sink: &mut Vec<(ValueId, Reads)>) {
        use Reads::{Carried, Own, Unrowed, Whole};
        match self {
            Attn::Paged {
                q,
                plan,
                cache,
                mask,
                selection,
                bias,
                floor,
                ceiling,
                causal,
                ..
            } => {
                let row = if *causal && ceiling.is_none() {
                    Carried
                } else {
                    Whole
                };
                list(sink, row, [*q]);
                let stated = [mask, selection, bias, floor, ceiling];
                list(sink, row, stated.into_iter().copied().flatten());
                list(sink, Unrowed, [*plan, *cache]);
            }
            Attn::MlaPaged {
                q,
                plan,
                q_pe,
                selection,
                cache,
                ..
            } => {
                list(sink, Carried, [*q, *q_pe]);
                list(sink, Carried, *selection);
                list(sink, Unrowed, [*plan, *cache]);
            }
            Attn::Voxel {
                q,
                k,
                v,
                grid,
                segment,
                ..
            } => {
                let time = match segment {
                    VoxelSegment::Frames(1) => Along::OWN,
                    VoxelSegment::Clip | VoxelSegment::Frames(_) | VoxelSegment::Causal => {
                        Along::All
                    }
                };
                list(
                    sink,
                    Reads::Cells([time, Along::All, Along::All]),
                    [*q, *k, *v],
                );
                list(sink, Unrowed, [*grid]);
            }
            Attn::VoxelWindow {
                q,
                k,
                v,
                grid,
                window,
                ..
            } => {
                // (a box moved inward at an edge reads as far to one side as
                // it is wide)
                let along = window.map(|w| {
                    let far = i32::try_from(w.saturating_sub(1)).unwrap_or(i32::MAX);
                    Along::Around {
                        behind: far,
                        ahead: far,
                        stride: 1,
                    }
                });
                list(sink, Reads::Cells(along), [*q, *k, *v]);
                list(sink, Unrowed, [*grid]);
            }
            Attn::Channel { q, k, v, grid, .. } => {
                list(sink, Whole, [*q, *k, *v]);
                list(sink, Unrowed, [*grid]);
            }
            Attn::MlaAbsorbQ {
                q_nope: x, kv_b, ..
            }
            | Attn::MlaAbsorbOut {
                latent: x, kv_b, ..
            } => {
                list(sink, Own, [*x]);
                list(sink, Unrowed, [*kv_b]);
            }
            // What a plan holds, it holds a lane, no row.
            Attn::Plan {
                kv_indptr,
                kv_indices,
                last_page_len,
                kv_len,
                ..
            }
            | Attn::MlaPlan {
                kv_indptr,
                kv_indices,
                last_page_len,
                kv_len,
                ..
            } => list(
                sink,
                Unrowed,
                [*kv_indptr, *kv_indices, *last_page_len, *kv_len],
            ),
            // The rows an append writes, each from its own.
            Attn::KvAppend {
                k,
                v,
                cache,
                write_page,
                write_offset,
            } => {
                list(sink, Own, [*k, *write_page, *write_offset]);
                list(sink, Own, *v);
                list(sink, Unrowed, [*cache]);
            }
            Attn::MlaKvAppend {
                kv_c,
                k_pe,
                cache,
                write_page,
                write_offset,
            } => {
                list(sink, Own, [*kv_c, *write_page, *write_offset]);
                list(sink, Own, *k_pe);
                list(sink, Unrowed, [*cache]);
            }
            Attn::PoolStateWrite {
                kv,
                score,
                pages,
                write_page,
                write_offset,
                ..
            } => {
                list(sink, Own, [*kv, *score, *write_page, *write_offset]);
                list(sink, Unrowed, [*pages]);
            }
            Attn::IndexTopk {
                q, keys, weights, ..
            } => {
                list(sink, Carried, [*q]);
                list(sink, Carried, *weights);
                list(sink, Unrowed, [*keys]);
            }
            Attn::IndexBlockMean {
                boundary_pos,
                boundary_req,
                keys,
                ..
            } => {
                list(sink, Carried, [*boundary_pos, *boundary_req]);
                list(sink, Unrowed, [*keys]);
            }
            Attn::PoolBoundary {
                positions,
                row_valid,
                ..
            } => list(sink, Own, [*positions, *row_valid]),
            Attn::PoolGather {
                boundary_pos,
                boundary_req,
                pages,
                ape,
                ..
            } => {
                list(sink, Carried, [*boundary_pos, *boundary_req]);
                list(sink, Unrowed, [*pages]);
                list(sink, Unrowed, *ape);
            }
            Attn::PoolKvAppend {
                entries,
                boundary_pos,
                boundary_req,
                pool,
                write_page,
                write_offset,
                ..
            } => {
                let rows = [
                    *entries,
                    *boundary_pos,
                    *boundary_req,
                    *write_page,
                    *write_offset,
                ];
                list(sink, Carried, rows);
                list(sink, Unrowed, [*pool]);
            }
            Attn::PoolLse {
                q,
                positions,
                request_of_token,
                selection,
                entries,
                ..
            } => {
                list(sink, Carried, [*q, *positions, *request_of_token]);
                list(sink, Carried, *selection);
                list(sink, Unrowed, [*entries]);
            }
            Attn::ReplayFloor {
                positions, state, ..
            } => {
                list(sink, Carried, [*positions]);
                list(sink, Unrowed, [*state]);
            }
            Attn::Dense { .. }
            | Attn::Ragged { .. }
            | Attn::RelPos { .. }
            | Attn::ScoreCapture { .. }
            | Attn::ScorePages { .. }
            | Attn::KvEnds { .. }
            | Attn::WindowSink { .. } => {
                let mut ins = Vec::new();
                self.inputs(&mut ins);
                list(sink, Whole, ins);
            }
        }
    }

    /// Whether the op names a row's request by its lane in the fire and
    /// looks it up in the whole fire's tables (`request_of_token`, or a
    /// table made of it: `attn.pool_boundary`'s `boundary_req`). A gathered
    /// copy numbers its seats itself, so such an op cannot run over one.
    /// Every variant is listed, so a new one is classified on purpose.
    #[must_use]
    pub const fn reads_fire_lanes(&self) -> bool {
        match self {
            Self::PoolBoundary { .. }
            | Self::PoolGather { .. }
            | Self::IndexBlockMean { .. }
            | Self::PoolKvAppend { .. }
            | Self::PoolLse { .. }
            | Self::KvEnds { .. }
            | Self::WindowSink { .. } => true,
            Self::Plan { .. }
            | Self::Paged { .. }
            | Self::Dense { .. }
            | Self::Ragged { .. }
            | Self::Voxel { .. }
            | Self::VoxelWindow { .. }
            | Self::Channel { .. }
            | Self::RelPos { .. }
            | Self::ScoreCapture { .. }
            | Self::ScorePages { .. }
            | Self::KvAppend { .. }
            | Self::MlaPlan { .. }
            | Self::MlaAbsorbQ { .. }
            | Self::MlaAbsorbOut { .. }
            | Self::MlaKvAppend { .. }
            | Self::MlaPaged { .. }
            | Self::IndexTopk { .. }
            | Self::PoolStateWrite { .. }
            | Self::ReplayFloor { .. } => false,
        }
    }
}

/// The blocks a selection reads, `ratio` keys each: one run every head
/// shares, or (`per_head`) one run per kv head, each head's queries reading
/// its own. A row reads none past its position, and always the keys of the
/// block its position has not closed, picked or not.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Blocks {
    pub ratio: u32,
    pub per_head: bool,
}

/// A learned relative bias on the scores: of its `extent` columns a key
/// takes the one of its distance behind the row, none past them. A row that
/// reads more than `log_floor` keys has its scores, the bias in them, scaled
/// by `1 + log_alpha * ln(keys / log_floor)`, `keys` its position and one;
/// both 0 scale none.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Relative {
    pub extent: u32,
    pub log_floor: u32,
    pub log_alpha: f32,
}

/// The keys [`Attn::RelPos`] reads with chunks: a row's own chunk of
/// `size` positions and the `left` chunks before it, chunks counted from
/// the clip's first row.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Chunks {
    pub size: u32,
    pub left: u32,
}

impl Chunks {
    /// The keys `[begin, end)` of a clip of `rows` the row at offset `row`
    /// reads, or the whole clip without chunks.
    #[must_use]
    pub fn bounds(chunks: Option<Chunks>, rows: u32, row: u32) -> (u32, u32) {
        match chunks {
            None => (0, rows),
            Some(Chunks { size, left }) => {
                let c = row / size.max(1);
                let begin = c.saturating_sub(left) * size;
                (begin, ((c + 1) * size).min(rows))
            }
        }
    }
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
    /// Adds `table[head, key - row]` (each within its group, clamped to
    /// `max_len`) to a scaled score, times `gate[row, head]` where one is
    /// stated: `[rows, heads]`, its rows packed as `q`'s are.
    RelativeBias {
        table: ValueId,
        max_len: u32,
        gate: Option<ValueId>,
    },
}

impl Part for RaggedMask {
    fn inputs(&self, sink: &mut Vec<ValueId>) {
        match self {
            RaggedMask::RelativeBias { table, gate, .. } => {
                sink.push(*table);
                sink.extend(*gate);
            }
            RaggedMask::None | RaggedMask::GroupBlockDiagonal | RaggedMask::Stated => {}
        }
    }
    fn outputs(&self, _sink: &mut Vec<ValueId>) {}
    fn ports(&self, sink: &mut Vec<(&'static str, ValueId, Expect)>) {
        match self {
            RaggedMask::RelativeBias { table, gate, .. } => {
                sink.push(("table", *table, Expect::F32));
                sink.extend(gate.map(|gate| ("gate", gate, Expect::F32)));
            }
            RaggedMask::None | RaggedMask::GroupBlockDiagonal | RaggedMask::Stated => {}
        }
    }
}
