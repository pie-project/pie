use poem_exec::{DispatchFused, KernelError};
use poem_ir::{Attn, Elemwise, NormAxis, NormWeight, ValueId, Yarn};

use crate::run::Run;

/// The cover symbols this backend's dispatch turns away.
#[cfg(test)]
pub(crate) fn refuses_symbol(symbol: &str) -> bool {
    matches!(
        symbol,
        "fused.gdn_step"
            | "fused.matmul_bias"
            | "fused.matmul_softcap"
            | "fused.matmul_glu"
            | "fused.residual_add_rmsnorm_matmul"
            | "fused.residual_add_rmsnorm_matmul_swiglu_matmul"
            | "fused.rmsnorm_residual_add"
            | "fused.q_gate_norm_rope_append"
    )
}

impl DispatchFused for Run<'_> {
    fn cover(
        &mut self,
        trace: &poem_ir::Trace,
        cover: &poem_ir::Cover,
        _rows: u32,
    ) -> Result<bool, KernelError> {
        self.dispatch_cover(trace, cover)
    }
}

/// Decoded `NormRopeLastAppend` parameters for direct cover dispatch.
#[derive(Clone, Copy)]
pub(super) struct NormRopeLastAppendSpec {
    pub x: ValueId,
    pub weight: ValueId,
    pub head_dim: u32,
    pub eps: f32,
    pub positions: ValueId,
    pub rotary_dim: u32,
    pub theta: f32,
    pub interleaved: bool,
    pub inverse: bool,
    pub yarn: Option<Yarn>,
    pub y: ValueId,
    pub cache: ValueId,
    pub write_page: ValueId,
    pub write_offset: ValueId,
}

/// Decoded `NormRope` (tail-turn) parameters for `norm_rope_pair`.
#[derive(Clone, Copy)]
pub(super) struct NormRopeTailSpec {
    pub x: ValueId,
    pub weight: Option<ValueId>,
    pub head_dim: u32,
    pub eps: f32,
    pub positions: ValueId,
    pub rotary_dim: u32,
    pub theta: f32,
    pub interleaved: bool,
    pub inverse: bool,
    pub yarn: Option<Yarn>,
    pub y: ValueId,
}

/// Decoded `hc_fold` parameters from its pure-math sequence.
#[derive(Clone, Copy)]
pub(super) struct HcFoldSpec {
    pub x: ValueId,
    pub streams: ValueId,
    pub post_mix: ValueId,
    pub comb_mix: ValueId,
    pub y: ValueId,
}

/// Decoded `merge_lse` parameters from its pure-math sequence.
#[derive(Clone, Copy)]
pub(super) struct MergeLseSpec {
    pub o1: ValueId,
    pub lse1: ValueId,
    pub o2: ValueId,
    pub lse2: ValueId,
    pub o: ValueId,
    pub lse: ValueId,
}

/// Decoded `hc_rmsnorm_f32` parameters from its 9-op math sequence.
#[derive(Clone, Copy)]
pub(super) struct HcNormSpec {
    pub streams: ValueId,
    pub eps: f32,
    pub y: ValueId,
}

/// Decoded `hc_project` parameters from `Linear::Matmul`.
#[derive(Clone, Copy)]
pub(super) struct HcProjectSpec {
    pub normed: ValueId,
    pub weight: ValueId,
    pub stream_count: u32,
    pub mixes: ValueId,
}

impl Run<'_> {
    /// The e4m3 1x128 planes a sublayer's pre-mix lands its normed row `y`
    /// in beside the bf16 one, for the GEMM that quantizes it next
    /// (`Run::hold_e4m3`): held only where the pre-mix will land them.
    fn hc_pre_held(
        &mut self,
        y: poem_ir::ValueId,
        emits: bool,
    ) -> Result<Option<[u64; 2]>, kernels_cuda::Error> {
        #[cfg(feature = "cuda")]
        if emits {
            return Ok(Some(self.hold_e4m3(y)?));
        }
        let _ = (y, emits);
        Ok(None)
    }

    /// A sublayer's fold and the next sublayer's whole pre-mix: one launch
    /// where the profile's seam rows take it (`kernel.elemwise.hc_mega_from`
    /// to `hc_mega_until`, unread rows left unwritten), else the fold and
    /// [`Run::hc_pre`]'s pre-mix.
    pub(super) fn hc_fold_pre(
        &mut self,
        fold: HcFoldSpec,
        norm: HcNormSpec,
        project: HcProjectSpec,
        gates: &Elemwise,
        rmsnorm: &Elemwise,
    ) -> Result<(), kernels_cuda::Error> {
        if let (
            Elemwise::HcGates {
                scale,
                base,
                gate_eps,
                alpha,
                sinkhorn,
                comb: true,
                post_mix,
                comb_mix,
                ..
            },
            Elemwise::Rmsnorm {
                weight: NormWeight::Scale(weight),
                eps,
                y,
                axis: NormAxis::Row,
                ..
            },
        ) = (gates, rmsnorm)
            && let tuning = self.ctx().tuning()
            && (tuning.hc_mega_from()..=tuning.hc_mega_until()).contains(&self.tensor(*y).rows)
        {
            let emits = self.tensor(*y).width.is_multiple_of(256);
            let held = self.hc_pre_held(*y, emits)?;
            let seam = kernels_cuda::elemwise::hc::Seam {
                x: self.tensor(fold.x),
                streams: self.tensor(fold.streams),
                post_mix: self.tensor(fold.post_mix),
                comb_mix: self.tensor(fold.comb_mix),
                mix_eps: norm.eps,
                hc_fn: self.tensor(project.weight),
                stream_count: project.stream_count,
                gate: kernels_cuda::elemwise::hc::Gate {
                    scale: self.tensor(*scale),
                    base: self.tensor(*base),
                    gate_eps: *gate_eps,
                    alpha: *alpha,
                    sinkhorn: *sinkhorn,
                },
                weight: self.tensor(*weight),
                norm_eps: *eps,
            };
            if kernels_cuda::elemwise::hc::fold_pre(
                self.ctx(),
                seam,
                &mut self.tensor(fold.y),
                held,
                &mut self.tensor(*post_mix),
                &mut self.tensor(*comb_mix),
                &mut self.tensor(*y),
            )? {
                return Ok(());
            }
            // The planes held for the seam's normed row were not landed.
            #[cfg(feature = "cuda")]
            if held.is_some() {
                self.drop_held();
            }
        }
        kernels_cuda::elemwise::hc::fold(
            self.ctx(),
            self.tensor(fold.x),
            self.tensor(fold.streams),
            self.tensor(fold.post_mix),
            self.tensor(fold.comb_mix),
            &mut self.tensor(fold.y),
        )?;
        self.pre_mix(norm, project, gates, rmsnorm)
    }

    /// A sublayer's whole pre-mix: two launches where the profile's tiled
    /// hyper-connection kernels run (unread rows left unwritten), else as traced.
    pub(super) fn hc_pre(
        &mut self,
        norm: HcNormSpec,
        project: HcProjectSpec,
        gates: &Elemwise,
        rmsnorm: &Elemwise,
    ) -> Result<(), kernels_cuda::Error> {
        self.pre_mix(norm, project, gates, rmsnorm)
    }

    /// [`Run::hc_pre`] over its parts.
    fn pre_mix(
        &mut self,
        norm: HcNormSpec,
        project: HcProjectSpec,
        gates: &poem_ir::Elemwise,
        rmsnorm: &poem_ir::Elemwise,
    ) -> Result<(), kernels_cuda::Error> {
        // A prefill's rows: the one-pass projection, then the gates and the
        // norm apart, whose 16-byte forms stream a long fire faster than the
        // block-a-row pre-mix.
        if self.ctx().tuning().hc_tile()
            && self.tensor(norm.streams).rows >= kernels_cuda::elemwise::hc::PRE_WIDE_FROM
            && kernels_cuda::elemwise::hc_project::prenorm_project(
                self.ctx(),
                self.tensor(norm.streams),
                norm.eps,
                self.tensor(project.weight),
                project.stream_count,
                &mut self.tensor(project.mixes),
            )?
        {
            self.elemwise(gates)?;
            // The normed row lands its e4m3 1x128 operand beside it for the
            // GEMMs that read it next, where the profile says
            // (`kernel.elemwise.norm_emit`).
            #[cfg(feature = "cuda")]
            if self.ctx().tuning().norm_emit()
                && let poem_ir::Elemwise::Rmsnorm {
                    x,
                    weight: NormWeight::Scale(weight),
                    eps,
                    y,
                    axis: NormAxis::Row,
                } = rmsnorm
                && self.tensor(*y).width == 4096
            {
                let planes = self.hold_e4m3(*y)?;
                if kernels_cuda::linear::act_quant::rmsnorm_act_quant_e4m3(
                    self.ctx(),
                    self.tensor(*x),
                    self.tensor(*weight),
                    *eps,
                    &mut self.tensor(*y),
                    planes,
                )? {
                    return Ok(());
                }
                self.drop_held();
            }
            return self.elemwise(rmsnorm);
        }
        if self.ctx().tuning().hc_tile()
            && let (
                poem_ir::Elemwise::HcGates {
                    scale,
                    base,
                    gate_eps,
                    alpha,
                    sinkhorn,
                    comb: true,
                    post_mix,
                    comb_mix,
                    ..
                },
                poem_ir::Elemwise::Rmsnorm {
                    weight: NormWeight::Scale(weight),
                    eps,
                    y,
                    axis: NormAxis::Row,
                    ..
                },
            ) = (gates, rmsnorm)
            && let emits = kernels_cuda::elemwise::hc::pre_emits(
                &self.tensor(norm.streams),
                &self.tensor(project.weight),
                &self.tensor(project.mixes),
                project.stream_count,
                &self.tensor(*weight),
                &self.tensor(*y),
            )
            && let held = self.hc_pre_held(*y, emits)?
            && kernels_cuda::elemwise::hc::pre(
                self.ctx(),
                self.tensor(norm.streams),
                norm.eps,
                self.tensor(project.weight),
                project.stream_count,
                &mut self.tensor(project.mixes),
                kernels_cuda::elemwise::hc::Gate {
                    scale: self.tensor(*scale),
                    base: self.tensor(*base),
                    gate_eps: *gate_eps,
                    alpha: *alpha,
                    sinkhorn: *sinkhorn,
                },
                self.tensor(*weight),
                *eps,
                held,
                &mut self.tensor(*post_mix),
                &mut self.tensor(*comb_mix),
                &mut self.tensor(*y),
            )?
        {
            return Ok(());
        }
        kernels_cuda::elemwise::hc::rmsnorm_f32(
            self.ctx(),
            self.tensor(norm.streams),
            norm.eps,
            &mut self.tensor(norm.y),
        )?;
        kernels_cuda::elemwise::hc_project::project(
            self.ctx(),
            self.tensor(project.normed),
            self.tensor(project.weight),
            project.stream_count,
            &mut self.tensor(project.mixes),
        )?;
        self.elemwise(gates)?;
        self.elemwise(rmsnorm)
    }

    /// AttnRes's blend and the norm of its row: in one pass where the
    /// profile says (`kernel.attn_res.fused_norm`) and the row takes it,
    /// else the two.
    pub(super) fn res_blend_rmsnorm(
        &mut self,
        blend: &Elemwise,
        norm: &Elemwise,
    ) -> Result<(), kernels_cuda::Error> {
        if let (
            Elemwise::ResBlend {
                prefix,
                blocks,
                weight: blend_weight,
                eps: blend_eps,
                proj,
                ..
            },
            Elemwise::Rmsnorm {
                weight: NormWeight::Scale(weight),
                eps,
                y,
                axis: NormAxis::Row,
                ..
            },
        ) = (blend, norm)
            && self.ctx().tuning().attn_res_fused_norm()
        {
            let blocks: Vec<kernels_cuda::tensor::Tensor> =
                blocks.iter().map(|b| self.tensor(*b)).collect();
            if kernels_cuda::elemwise::modulate::res_blend_norm(
                self.ctx(),
                self.tensor(*prefix),
                &blocks,
                self.tensor(*blend_weight),
                *blend_eps,
                self.tensor(*proj),
                self.tensor(*weight),
                *eps,
                &mut self.tensor(*y),
            )? {
                return Ok(());
            }
        }
        self.elemwise(blend)?;
        self.elemwise(norm)
    }

    pub(super) fn hc_gates_norm(
        &mut self,
        gates: &Elemwise,
        norm: &Elemwise,
    ) -> Result<(), kernels_cuda::Error> {
        let (
            Elemwise::HcGates {
                normed,
                streams,
                scale,
                base,
                stream_count,
                gate_eps,
                alpha,
                sinkhorn,
                comb: true,
                post_mix,
                comb_mix,
                ..
            },
            Elemwise::Rmsnorm {
                weight: NormWeight::Scale(weight),
                eps,
                y,
                axis: NormAxis::Row,
                ..
            },
        ) = (gates, norm)
        else {
            self.elemwise(gates)?;
            return self.elemwise(norm);
        };
        if self.ctx().tuning().hc_tile() {
            let landed = kernels_cuda::elemwise::hc::gates_norm(
                self.ctx(),
                self.tensor(*normed),
                self.tensor(*streams),
                *stream_count,
                kernels_cuda::elemwise::hc::Gate {
                    scale: self.tensor(*scale),
                    base: self.tensor(*base),
                    gate_eps: *gate_eps,
                    alpha: *alpha,
                    sinkhorn: *sinkhorn,
                },
                self.tensor(*weight),
                *eps,
                &mut self.tensor(*post_mix),
                &mut self.tensor(*comb_mix),
                &mut self.tensor(*y),
            )?;
            if landed {
                return Ok(());
            }
        }
        self.elemwise(gates)?;
        self.elemwise(norm)
    }

    /// A stream norm and the mix projection over it: one pass where the profile's
    /// tiled hyper-connection kernels run (normed rows unwritten), else the two.
    pub(super) fn hc_prenorm_project(
        &mut self,
        norm: HcNormSpec,
        project: HcProjectSpec,
    ) -> Result<(), kernels_cuda::Error> {
        if self.ctx().tuning().hc_tile() {
            let landed = kernels_cuda::elemwise::hc_project::prenorm_project(
                self.ctx(),
                self.tensor(norm.streams),
                norm.eps,
                self.tensor(project.weight),
                project.stream_count,
                &mut self.tensor(project.mixes),
            )?;
            if landed {
                return Ok(());
            }
        }
        kernels_cuda::elemwise::hc::rmsnorm_f32(
            self.ctx(),
            self.tensor(norm.streams),
            norm.eps,
            &mut self.tensor(norm.y),
        )?;
        kernels_cuda::elemwise::hc_project::project(
            self.ctx(),
            self.tensor(project.normed),
            self.tensor(project.weight),
            project.stream_count,
            &mut self.tensor(project.mixes),
        )
    }

    /// A latent attention's prefill, expanded (a KV head a query head, as vLLM's
    /// MLA prefill) from `kernel.mla.expanded_from` rows where it fits, else as traced.
    pub(super) fn mla_prefill_expanded(
        &mut self,
        split: Option<&Attn>,
        absorb_q: &Attn,
        prefill: &Attn,
        absorb_out: &Attn,
    ) -> Result<(), kernels_cuda::Error> {
        #[cfg(feature = "cuda")]
        if let (
            Attn::MlaAbsorbQ {
                q_nope,
                kv_b,
                heads,
                kv_lora_rank,
                nope_dim,
                v_head_dim,
                ..
            },
            Attn::MlaPrefill {
                q,
                q_pe,
                cache,
                window: None,
                sm_scale,
                lse: None,
                selection: None,
                ..
            },
            Attn::MlaAbsorbOut { o, .. },
        ) = (absorb_q, prefill, absorb_out)
        {
            use kernels_cuda::attn::mla::{
                self,
                expand::{ExpandedQ, Heads},
            };
            let mut out = self.tensor(*o);
            let q_pe_t = self.tensor(*q_pe);
            let h = Heads {
                heads: *heads,
                kv_lora_rank: *kv_lora_rank,
                nope: *nope_dim,
                rope: q_pe_t.width / (*heads).max(1),
                v: *v_head_dim,
            };
            if out.rows >= self.ctx().tuning().mla_expanded_from()
                && mla::expand::expanded_takes(&h)
            {
                let queries = match split {
                    Some(Attn::MlaSplitQB { q_b, .. }) => ExpandedQ::Packed(self.tensor(*q_b)),
                    _ => ExpandedQ::Split {
                        q_nope: self.tensor(*q_nope),
                        q_pe: q_pe_t,
                    },
                };
                let kv_b = self.dense_or_decoded(
                    "fused.mla_prefill_expanded",
                    *kv_b,
                    heads * (nope_dim + v_head_dim),
                    *kv_lora_rank,
                )?;
                let qo_indptr = self.ragged(*q).indptr;
                let (pool, first) = self.pool_own(*cache);
                if mla::expand::prefill_expanded(
                    self.ctx(),
                    queries,
                    qo_indptr,
                    &pool,
                    first,
                    kv_b,
                    h,
                    *sm_scale,
                    &mut out,
                )? {
                    return Ok(());
                }
            }
        }
        if let Some(split) = split {
            self.attention(split)?;
        }
        self.attention(absorb_q)?;
        self.attention(prefill)?;
        self.attention(absorb_out)
    }

    /// DeepSeek-V4's attention, then the turn of its output's tail where the
    /// fused op holds one and the pass did not land it.
    pub(super) fn pool_attention(
        &mut self,
        window: &Attn,
        pool: &Attn,
        merge: MergeLseSpec,
        sinked: &Attn,
        rotate: Option<&Elemwise>,
    ) -> Result<(), kernels_cuda::Error> {
        let turned = self.pool_attention_core(window, pool, merge, sinked, rotate)?;
        if let Some(rotate) = rotate
            && !turned
        {
            self.elemwise(rotate)?;
        }
        Ok(())
    }

    /// DeepSeek-V4's attention: the window, the pool, their merge and the
    /// sinks, as the trace had them. The sinked output is the merge's plane.
    /// Whether the pass also turned the output's tail (`rotate`).
    fn pool_attention_core(
        &mut self,
        window: &Attn,
        pool: &Attn,
        merge: MergeLseSpec,
        sinked: &Attn,
        rotate: Option<&Elemwise>,
    ) -> Result<bool, kernels_cuda::Error> {
        const OP: &str = "fused.pool_attention";
        let Attn::Sink {
            sink,
            head_dim,
            o_out,
            ..
        } = sinked
        else {
            return Err(kernels_cuda::Error::Unsupported { op: OP });
        };
        // The output's tail turned back with the output where the turn is
        // DeepSeek-V4's (interleaved, inverse, at the pool's positions).
        let turn = match (rotate, pool) {
            (
                Some(Elemwise::Rope {
                    q,
                    positions: at,
                    head_dim: d,
                    theta,
                    k: None,
                    turn:
                        poem_ir::Turn::Last {
                            rotary_dim,
                            interleaved: true,
                            inverse: true,
                            yarn,
                            ..
                        },
                    ..
                }),
                Attn::PoolLse {
                    positions,
                    selection: None,
                    ..
                }
                | Attn::PoolLse {
                    positions,
                    selection: Some(_),
                    ..
                },
            ) if q == o_out && at == positions && d == head_dim => {
                Some(kernels_cuda::attn::compressed::decode::Turn {
                    dim: *rotary_dim,
                    theta: *theta,
                    yarn: yarn.map(|y| kernels_cuda::elemwise::rope::Yarn {
                        factor: y.factor,
                        beta_fast: y.beta_fast,
                        beta_slow: y.beta_slow,
                        original_max_position: y.original_max_position,
                    }),
                })
            }
            _ => None,
        };
        // A window held above a replay floor the profile may raise
        // (`kernel.sdpa.compressed_replay`): only the fused kernels read the floor.
        let floored = self.ctx().tuning().compressed_replay()
            && matches!(
                window,
                Attn::Prefill {
                    mask: None,
                    selection: None,
                    bias: None,
                    lse: Some(_),
                    ..
                }
            );
        // A decode's rows, up to what the profile says
        // (`kernel.sdpa.compressed_decode_until`): the four in one launch.
        let rows = self.tensor(*o_out).rows;
        // V4.1's FP4 cache from the rows the profile says
        // (`kernel.sdpa.compressed_fp4_pass_from`): the tcgen05 pass.
        let fp4_pass = self.fp4_pass(window, rows);
        if rows <= self.ctx().tuning().compressed_decode_until()
            && !fp4_pass
            && let Some(landed) = self.compressed_decode(window, Some(pool), *sink, *o_out, turn)
        {
            return landed.map(|()| turn.is_some());
        }
        // A prefill's rows, where the profile says
        // (`kernel.sdpa.compressed_prefill_from`): the four in one tcgen05 pass.
        #[cfg(feature = "cuda")]
        if let (
            Attn::Prefill {
                q,
                cache,
                window: span,
                head_dim: d,
                sm_scale,
                floor,
                mask: None,
                selection: None,
                bias: None,
                lse: Some(_),
                ..
            },
            Attn::PoolLse {
                positions,
                request_of_token,
                entries,
                ratio,
                heads,
                selection: None,
                ..
            }
            | Attn::PoolLse {
                positions,
                request_of_token,
                entries,
                ratio,
                heads,
                selection: Some(_),
                ..
            },
        ) = (window, pool)
        {
            use kernels_cuda::attn::compressed::prefill::{self, Pooled};
            let from = self.ctx().tuning().compressed_prefill_from();
            let mut out = self.tensor(*o_out);
            // Its request ids index the whole fire's page tables too.
            if (fp4_pass || from > 0 && out.rows >= from)
                && let (Some(window_pool), Some(entries)) =
                    (self.pool_whole(*cache), self.pool_whole(*entries))
            {
                let selection = match pool {
                    Attn::PoolLse {
                        selection: Some(selection),
                        top_k: Some(top_k),
                        ..
                    } => Some((self.tensor(*selection), *top_k)),
                    _ => None,
                };
                let pooled = Pooled {
                    entries: &entries,
                    ratio: *ratio,
                    selection,
                };
                if prefill::takes(*heads, *d, *span, &window_pool, &pooled) {
                    return prefill::prefill(
                        self.ctx(),
                        OP,
                        self.tensor(*q),
                        self.tensor(*positions),
                        self.tensor(*request_of_token),
                        floor.map(|floor| self.tensor(floor)),
                        self.recorded(),
                        &window_pool,
                        &pooled,
                        self.tensor(*sink),
                        *sm_scale,
                        turn,
                        &mut out,
                    )
                    .map(|()| turn.is_some());
                }
            }
        }
        // DeepSeek's fp8 rows have no other reader, nor has a floored
        // window: the one launch at any width, or a refusal, never the four
        // ops reading them as bf16 (or past the floor).
        if self.fp8_rows(window) || floored {
            return self
                .compressed_decode(window, Some(pool), *sink, *o_out, turn)
                .unwrap_or_else(|| Err(fp8_unread(OP)))
                .map(|()| turn.is_some());
        }
        self.attention(window)?;
        if self.pool_sinked(pool, merge, *sink, *o_out)? {
            return Ok(false);
        }
        self.attention(pool)?;
        let o1_t = self.tensor(merge.o1);
        let lse1_t = self.tensor(merge.lse1);
        let heads = lse1_t.width;
        let head_dim = o1_t.width / heads;
        kernels_cuda::attn::merge::merge_lse(
            self.ctx(),
            o1_t,
            lse1_t,
            self.tensor(merge.o2),
            self.tensor(merge.lse2),
            heads,
            head_dim,
            &mut self.tensor(merge.o),
            &mut self.tensor(merge.lse),
        )?;
        self.attention(sinked).map(|()| false)
    }

    /// The pool's tensor-core walk with the window's partial folded in and
    /// the sinks applied in its epilogue (the merge and the sinks of
    /// `pool_attention` in one launch with the pool), where it takes them.
    fn pool_sinked(
        &mut self,
        pool: &poem_ir::Attn,
        merge: MergeLseSpec,
        sink: poem_ir::ValueId,
        o_out: poem_ir::ValueId,
    ) -> Result<bool, kernels_cuda::Error> {
        let poem_ir::Attn::PoolLse {
            q,
            positions,
            request_of_token,
            selection,
            entries,
            ratio,
            top_k,
            heads,
            head_dim,
            sm_scale,
            ..
        } = pool
        else {
            return Ok(false);
        };
        let selection = match (selection, top_k) {
            (Some(selection), Some(top_k)) => Some((self.tensor(*selection), *top_k)),
            (None, None) => None,
            _ => return Ok(false),
        };
        kernels_cuda::attn::compressed::pool_lse::pool_merge_sink(
            self.ctx(),
            self.tensor(*q),
            self.tensor(*positions),
            self.tensor(*request_of_token),
            selection,
            &self.pool(*entries),
            *ratio,
            *heads,
            *head_dim,
            *sm_scale,
            (self.tensor(merge.o1), self.tensor(merge.lse1)),
            self.tensor(sink),
            &mut self.tensor(o_out),
        )
    }

    /// Whether `window` reads V4.1's FP4 cache at `rows` the profile sends
    /// to the tcgen05 pass (`kernel.sdpa.compressed_fp4_pass_from`).
    fn fp4_pass(&self, window: &poem_ir::Attn, rows: u32) -> bool {
        let from = self.ctx().tuning().compressed_fp4_pass_from();
        from > 0
            && rows >= from
            && matches!(*window, poem_ir::Attn::Prefill { cache, mask: None, selection: None, bias: None, lse: Some(_), .. }
                if matches!(kernels_cuda::attn::compressed::decode::rows_of(&self.pool(cache)),
                    Some(kernels_cuda::attn::compressed::decode::Rows::Mx8)))
    }

    /// Whether `window`'s cache holds DeepSeek's quantized rows.
    fn fp8_rows(&self, window: &poem_ir::Attn) -> bool {
        match *window {
            poem_ir::Attn::Prefill {
                cache,
                mask: None,
                selection: None,
                bias: None,
                lse: Some(_),
                ..
            } => kernels_cuda::attn::compressed::decode::ds_rows(&self.pool(cache)),
            _ => false,
        }
    }

    /// The fire's runtime input `want` asks for, if the trace reads it.
    fn input_of(&self, want: &poem_ir::RuntimeInput) -> Option<poem_ir::ValueId> {
        self.values()
            .iter()
            .position(|decl| matches!(&decl.def, poem_ir::Def::Input(held) if held == want))
            .map(|at| poem_ir::ValueId(at as u32))
    }

    /// DeepSeek-V4's window (a `Prefill` with `lse`), pool if any (`PoolLse`) and
    /// sinks in one launch (`attn::compressed::decode::decode`) into `o_out`; `None` where the
    /// shape doesn't fit or the region reads gathered seats.
    fn compressed_decode(
        &mut self,
        window: &poem_ir::Attn,
        pool: Option<&poem_ir::Attn>,
        sink: poem_ir::ValueId,
        o_out: poem_ir::ValueId,
        turn: Option<kernels_cuda::attn::compressed::decode::Turn>,
    ) -> Option<Result<(), kernels_cuda::Error>> {
        use kernels_cuda::attn::compressed::decode;
        let poem_ir::Attn::Prefill {
            q,
            cache,
            window: Some(span),
            head_dim,
            sm_scale,
            floor,
            mask: None,
            selection: None,
            bias: None,
            lse: Some(_),
            ..
        } = *window
        else {
            return None;
        };
        let (positions, request_of_token, pooled) = match pool {
            Some(
                poem_ir::Attn::PoolLse {
                    positions,
                    request_of_token,
                    entries,
                    ratio,
                    selection: None,
                    ..
                }
                | poem_ir::Attn::PoolLse {
                    positions,
                    request_of_token,
                    entries,
                    ratio,
                    selection: Some(_),
                    ..
                },
            ) => {
                let selection = match pool {
                    Some(poem_ir::Attn::PoolLse {
                        selection: Some(selection),
                        top_k: Some(top_k),
                        ..
                    }) => Some((self.tensor(*selection), *top_k)),
                    _ => None,
                };
                (
                    *positions,
                    *request_of_token,
                    Some((self.pool_whole(*entries)?, *ratio, selection)),
                )
            }
            Some(_) => return None,
            None => (
                self.input_of(&poem_ir::RuntimeInput::Positions)?,
                self.input_of(&poem_ir::RuntimeInput::Geometry {
                    kind: poem_ir::GeomKind::RequestOfToken,
                })?,
                None,
            ),
        };
        let q = self.tensor(q);
        let heads = q.width / head_dim.max(1);
        // The kernel reads each row's request id against the whole fire's
        // page tables, so it reads them whole whatever lanes this region
        // starts at (and not at all where the region reads gathered seats).
        let window_pool = self.pool_whole(cache)?;
        let pooled = pooled
            .as_ref()
            .map(|(entries, ratio, selection)| decode::Pooled {
                entries,
                ratio: *ratio,
                selection: *selection,
            });
        if !decode::takes(self.ctx(), heads, head_dim, &window_pool, pooled.as_ref()) {
            return None;
        }
        Some(decode::decode(
            self.ctx(),
            q,
            self.tensor(positions),
            self.tensor(request_of_token),
            floor.map(|floor| self.tensor(floor)),
            &window_pool,
            span,
            pooled,
            self.tensor(sink),
            heads,
            head_dim,
            sm_scale,
            turn,
            &mut self.tensor(o_out),
        ))
    }

    /// DeepSeek-V4's window and sinks at a prefill's width in the tcgen05
    /// pass (`attn::compressed::prefill::window_only`); `None` where the profile or
    /// the shape keeps it off.
    #[cfg(feature = "cuda")]
    fn compressed_window_prefill(
        &mut self,
        name: &'static str,
        window: &poem_ir::Attn,
        sink: poem_ir::ValueId,
        o_out: poem_ir::ValueId,
    ) -> Option<Result<(), kernels_cuda::Error>> {
        use kernels_cuda::attn::compressed::prefill;
        let poem_ir::Attn::Prefill {
            q,
            cache,
            window: span,
            head_dim,
            sm_scale,
            mask: None,
            selection: None,
            bias: None,
            lse: Some(_),
            ..
        } = *window
        else {
            return None;
        };
        let from = self.ctx().tuning().compressed_prefill_from();
        let mut out = self.tensor(o_out);
        if from == 0 || out.rows < from {
            return None;
        }
        let positions = self.input_of(&poem_ir::RuntimeInput::Positions)?;
        let requests = self.input_of(&poem_ir::RuntimeInput::Geometry {
            kind: poem_ir::GeomKind::RequestOfToken,
        })?;
        let window_pool = self.pool_whole(cache)?;
        let q = self.tensor(q);
        let heads = q.width / head_dim.max(1);
        if !prefill::takes_window(heads, head_dim, span, &window_pool) {
            return None;
        }
        Some(prefill::window_only(
            self.ctx(),
            name,
            q,
            self.tensor(positions),
            self.tensor(requests),
            self.recorded(),
            &window_pool,
            self.tensor(sink),
            sm_scale,
            &mut out,
        ))
    }

    /// A log-sum-exp attention with its sinks: landed in the split's fold
    /// where the profile's warp fold takes them, else by the sink kernel
    /// after, as the pair ran.
    pub(super) fn lse_sink(
        &mut self,
        attn: &Attn,
        sink: ValueId,
        o_out: ValueId,
    ) -> Result<(), kernels_cuda::Error> {
        const OP: &str = "fused.lse_sink";
        // DeepSeek-V4's window and sinks (its layers without a pool, its
        // draft head): the one launch at a decode's rows; over fp8 rows that
        // or a refusal, never the FA2 kernels reading them as bf16.
        if let Attn::Prefill {
            mask: None,
            selection: None,
            bias: None,
            lse: Some(_),
            ..
        } = *attn
        {
            // A prefill's rows, where the profile says
            // (`kernel.sdpa.compressed_prefill_from`): the window in the tcgen05 pass.
            #[cfg(feature = "cuda")]
            if let Some(landed) = self.compressed_window_prefill(OP, attn, sink, o_out) {
                return landed;
            }
            if self.fp8_rows(attn) {
                return self
                    .compressed_decode(attn, None, sink, o_out, None)
                    .unwrap_or_else(|| Err(fp8_unread(OP)));
            }
            let rows = self.tensor(o_out).rows;
            if rows <= self.ctx().tuning().compressed_decode_until()
                && let Some(landed) = self.compressed_decode(attn, None, sink, o_out, None)
            {
                return landed;
            }
        }
        let sinks = self.tensor(sink);
        match *attn {
            Attn::Decode {
                mask,
                q,
                plan,
                cache,
                window,
                head_dim,
                sm_scale,
                o: _,
                lse: Some(lse),
                selection: None,
                bias: None,
                selected: None,
                rel: None,
            } => kernels_cuda::attn::decode_lse_sink(
                self.ctx(),
                self.ragged_q(q),
                self.decode_plan(plan),
                &self.pool_absolute(cache),
                window,
                head_dim,
                sm_scale,
                &mut self.tensor(o_out),
                &mut self.tensor(lse),
                sinks,
                self.applied_masks(mask),
            ),
            Attn::Prefill {
                q,
                plan,
                cache,
                window,
                head_dim,
                kv_heads,
                sm_scale,
                o: _,
                lse: Some(lse),
                // (A floored window is no `lse_sink`'s: the rule takes none.)
                floor: _,
                mask,
                selection: None,
                bias: None,
                causal: true,
                selected: None,
                rel: None,
            } => kernels_cuda::attn::prefill_lse_sink(
                self.ctx(),
                self.ragged_q(q),
                self.prefill_plan(plan),
                &self.pool_absolute(cache),
                window,
                head_dim,
                kv_heads,
                sm_scale,
                &mut self.tensor(o_out),
                &mut self.tensor(lse),
                sinks,
                self.applied_masks(mask),
            ),
            _ => Err(kernels_cuda::Error::Unsupported { op: OP }),
        }
    }

    /// DeepSeek-V4's compressor at its boundaries in one launch where the profile
    /// says (`kernel.elemwise.rows_vec`) and the shape fits, else unfused.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn pool_compress(
        &mut self,
        state_op: Option<&Attn>,
        gather: &Attn,
        weight: ValueId,
        eps: f32,
        latent: ValueId,
        rotate: &Elemwise,
        append: &Attn,
    ) -> Result<(), kernels_cuda::Error> {
        const OP: &str = "fused.pool_compress";
        use kernels_cuda::elemwise::{norm_rope, rope};
        // The state written in the same launch where every request holds
        // one row of this fire (its boundary gathers only its own row of
        // it); else written first, as the trace had it.
        let one_a_request = {
            let window = self.window();
            !window.indptr_host.is_empty()
                && window
                    .indptr_host
                    .windows(2)
                    .all(|lane| lane[1] - lane[0] <= 1)
        };
        let state_rows = match state_op {
            Some(Attn::PoolStateWrite {
                kv,
                score,
                write_page,
                write_offset,
                ..
            }) if one_a_request => Some(kernels_cuda::attn::compressed::pool::StateRows {
                kv: self.tensor(*kv),
                score: self.tensor(*score),
                write_page: self.tensor(*write_page),
                write_offset: self.tensor(*write_offset),
            }),
            _ => None,
        };
        let state_rides = state_rows.is_some();
        if !state_rides && let Some(state) = state_op {
            self.attention(state)?;
        }
        let (
            Attn::PoolGather {
                boundary_pos,
                boundary_req,
                pages,
                ape,
                head_dim,
                ratio,
                entries,
            },
            Elemwise::Rope {
                positions,
                theta,
                k: None,
                turn:
                    poem_ir::Turn::Last {
                        rotary_dim,
                        interleaved,
                        inverse,
                        yarn,
                        ..
                    },
                ..
            },
            Attn::PoolKvAppend { pool: into, .. },
        ) = (gather, rotate, append)
        else {
            return Err(kernels_cuda::Error::Unsupported { op: OP });
        };
        let yarn = yarn.map(|y| rope::Yarn {
            factor: y.factor,
            beta_fast: y.beta_fast,
            beta_slow: y.beta_slow,
            original_max_position: y.original_max_position,
        });
        let slabs = self.slabs(*pages);
        let state = self.pool(*pages);
        let out = self.pool(*into);
        let gather_ape = ape.map_or(slabs.ape, |id| self.tensor(id));
        let landed = kernels_cuda::attn::compressed::pool::compress(
            self.ctx(),
            self.tensor(*boundary_pos),
            self.tensor(*boundary_req),
            &state,
            *head_dim,
            *ratio,
            slabs.state_kv,
            slabs.state_score,
            slabs.stride,
            gather_ape,
            self.tensor(weight),
            eps,
            self.tensor(*positions),
            *rotary_dim,
            *theta,
            *interleaved && !*inverse,
            yarn,
            &out,
            state_rows,
        )?;
        if landed {
            return Ok(());
        }
        if state_rides && let Some(state) = state_op {
            self.attention(state)?;
        }
        self.attention(gather)?;
        norm_rope::norm_rope_last(
            self.ctx(),
            self.tensor(*entries),
            Some(self.tensor(weight)),
            *head_dim,
            eps,
            self.tensor(*positions),
            *rotary_dim,
            *theta,
            *interleaved,
            *inverse,
            yarn,
            &mut self.tensor(latent),
        )?;
        self.attention(append)
    }

    /// An index's queries turned as the ranking loads them where its scorer
    /// can (the tensor-core one, interleaved forward turns); else the turn,
    /// then the ranking, as the unfused ops fire them.
    pub(super) fn index_topk_rope(
        &mut self,
        rotate: &Elemwise,
        rank: &Attn,
    ) -> Result<(), kernels_cuda::Error> {
        if let (
            Elemwise::Rope {
                q,
                positions,
                head_dim,
                theta,
                k: None,
                turn:
                    poem_ir::Turn::Last {
                        rotary_dim,
                        interleaved: true,
                        inverse: false,
                        yarn,
                        ..
                    },
                ..
            },
            Attn::IndexTopk {
                weights,
                keys,
                heads,
                head_dim: rank_dim,
                top_k,
                ratio,
                score: poem_ir::IndexScore::Pooled,
                selection,
                ..
            },
        ) = (rotate, rank)
            && head_dim == rank_dim
        {
            let turn = kernels_cuda::attn::index::QueryTurn {
                positions: self.tensor(*positions),
                dim: *rotary_dim,
                theta: *theta,
                yarn: yarn.map(|y| kernels_cuda::elemwise::rope::Yarn {
                    factor: y.factor,
                    beta_fast: y.beta_fast,
                    beta_slow: y.beta_slow,
                    original_max_position: y.original_max_position,
                }),
            };
            let landed = kernels_cuda::attn::index::topk_turned(
                self.ctx(),
                self.ragged_lanes(*q),
                weights.map(|w| self.tensor(w)),
                &self.pool(*keys),
                *heads,
                *head_dim,
                *top_k,
                *ratio,
                turn,
                &mut self.tensor(*selection),
            )?;
            if landed {
                return Ok(());
            }
        }
        self.elemwise(rotate)?;
        self.attention(rank)
    }

    /// DeepSeek-V4's q and kv planes normed and rotated in one launch (kv written
    /// as its fp8 row there, or after to a bf16 pool) under `kernel.elemwise.rows_vec`
    /// where the shape fits; else each as its own fused op.
    pub(super) fn norm_rope_pair(
        &mut self,
        q: NormRopeTailSpec,
        kv: NormRopeLastAppendSpec,
    ) -> Result<(), kernels_cuda::Error> {
        use kernels_cuda::elemwise::{norm_rope, rope};
        let alike = q.weight.is_none()
            && q.positions == kv.positions
            && q.rotary_dim == kv.rotary_dim
            && q.theta.to_bits() == kv.theta.to_bits()
            && q.interleaved
            && kv.interleaved
            && !q.inverse
            && !kv.inverse
            && q.yarn == kv.yarn;
        if alike {
            let pool = self.pool(kv.cache);
            let fp8 = kernels_cuda::attn::compressed::decode::fp8_ds(&pool);
            let yarn = q.yarn.map(|y| rope::Yarn {
                factor: y.factor,
                beta_fast: y.beta_fast,
                beta_slow: y.beta_slow,
                original_max_position: y.original_max_position,
            });
            let landed = norm_rope::norm_rope_pair(
                self.ctx(),
                norm_rope::Side {
                    x: self.tensor(q.x),
                    head_dim: q.head_dim,
                    eps: q.eps,
                    y: &mut self.tensor(q.y),
                },
                norm_rope::Side {
                    x: self.tensor(kv.x),
                    head_dim: kv.head_dim,
                    eps: kv.eps,
                    y: &mut self.tensor(kv.y),
                },
                self.tensor(kv.weight),
                self.tensor(q.positions),
                q.rotary_dim,
                q.theta,
                yarn,
                fp8.then_some(norm_rope::Append {
                    pool: &pool,
                    write_page: self.tensor(kv.write_page),
                    write_offset: self.tensor(kv.write_offset),
                }),
            )?;
            if landed {
                if fp8 {
                    return Ok(());
                }
                if kernels_cuda::attn::compressed::decode::ds_rows(&pool) {
                    // V4.1's rows: the write quantizes them apart.
                    return kernels_cuda::attn::compressed::kv_fp8::append(
                        self.ctx(),
                        self.ragged_lanes(kv.y).data,
                        &pool,
                        self.tensor(kv.write_page),
                        self.tensor(kv.write_offset),
                    );
                }
                return kernels_cuda::attn::kv_append_shared(
                    self.ctx(),
                    self.ragged_lanes(kv.y),
                    &pool,
                    self.tensor(kv.write_page),
                    self.tensor(kv.write_offset),
                );
            }
        }
        norm_rope::norm_rope_last(
            self.ctx(),
            self.tensor(q.x),
            q.weight.map(|w| self.tensor(w)),
            q.head_dim,
            q.eps,
            self.tensor(q.positions),
            q.rotary_dim,
            q.theta,
            q.interleaved,
            q.inverse,
            q.yarn.map(|y| rope::Yarn {
                factor: y.factor,
                beta_fast: y.beta_fast,
                beta_slow: y.beta_slow,
                original_max_position: y.original_max_position,
            }),
            &mut self.tensor(q.y),
        )?;
        self.norm_rope_last_append(kv)
    }

    /// DeepSeek-V4's kv plane normed, rotated and written in one launch into a pool
    /// of DeepSeek's fp8 rows (under `kernel.elemwise.rows_vec`); else unfused.
    pub(super) fn norm_rope_last_append(
        &mut self,
        spec: NormRopeLastAppendSpec,
    ) -> Result<(), kernels_cuda::Error> {
        use kernels_cuda::elemwise::{norm_rope, rope};
        let pool = self.pool(spec.cache);
        let yarn = spec.yarn.map(|y| rope::Yarn {
            factor: y.factor,
            beta_fast: y.beta_fast,
            beta_slow: y.beta_slow,
            original_max_position: y.original_max_position,
        });
        let fp8 = kernels_cuda::attn::compressed::decode::fp8_ds(&pool);
        let landed = norm_rope::norm_rope_last_append(
            self.ctx(),
            self.tensor(spec.x),
            self.tensor(spec.weight),
            spec.head_dim,
            spec.eps,
            self.tensor(spec.positions),
            spec.rotary_dim,
            spec.theta,
            spec.interleaved,
            spec.inverse,
            yarn,
            &mut self.tensor(spec.y),
            fp8.then_some(norm_rope::Append {
                pool: &pool,
                write_page: self.tensor(spec.write_page),
                write_offset: self.tensor(spec.write_offset),
            }),
        )?;
        if landed {
            return Ok(());
        }
        norm_rope::norm_rope_last(
            self.ctx(),
            self.tensor(spec.x),
            Some(self.tensor(spec.weight)),
            spec.head_dim,
            spec.eps,
            self.tensor(spec.positions),
            spec.rotary_dim,
            spec.theta,
            spec.interleaved,
            spec.inverse,
            yarn,
            &mut self.tensor(spec.y),
        )?;
        if kernels_cuda::attn::compressed::decode::ds_rows(&pool) {
            kernels_cuda::attn::compressed::kv_fp8::append(
                self.ctx(),
                self.ragged_lanes(spec.y).data,
                &pool,
                self.tensor(spec.write_page),
                self.tensor(spec.write_offset),
            )
        } else {
            kernels_cuda::attn::kv_append_shared(
                self.ctx(),
                self.ragged_lanes(spec.y),
                &pool,
                self.tensor(spec.write_page),
                self.tensor(spec.write_offset),
            )
        }
    }
}

/// A read of DeepSeek's fp8 rows nothing here takes: refused, as no other
/// reader knows the plane.
fn fp8_unread(op: &'static str) -> kernels_cuda::Error {
    kernels_cuda::Error::Backend {
        op,
        detail: "the cache holds DeepSeek's fp8 rows and only `attn::compressed::decode::decode` reads them; \
                 it does not take this shape or this region's gathered seats"
            .to_string(),
    }
}
