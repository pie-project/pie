use crate::kernels_cuda::gather;
use poem_exec::{DispatchGather, KernelError};
use poem_ir::{Gather, Operands};

use crate::run::Run;

fn gather_comm_rank(
    ctx: &crate::kernels_cuda::Ctx,
    op: &'static str,
) -> Result<u32, crate::kernels_cuda::Error> {
    #[cfg(feature = "rocm")]
    {
        gather::rows::comm_rank(ctx, op)
    }
    #[cfg(not(feature = "rocm"))]
    {
        gather::comm_rank(ctx, op)
    }
}

impl DispatchGather for Run<'_> {
    fn dispatch(&mut self, op: &Gather) -> Result<(), KernelError> {
        use poem_ir::Operands;
        let mut outputs = Vec::new();
        op.outputs(&mut outputs);
        let ran = if outputs.first().is_some_and(|out| self.scaled_shaped(*out)) {
            self.unseated_mut(|this| this.gather(op))
        } else {
            self.gather(op)
        };
        ran.map_err(crate::error::kernel)
    }
}

impl Run<'_> {
    fn try_gather_primitive(
        &mut self,
        op: &'static str,
        ins: Vec<Option<poem_ir::ValueId>>,
        outs: Vec<Option<poem_ir::ValueId>>,
        attrs: Vec<poem_ir::BoundAttr>,
        meta: crate::plugins::PrimitiveMeta,
    ) -> Result<bool, crate::kernels_cuda::Error> {
        let Some(packs) = self.loaded_packs() else {
            return Ok(false);
        };
        if !packs.has_primitive(op) {
            return Ok(false);
        }
        let call = poem_ir::BoundCall {
            symbol: op.to_owned(),
            alt: 0,
            ins: ins.into(),
            outs: outs.into(),
            attrs: attrs.into(),
        };
        packs
            .try_dispatch_primitive(self, &call, meta)
            .map_err(|e| crate::kernels_cuda::Error::Backend {
                op,
                detail: format!("{e}"),
            })
    }

    fn push_u64_lo_hi_slices(
        attrs: &mut Vec<poem_ir::BoundAttr>,
        mults: &[u64],
        primes: &[u64],
        offsets: &[u64],
    ) {
        for i in 0..4 {
            attrs.push(poem_ir::BoundAttr::U32(
                mults.get(i).copied().unwrap_or(0) as u32
            ));
        }
        for i in 0..4 {
            attrs.push(poem_ir::BoundAttr::U32(
                (mults.get(i).copied().unwrap_or(0) >> 32) as u32,
            ));
        }
        for i in 0..32 {
            attrs.push(poem_ir::BoundAttr::U32(
                primes.get(i).copied().unwrap_or(0) as u32
            ));
        }
        for i in 0..32 {
            attrs.push(poem_ir::BoundAttr::U32(
                (primes.get(i).copied().unwrap_or(0) >> 32) as u32,
            ));
        }
        for i in 0..32 {
            attrs.push(poem_ir::BoundAttr::U32(
                offsets.get(i).copied().unwrap_or(0) as u32,
            ));
        }
        for i in 0..32 {
            attrs.push(poem_ir::BoundAttr::U32(
                (offsets.get(i).copied().unwrap_or(0) >> 32) as u32,
            ));
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn try_gather_embed(
        &mut self,
        ids: poem_ir::ValueId,
        table: poem_ir::ValueId,
        weights: Option<poem_ir::ValueId>,
        scales: Option<poem_ir::ValueId>,
        y: poem_ir::ValueId,
        mode: u32,
        vocab: u32,
        concat: bool,
        aligned16: bool,
        vocab_offset: u32,
        band: u32,
        group: u32,
        code_bits: u32,
        codes_ptr: u64,
        meta: crate::plugins::PrimitiveMeta,
    ) -> Result<bool, crate::kernels_cuda::Error> {
        self.try_gather_primitive(
            "gather.embed",
            vec![Some(ids), Some(table), weights, scales],
            vec![Some(y)],
            vec![
                poem_ir::BoundAttr::U32(mode),
                poem_ir::BoundAttr::U32(vocab),
                poem_ir::BoundAttr::Bool(concat),
                poem_ir::BoundAttr::Bool(aligned16),
                poem_ir::BoundAttr::U32(vocab_offset),
                poem_ir::BoundAttr::U32(band),
                poem_ir::BoundAttr::U32(group),
                poem_ir::BoundAttr::U32(code_bits),
                poem_ir::BoundAttr::U32(codes_ptr as u32),
                poem_ir::BoundAttr::U32((codes_ptr >> 32) as u32),
            ],
            meta,
        )
    }

    fn dispatch_gather_slice(
        &mut self,
        x: poem_ir::ValueId,
        offset: u32,
        width: u32,
        y: poem_ir::ValueId,
    ) -> Result<(), crate::kernels_cuda::Error> {
        if self.try_gather_primitive(
            "gather.slice",
            vec![Some(x)],
            vec![Some(y)],
            vec![
                poem_ir::BoundAttr::U32(offset),
                poem_ir::BoundAttr::U32(width),
            ],
            crate::plugins::PrimitiveMeta::default(),
        )? {
            return Ok(());
        }
        gather::slice(
            self.ctx(),
            self.tensor(x),
            offset,
            width,
            &mut self.tensor(y),
        )
    }

    fn gather(&mut self, op: &Gather) -> Result<(), crate::kernels_cuda::Error> {
        match op {
            Gather::NgramIds {
                ids,
                state,
                eos,
                mults,
                primes,
                offsets,
                heads_per_ngram,
                map,
                ngram_ids,
            } => {
                let step = self.is_step_window();
                let pool = self.recurrent_absolute(*state);
                // A buffering fire's lanes read and land rows of their buffer,
                // and a gated step stores no window its lane's gate holds back.
                if self.rs_buffering() || (step && !pool.write_state_mask.is_absent()) {
                    const OP: &str = "gather.ngram_ids";
                    let planes: Vec<_> = self.rs_window(OP, *state)?.into_iter().collect();
                    let carry = self.rs_carry(OP, &planes, &pool)?;
                    let lanes = (!step).then(|| self.ragged_lanes(*ids));
                    return crate::kernels_cuda::gather::ngram_ids_carried(
                        self.ctx(),
                        lanes.as_ref().map_or_else(|| self.tensor(*ids), |l| l.data),
                        lanes.as_ref().map(|l| l.indptr),
                        &pool,
                        *eos,
                        mults,
                        primes,
                        offsets,
                        *heads_per_ngram,
                        map.map(|id| self.tensor(id)),
                        &mut self.tensor(*ngram_ids),
                        &carry,
                    );
                }
                if step {
                    if mults.len() >= 2
                        && mults.len() <= 4
                        && primes.len() == offsets.len()
                        && !primes.is_empty()
                        && primes.len() <= 32
                        && primes.len() == (mults.len() - 1) * (*heads_per_ngram as usize)
                        && self
                            .loaded_packs()
                            .is_some_and(|p| p.has_primitive("gather.ngram_ids"))
                    {
                        let mut attrs = Vec::with_capacity(149);
                        attrs.extend([
                            poem_ir::BoundAttr::Bool(false),
                            poem_ir::BoundAttr::U32(0),
                            poem_ir::BoundAttr::U32(mults.len() as u32),
                            poem_ir::BoundAttr::U32(primes.len() as u32),
                            poem_ir::BoundAttr::U32(*heads_per_ngram),
                            poem_ir::BoundAttr::U32(*eos),
                            poem_ir::BoundAttr::U32(1),
                            poem_ir::BoundAttr::Bool(true),
                            poem_ir::BoundAttr::U32(0),
                            poem_ir::BoundAttr::U32(0),
                            poem_ir::BoundAttr::U32(0),
                            poem_ir::BoundAttr::U32(0),
                            poem_ir::BoundAttr::U32(0),
                            poem_ir::BoundAttr::U32(0),
                        ]);
                        Self::push_u64_lo_hi_slices(&mut attrs, mults, primes, offsets);
                        if self.try_gather_primitive(
                            "gather.ngram_ids",
                            vec![Some(*ids), Some(*state), *map],
                            vec![Some(*ngram_ids)],
                            attrs,
                            crate::plugins::PrimitiveMeta {
                                state_cache: Some(*state),
                                ..Default::default()
                            },
                        )? {
                            return Ok(());
                        }
                    }
                    // The kernel reads a lane's state at its lane in the fire
                    // under a stage, as every state op's does.
                    return crate::kernels_cuda::gather::ngram_ids(
                        self.ctx(),
                        self.tensor(*ids),
                        &self.recurrent_absolute(*state),
                        *eos,
                        mults,
                        primes,
                        offsets,
                        *heads_per_ngram,
                        map.map(|id| self.tensor(id)),
                        &mut self.tensor(*ngram_ids),
                    );
                }
                let tail = self.recurrent_tail_absolute(*state);
                if tail.is_none()
                    && mults.len() >= 2
                    && mults.len() <= 4
                    && primes.len() == offsets.len()
                    && !primes.is_empty()
                    && primes.len() <= 32
                    && primes.len() == (mults.len() - 1) * (*heads_per_ngram as usize)
                    && self
                        .loaded_packs()
                        .is_some_and(|p| p.has_primitive("gather.ngram_ids"))
                {
                    let r_lanes = self.ragged_lanes(*ids);
                    let r_q = self.ragged_q(*ids);
                    if r_lanes.indptr.ptr == r_q.indptr.ptr
                        && let Some(lanes) = r_lanes.indptr.rows.checked_sub(1)
                        && lanes > 0
                    {
                        let pool = self.recurrent_absolute(*state);
                        let mut attrs = Vec::with_capacity(149);
                        attrs.extend([
                            poem_ir::BoundAttr::Bool(true),
                            poem_ir::BoundAttr::U32(lanes),
                            poem_ir::BoundAttr::U32(mults.len() as u32),
                            poem_ir::BoundAttr::U32(primes.len() as u32),
                            poem_ir::BoundAttr::U32(*heads_per_ngram),
                            poem_ir::BoundAttr::U32(*eos),
                            poem_ir::BoundAttr::U32(1),
                            poem_ir::BoundAttr::Bool(pool.write_state),
                            poem_ir::BoundAttr::U32(pool.write_state_mask.ptr as u32),
                            poem_ir::BoundAttr::U32((pool.write_state_mask.ptr >> 32) as u32),
                            poem_ir::BoundAttr::U32(pool.commit_len.ptr as u32),
                            poem_ir::BoundAttr::U32((pool.commit_len.ptr >> 32) as u32),
                            poem_ir::BoundAttr::U32(pool.begin_at.ptr as u32),
                            poem_ir::BoundAttr::U32((pool.begin_at.ptr >> 32) as u32),
                        ]);
                        Self::push_u64_lo_hi_slices(&mut attrs, mults, primes, offsets);
                        if self.try_gather_primitive(
                            "gather.ngram_ids",
                            vec![Some(*ids), Some(*state), *map],
                            vec![Some(*ngram_ids)],
                            attrs,
                            crate::plugins::PrimitiveMeta {
                                state_cache: Some(*state),
                                ragged_slot: Some(*ids),
                                ..Default::default()
                            },
                        )? {
                            return Ok(());
                        }
                    }
                }
                crate::kernels_cuda::gather::ngram_ids_chunked(
                    self.ctx(),
                    self.ragged_lanes(*ids),
                    &self.recurrent_absolute(*state),
                    *eos,
                    mults,
                    primes,
                    offsets,
                    *heads_per_ngram,
                    map.map(|id| self.tensor(id)),
                    &mut self.tensor(*ngram_ids),
                )?;
                let Some(tail) = tail else { return Ok(()) };
                crate::kernels_cuda::gather::ngram_ids_chunked(
                    self.ctx(),
                    self.ragged_lanes(*ids),
                    &tail,
                    *eos,
                    mults,
                    primes,
                    offsets,
                    *heads_per_ngram,
                    map.map(|id| self.tensor(id)),
                    &mut self.tensor(*ngram_ids),
                )
            }
            Gather::Embed {
                ids,
                table,
                vocab,
                y,
                weights: None,
                scales: None,
                concat: false,
                ..
            } => match self.maybe_planes(*table) {
                Some((codes, ..))
                    if matches!(
                        codes.dtype,
                        poem_ir::Dtype::Nvfp4 | poem_ir::Dtype::E4m3tensor
                    ) =>
                {
                    Err(crate::kernels_cuda::Error::Backend {
                        op: "gather.embed",
                        detail: "an nvfp4 table has no cuda gather; its rows are read as \
                                 bf16 or affine codes"
                            .to_string(),
                    })
                }
                // GGUF's Q4_0 and Q8_0 tables as they land: offset-binary codes
                // under f16 gains, no bias plane. Not routed on rocm, where the
                // kernel has never run (its load refuses such a table).
                #[cfg(not(feature = "rocm"))]
                Some((codes, scales, None))
                    if matches!(codes.dtype, poem_ir::Dtype::I4g32 | poem_ir::Dtype::I8g32) =>
                {
                    crate::kernels_cuda::gather::embed_offset_binary(
                        self.ctx(),
                        self.tensor(*ids),
                        codes,
                        scales,
                        *vocab,
                        &mut self.tensor(*y),
                    )
                }
                #[cfg(not(feature = "rocm"))]
                Some((codes, scales, biases)) => {
                    let yt = self.tensor(*y);
                    if biases.is_some()
                        && yt.width > 0
                        && (codes.width == yt.width || codes.width * 2 == yt.width)
                        && scales.rows > 0
                    {
                        let band = scales.rows;
                        let per_row = scales.width / 2;
                        let whole_or_band =
                            band == *vocab || (band < *vocab && vocab.is_multiple_of(band));
                        if whole_or_band && per_row != 0 && yt.width.is_multiple_of(per_row) {
                            let group = yt.width / per_row;
                            let code_bits = if codes.width == yt.width { 8 } else { 4 };
                            let vocab_offset = if band < *vocab {
                                gather::comm_rank(self.ctx(), "gather.embed")?.saturating_mul(band)
                            } else {
                                0
                            };
                            if self.try_gather_embed(
                                *ids,
                                *table,
                                None,
                                None,
                                *y,
                                6,
                                *vocab,
                                false,
                                false,
                                vocab_offset,
                                band,
                                group,
                                code_bits,
                                codes.ptr,
                                crate::plugins::PrimitiveMeta::default(),
                            )? {
                                return Ok(());
                            }
                        }
                    }
                    crate::kernels_cuda::gather::embed_mlx_affine(
                        self.ctx(),
                        self.tensor(*ids),
                        codes,
                        scales,
                        biases,
                        *vocab,
                        crate::kernels_cuda::linear::moe::GroupSeat::RESIDENT,
                        &mut self.tensor(*y),
                    )
                }
                #[cfg(feature = "rocm")]
                Some((codes, scales, biases)) => crate::kernels_cuda::gather::embed_mlx_affine(
                    self.ctx(),
                    self.tensor(*ids),
                    codes,
                    scales,
                    biases,
                    *vocab,
                    &mut self.tensor(*y),
                ),
                // A ROCm build holds no PTQ1_0 bank as stored
                // (`UNREAD_STORED`): its tables come widened.
                #[cfg(not(feature = "rocm"))]
                None if self.tensor(*table).dtype == poem_ir::Dtype::Ptq1_0 => {
                    crate::kernels_cuda::gather::embed_ptq1_0(
                        self.ctx(),
                        self.tensor(*ids),
                        self.tensor(*table),
                        *vocab,
                        &mut self.tensor(*y),
                    )
                }
                // A GGUF Q2_K or Q3_K table stored as it is (the tied one a
                // head reads as stored), or a rank's band of it: its rows
                // decoded as they land.
                #[cfg(not(feature = "rocm"))]
                None if crate::kernels_cuda::gather::k_quant_block(self.tensor(*table).dtype)
                    .is_some() =>
                {
                    crate::kernels_cuda::gather::embed_kquant(
                        self.ctx(),
                        self.tensor(*ids),
                        self.tensor(*table),
                        *vocab,
                        &mut self.tensor(*y),
                    )
                }
                None if self.tensor(*table).rows < *vocab => {
                    {
                        let tbl = self.tensor(*table);
                        if tbl.rows > 0 {
                            let vocab_offset = gather_comm_rank(self.ctx(), "gather.embed")?
                                .saturating_mul(tbl.rows);
                            if self.try_gather_embed(
                                *ids,
                                *table,
                                None,
                                None,
                                *y,
                                1,
                                *vocab,
                                false,
                                false,
                                vocab_offset,
                                0,
                                0,
                                0,
                                0,
                                crate::plugins::PrimitiveMeta::default(),
                            )? {
                                return Ok(());
                            }
                        }
                    }
                    gather::embed_vocab_shard(
                        self.ctx(),
                        self.tensor(*ids),
                        self.tensor(*table),
                        &mut self.tensor(*y),
                    )
                }
                None => {
                    {
                        let rows_at = self.row_table(*table);
                        if rows_at.table == 0 {
                            let tbl = self.tensor(*table);
                            let yt = self.tensor(*y);
                            let aligned16 = (tbl.ptr & 15) == 0 && (yt.ptr & 15) == 0;
                            if self.try_gather_embed(
                                *ids,
                                *table,
                                None,
                                None,
                                *y,
                                0,
                                *vocab,
                                false,
                                aligned16,
                                0,
                                0,
                                0,
                                0,
                                0,
                                crate::plugins::PrimitiveMeta::default(),
                            )? {
                                return Ok(());
                            }
                        }
                    }
                    gather::embed_tabled(
                        self.ctx(),
                        self.tensor(*ids),
                        self.tensor(*table),
                        self.row_table(*table),
                        *vocab,
                        &mut self.tensor(*y),
                    )
                }
            },
            Gather::Embed {
                ids,
                table,
                scales: Some(scales),
                vocab,
                y,
                weights: None,
                concat: true,
            } => {
                // Streamed by its rows: its codes and its exponents each
                // through their row table, or neither.
                let codes_at = self.row_table(*table);
                let scales_at = self.row_table(*scales);
                let rows = match (codes_at.table != 0, scales_at.table != 0) {
                    (true, true) => Some((codes_at, scales_at)),
                    (false, false) => None,
                    _ => {
                        return Err(crate::kernels_cuda::Error::Backend {
                            op: "gather.embed",
                            detail: "mxfp8 codes and exponents streamed apart".to_string(),
                        });
                    }
                };
                if rows.is_none() {
                    let ids_t = self.tensor(*ids);
                    let tbl = self.tensor(*table);
                    let sc = self.tensor(*scales);
                    let yt = self.tensor(*y);
                    if ids_t.width > 0 && yt.width > 0 && yt.width.is_multiple_of(ids_t.width) {
                        let width = yt.width / ids_t.width;
                        let held = u64::from(tbl.rows) * u64::from(tbl.width);
                        let sc_bytes = u64::from(sc.rows) * u64::from(sc.width);
                        if held == u64::from(*vocab) * u64::from(width)
                            && sc_bytes == held / 32
                            && self.try_gather_embed(
                                *ids,
                                *table,
                                None,
                                Some(*scales),
                                *y,
                                4,
                                *vocab,
                                true,
                                (tbl.ptr & 15) == 0,
                                0,
                                0,
                                0,
                                0,
                                0,
                                crate::plugins::PrimitiveMeta::default(),
                            )?
                        {
                            return Ok(());
                        }
                    }
                }
                crate::kernels_cuda::gather::embed_concat_mxfp8(
                    self.ctx(),
                    self.tensor(*ids),
                    self.tensor(*table),
                    self.tensor(*scales),
                    rows,
                    *vocab,
                    &mut self.tensor(*y),
                )
            }
            Gather::Embed {
                ids,
                table,
                scales: None,
                vocab,
                y,
                weights: None,
                concat: true,
            } => match self.maybe_planes(*table) {
                #[cfg(not(feature = "rocm"))]
                Some((codes, ..)) if codes.dtype == poem_ir::Dtype::Nvfp4 => {
                    Err(crate::kernels_cuda::Error::Backend {
                        op: "gather.embed",
                        detail: "an nvfp4 table has no cuda gather; its rows are read as \
                                 bf16 or affine codes"
                            .to_string(),
                    })
                }
                #[cfg(not(feature = "rocm"))]
                Some((codes, scales, _)) if codes.dtype == poem_ir::Dtype::E4m3tensor => {
                    let ids_t = self.tensor(*ids);
                    let yt = self.tensor(*y);
                    if ids_t.width > 0 && yt.width > 0 && yt.width.is_multiple_of(ids_t.width) {
                        let width = yt.width / ids_t.width;
                        let held = u64::from(codes.rows) * u64::from(codes.width);
                        if held == u64::from(*vocab) * u64::from(width)
                            && scales.rows * scales.width == 4
                            && self.try_gather_embed(
                                *ids,
                                *table,
                                None,
                                None,
                                *y,
                                5,
                                *vocab,
                                true,
                                (codes.ptr & 15) == 0,
                                0,
                                0,
                                0,
                                0,
                                codes.ptr,
                                crate::plugins::PrimitiveMeta::default(),
                            )?
                        {
                            return Ok(());
                        }
                    }
                    crate::kernels_cuda::gather::embed_concat_e4m3(
                        self.ctx(),
                        self.tensor(*ids),
                        codes,
                        scales,
                        *vocab,
                        &mut self.tensor(*y),
                    )
                }
                #[cfg(not(feature = "rocm"))]
                Some((codes, scales, biases)) => {
                    let ids_t = self.tensor(*ids);
                    let yt = self.tensor(*y);
                    if biases.is_some()
                        && ids_t.width > 0
                        && yt.width > 0
                        && yt.width.is_multiple_of(ids_t.width)
                        && scales.rows == *vocab
                    {
                        let width = yt.width / ids_t.width;
                        let per_row = scales.width / 2;
                        if per_row != 0 && width.is_multiple_of(per_row) {
                            let group = width / per_row;
                            if self.try_gather_embed(
                                *ids,
                                *table,
                                None,
                                None,
                                *y,
                                6,
                                *vocab,
                                true,
                                false,
                                0,
                                *vocab,
                                group,
                                4,
                                codes.ptr,
                                crate::plugins::PrimitiveMeta::default(),
                            )? {
                                return Ok(());
                            }
                        }
                    }
                    crate::kernels_cuda::gather::embed_concat_mlxu4(
                        self.ctx(),
                        self.tensor(*ids),
                        codes,
                        scales,
                        biases,
                        *vocab,
                        crate::kernels_cuda::linear::moe::GroupSeat::RESIDENT,
                        &mut self.tensor(*y),
                    )
                }
                #[cfg(feature = "rocm")]
                Some((codes, scales, biases)) => crate::kernels_cuda::gather::embed_concat_mlxu4(
                    self.ctx(),
                    self.tensor(*ids),
                    codes,
                    scales,
                    biases,
                    *vocab,
                    &mut self.tensor(*y),
                ),
                None => {
                    {
                        let tbl = self.tensor(*table);
                        let held = tbl.rows.min(*vocab);
                        let vocab_offset = if held < *vocab {
                            gather_comm_rank(self.ctx(), "gather.embed")?.saturating_mul(held)
                        } else {
                            0
                        };
                        if self.try_gather_embed(
                            *ids,
                            *table,
                            None,
                            None,
                            *y,
                            2,
                            *vocab,
                            true,
                            false,
                            vocab_offset,
                            0,
                            0,
                            0,
                            0,
                            crate::plugins::PrimitiveMeta::default(),
                        )? {
                            return Ok(());
                        }
                    }
                    crate::kernels_cuda::gather::embed_concat(
                        self.ctx(),
                        self.tensor(*ids),
                        self.tensor(*table),
                        *vocab,
                        &mut self.tensor(*y),
                    )
                }
            },
            Gather::SplitQkvPadded {
                packed,
                heads,
                widths,
                head_dim,
                q,
                k,
                v,
            } => {
                {
                    let aligned16 = [
                        self.tensor(*packed).ptr,
                        self.tensor(*q).ptr,
                        self.tensor(*k).ptr,
                        self.tensor(*v).ptr,
                    ]
                    .iter()
                    .all(|p| p % 16 == 0);
                    if self.try_gather_primitive(
                        "gather.split_qkv_padded",
                        vec![Some(*packed)],
                        vec![Some(*q), Some(*k), Some(*v)],
                        vec![
                            poem_ir::BoundAttr::U32(heads[0]),
                            poem_ir::BoundAttr::U32(heads[1]),
                            poem_ir::BoundAttr::U32(widths[0]),
                            poem_ir::BoundAttr::U32(widths[1]),
                            poem_ir::BoundAttr::U32(*head_dim),
                            poem_ir::BoundAttr::Bool(aligned16),
                        ],
                        crate::plugins::PrimitiveMeta::default(),
                    )? {
                        return Ok(());
                    }
                }
                gather::split_qkv_padded(
                    self.ctx(),
                    self.tensor(*packed),
                    *heads,
                    *widths,
                    *head_dim,
                    &mut self.tensor(*q),
                    &mut self.tensor(*k),
                    &mut self.tensor(*v),
                )
            }
            Gather::SplitHeads {
                x,
                heads,
                left_dim,
                right_dim,
                left,
                right,
            } => {
                let src = self.tensor(*x);
                {
                    let aligned16 = [src.ptr, self.tensor(*left).ptr, self.tensor(*right).ptr]
                        .iter()
                        .all(|p| p % 16 == 0);
                    if self.try_gather_primitive(
                        "gather.split_heads",
                        vec![Some(*x)],
                        vec![Some(*left), Some(*right)],
                        vec![
                            poem_ir::BoundAttr::U32(*heads),
                            poem_ir::BoundAttr::U32(*left_dim),
                            poem_ir::BoundAttr::U32(*right_dim),
                            poem_ir::BoundAttr::Bool(aligned16),
                        ],
                        crate::plugins::PrimitiveMeta::default(),
                    )? {
                        return Ok(());
                    }
                }
                if left_dim == right_dim && src.dtype == poem_ir::Dtype::Bf16 {
                    gather::split_q_gate(
                        self.ctx(),
                        src,
                        *left_dim,
                        &mut self.tensor(*left),
                        &mut self.tensor(*right),
                    )
                } else {
                    crate::kernels_cuda::attn::mla::prep::split_q_b(
                        self.ctx(),
                        src,
                        *heads,
                        *left_dim,
                        *right_dim,
                        &mut self.tensor(*left),
                        &mut self.tensor(*right),
                    )
                }
            }
            Gather::SplitCols { x, widths, outs } => {
                let src = self.tensor(*x);
                match (widths.as_slice(), outs.as_slice()) {
                    ([w0, _], [left, right]) => {
                        {
                            let aligned16 =
                                [src.ptr, self.tensor(*left).ptr, self.tensor(*right).ptr]
                                    .iter()
                                    .all(|p| p % 16 == 0);
                            if self.try_gather_primitive(
                                "gather.split_cols",
                                vec![Some(*x)],
                                vec![Some(*left), Some(*right), None],
                                vec![poem_ir::BoundAttr::Bool(aligned16)],
                                crate::plugins::PrimitiveMeta::default(),
                            )? {
                                return Ok(());
                            }
                        }
                        gather::split_rows(
                            self.ctx(),
                            src,
                            *w0,
                            &mut self.tensor(*left),
                            &mut self.tensor(*right),
                            self.plane_fan(*left).max(1),
                        )
                    }
                    ([q_width, kv_width, kv_width2], [q, k, v])
                        if kv_width == kv_width2 && src.dtype == poem_ir::Dtype::Bf16 =>
                    {
                        {
                            let aligned16 = [
                                src.ptr,
                                self.tensor(*q).ptr,
                                self.tensor(*k).ptr,
                                self.tensor(*v).ptr,
                            ]
                            .iter()
                            .all(|p| p % 16 == 0);
                            if self.try_gather_primitive(
                                "gather.split_cols",
                                vec![Some(*x)],
                                vec![Some(*q), Some(*k), Some(*v)],
                                vec![poem_ir::BoundAttr::Bool(aligned16)],
                                crate::plugins::PrimitiveMeta::default(),
                            )? {
                                return Ok(());
                            }
                        }
                        gather::split_qkv(
                            self.ctx(),
                            src,
                            *q_width,
                            *kv_width,
                            &mut self.tensor(*q),
                            &mut self.tensor(*k),
                            &mut self.tensor(*v),
                            self.plane_fan(*q).max(1),
                        )
                    }
                    _ => {
                        let mut offset = 0u32;
                        for (&w, &out) in widths.iter().zip(outs.iter()) {
                            self.dispatch_gather_slice(*x, offset, w, out)?;
                            offset += w;
                        }
                        Ok(())
                    }
                }
            }
            Gather::Embed {
                ids,
                weights: Some(weights),
                table,
                vocab,
                y,
                scales: None,
                concat: false,
                ..
            } => {
                if self.try_gather_embed(
                    *ids,
                    *table,
                    Some(*weights),
                    None,
                    *y,
                    3,
                    *vocab,
                    false,
                    false,
                    0,
                    0,
                    0,
                    0,
                    0,
                    crate::plugins::PrimitiveMeta {
                        expert_bank: Some(*table),
                        ..Default::default()
                    },
                )? {
                    return Ok(());
                }
                crate::kernels_cuda::gather::embed_weighted(
                    self.ctx(),
                    self.tensor(*ids),
                    self.tensor(*weights),
                    self.tensor(*table),
                    self.bank_table(*table),
                    *vocab,
                    &mut self.tensor(*y),
                )
            }
            // The forms no builder makes.
            Gather::Embed { .. } => Err(crate::kernels_cuda::Error::Unsupported { op: op.name() }),
            Gather::PoolRows { x, side, y } => {
                if self.try_gather_primitive(
                    "gather.pool_rows",
                    vec![Some(*x)],
                    vec![Some(*y)],
                    vec![poem_ir::BoundAttr::U32(*side)],
                    crate::plugins::PrimitiveMeta {
                        unwindowed: true,
                        ..Default::default()
                    },
                )? {
                    return Ok(());
                }
                crate::kernels_cuda::gather::pool_rows(
                    self.ctx(),
                    self.tensor(*x),
                    *side,
                    &mut self.tensor(*y),
                )
            }
            Gather::SegmentPool { x, csr, pooling, y } => {
                // The bounds name the fire's rows (a selection's packing
                // starts at its first), whichever window pools them.
                let wide_x = self.lane_shaped(*x) || self.indexed_fire_wide(*x);
                let x_rows = if wide_x {
                    self.fire_wide(*x).rows
                } else {
                    self.tensor(*x).rows
                };
                let Some(bounds) = self.lane_bounds(*csr) else {
                    return Err(crate::kernels_cuda::Error::Backend {
                        op: "gather.segment_pool",
                        detail: "it pools a selection's lanes, and its bounds are not those of one"
                            .to_string(),
                    });
                };
                if self.try_gather_primitive(
                    "gather.segment_pool",
                    vec![Some(*x), Some(*csr)],
                    vec![Some(*y)],
                    vec![
                        poem_ir::BoundAttr::U32(pooling.code()),
                        poem_ir::BoundAttr::Bool(wide_x),
                        poem_ir::BoundAttr::U32(x_rows),
                    ],
                    crate::plugins::PrimitiveMeta {
                        extra_ptr: bounds.ptr,
                        unwindowed: true,
                        ..Default::default()
                    },
                )? {
                    return Ok(());
                }
                Err(crate::kernels_cuda::Error::Unsupported {
                    op: "gather.segment_pool",
                })
            }
            Gather::MergeRows { x, side, y } => {
                if self.try_gather_primitive(
                    "gather.merge_rows",
                    vec![Some(*x)],
                    vec![Some(*y)],
                    vec![poem_ir::BoundAttr::U32(*side)],
                    crate::plugins::PrimitiveMeta {
                        unwindowed: true,
                        ..Default::default()
                    },
                )? {
                    return Ok(());
                }
                crate::kernels_cuda::gather::merge_rows(
                    self.ctx(),
                    self.tensor(*x),
                    *side,
                    &mut self.tensor(*y),
                )
            }
            Gather::Pixels {
                x,
                patch,
                mean,
                std,
                order,
                temporal,
                y,
            } => {
                if self.try_gather_primitive(
                    "gather.pixels",
                    vec![Some(*x)],
                    vec![Some(*y)],
                    vec![
                        poem_ir::BoundAttr::U32(*patch),
                        poem_ir::BoundAttr::U32(u32::from(*order != poem_ir::PixelOrder::Chw)),
                        poem_ir::BoundAttr::U32(*temporal),
                        poem_ir::BoundAttr::F32(mean[0]),
                        poem_ir::BoundAttr::F32(mean[1]),
                        poem_ir::BoundAttr::F32(mean[2]),
                        poem_ir::BoundAttr::F32(std[0]),
                        poem_ir::BoundAttr::F32(std[1]),
                        poem_ir::BoundAttr::F32(std[2]),
                    ],
                    crate::plugins::PrimitiveMeta {
                        unwindowed: true,
                        ..Default::default()
                    },
                )? {
                    return Ok(());
                }
                #[cfg(feature = "rocm")]
                {
                    crate::kernels_cuda::gather::pixels(
                        self.ctx(),
                        self.tensor(*x),
                        *patch,
                        *mean,
                        *std,
                        *order == poem_ir::PixelOrder::Chw,
                        *temporal,
                        &mut self.tensor(*y),
                    )
                }
                #[cfg(not(feature = "rocm"))]
                {
                    if self.tensor(*x).rows == 0 || self.tensor(*y).width == 0 {
                        return Ok(());
                    }
                    Err(crate::kernels_cuda::Error::Unsupported {
                        op: "gather.pixels",
                    })
                }
            }
            Gather::GroupRows {
                csr,
                groups,
                lanes,
                y,
            } => {
                if self.try_gather_primitive(
                    "gather.group_rows",
                    vec![Some(*csr), Some(*groups), Some(*lanes)],
                    vec![Some(*y)],
                    Vec::new(),
                    crate::plugins::PrimitiveMeta {
                        unwindowed: true,
                        ..Default::default()
                    },
                )? {
                    return Ok(());
                }
                #[cfg(feature = "rocm")]
                {
                    crate::kernels_cuda::elemwise::posenc::group_rows(
                        self.ctx(),
                        self.tensor(*csr),
                        self.tensor(*groups),
                        self.tensor(*lanes),
                        &mut self.tensor(*y),
                    )
                }
                #[cfg(not(feature = "rocm"))]
                {
                    Err(crate::kernels_cuda::Error::Unsupported {
                        op: "gather.group_rows",
                    })
                }
            }
            Gather::GroupFirst {
                x,
                csr,
                groups,
                lanes,
                y,
            } => {
                if self.try_gather_primitive(
                    "gather.group_first",
                    vec![Some(*x), Some(*csr), Some(*groups), Some(*lanes)],
                    vec![Some(*y)],
                    Vec::new(),
                    crate::plugins::PrimitiveMeta {
                        unwindowed: true,
                        ..Default::default()
                    },
                )? {
                    return Ok(());
                }
                #[cfg(feature = "rocm")]
                {
                    crate::kernels_cuda::elemwise::posenc::group_first(
                        self.ctx(),
                        self.fire_wide(*x),
                        self.tensor(*csr),
                        self.tensor(*groups),
                        self.tensor(*lanes),
                        &mut self.tensor(*y),
                    )
                }
                #[cfg(not(feature = "rocm"))]
                {
                    Err(crate::kernels_cuda::Error::Unsupported {
                        op: "gather.group_first",
                    })
                }
            }
            Gather::ConcatCols { xs, y } => {
                if xs.len() > 1 && xs.iter().all(|v| *v == xs[0]) {
                    let x0 = self.tensor(xs[0]);
                    if x0.dtype == poem_ir::Dtype::Bf16 {
                        if self.try_gather_primitive(
                            "gather.concat_cols",
                            vec![Some(xs[0]), None, None, None],
                            vec![Some(*y)],
                            vec![
                                poem_ir::BoundAttr::U32(xs.len() as u32),
                                poem_ir::BoundAttr::U32(0),
                                poem_ir::BoundAttr::U32(0),
                            ],
                            crate::plugins::PrimitiveMeta::default(),
                        )? {
                            return Ok(());
                        }
                        return crate::kernels_cuda::elemwise::hc::expand(
                            self.ctx(),
                            x0,
                            xs.len() as u32,
                            &mut self.tensor(*y),
                        );
                    }
                }
                if !xs.is_empty()
                    && self
                        .loaded_packs()
                        .is_some_and(|p| p.has_primitive("gather.concat_cols"))
                {
                    let yt = self.tensor(*y);
                    let bits = yt.dtype.bits();
                    if bits.is_multiple_of(8) && yt.rows > 0 && yt.width > 0 {
                        let elem = bits / 8;
                        let total_width: u64 =
                            xs.iter().map(|&id| u64::from(self.tensor(id).width)).sum();
                        if total_width == u64::from(yt.width) {
                            let mut byte_off = 0u64;
                            let mut ok = true;
                            for chunk in xs.chunks(4) {
                                let mut ins = vec![None; 4];
                                let mut align_mask = 0u32;
                                let mut chunk_bytes = 0u64;
                                for (i, &id) in chunk.iter().enumerate() {
                                    let xt = self.tensor(id);
                                    ins[i] = Some(id);
                                    if (xt.ptr & 15) == 0 && (yt.ptr & 15) == 0 {
                                        align_mask |= 1u32 << i;
                                    }
                                    chunk_bytes += u64::from(xt.width) * elem;
                                }
                                let Ok(off32) = u32::try_from(byte_off) else {
                                    ok = false;
                                    break;
                                };
                                if !self.try_gather_primitive(
                                    "gather.concat_cols",
                                    ins,
                                    vec![Some(*y)],
                                    vec![
                                        poem_ir::BoundAttr::U32(0),
                                        poem_ir::BoundAttr::U32(off32),
                                        poem_ir::BoundAttr::U32(align_mask),
                                    ],
                                    crate::plugins::PrimitiveMeta {
                                        unwindowed: true,
                                        ..Default::default()
                                    },
                                )? {
                                    ok = false;
                                    break;
                                }
                                byte_off += chunk_bytes;
                            }
                            if ok {
                                return Ok(());
                            }
                        }
                    }
                }
                let xs: Vec<_> = xs.iter().map(|x| self.tensor(*x)).collect();
                crate::kernels_cuda::gather::concat_cols(self.ctx(), &xs, &mut self.tensor(*y))
            }
            Gather::GridTaps {
                kind: poem_ir::TapKind::CentresEdge,
                ..
            } => Err(crate::kernels_cuda::Error::Backend {
                op: op.name(),
                detail: "no kernel reads a table's edge past it yet".into(),
            }),
            Gather::GridTaps {
                positions,
                grids,
                segments,
                kind,
                side,
                ids,
                weights,
            } => {
                if self.try_gather_primitive(
                    "gather.grid_taps",
                    vec![Some(*positions), Some(*grids), Some(*segments)],
                    vec![Some(*ids), Some(*weights)],
                    vec![
                        poem_ir::BoundAttr::U32(kind.code()),
                        poem_ir::BoundAttr::U32(*side),
                    ],
                    crate::plugins::PrimitiveMeta {
                        unwindowed: true,
                        ..Default::default()
                    },
                )? {
                    return Ok(());
                }
                #[cfg(feature = "rocm")]
                {
                    crate::kernels_cuda::gather::grid_taps(
                        self.ctx(),
                        self.tensor(*positions),
                        self.tensor(*grids),
                        self.tensor(*segments),
                        kind.code(),
                        *side,
                        &mut self.tensor(*ids),
                        &mut self.tensor(*weights),
                    )
                }
                #[cfg(not(feature = "rocm"))]
                {
                    if self.tensor(*segments).rows.saturating_sub(1) == 0
                        || self.tensor(*positions).rows == 0
                    {
                        return Ok(());
                    }
                    Err(crate::kernels_cuda::Error::Unsupported {
                        op: "gather.grid_taps",
                    })
                }
            }
            Gather::ScatterLiveRows {
                src,
                routes,
                y,
                y_out: _,
            } => {
                if self.try_gather_primitive(
                    "gather.scatter_live_rows",
                    vec![Some(*src), Some(*routes)],
                    vec![Some(*y)],
                    Vec::new(),
                    crate::plugins::PrimitiveMeta::default(),
                )? {
                    return Ok(());
                }
                crate::kernels_cuda::gather::scatter_live_rows(
                    self.ctx(),
                    self.tensor(*src),
                    self.tensor(*routes),
                    &mut self.fire_wide(*y),
                )
            }
            Gather::PackRows { x, perm, y } => {
                {
                    let wide = self.fire_wide(*x);
                    let yt = self.tensor(*y);
                    let aligned16 = (wide.ptr & 15) == 0 && (yt.ptr & 15) == 0;
                    let aligned4 = (wide.ptr & 3) == 0 && (yt.ptr & 3) == 0;
                    if self.try_gather_primitive(
                        "gather.pack_rows",
                        vec![Some(*x), Some(*perm)],
                        vec![Some(*y)],
                        vec![
                            poem_ir::BoundAttr::Bool(aligned16),
                            poem_ir::BoundAttr::Bool(aligned4),
                        ],
                        crate::plugins::PrimitiveMeta::default(),
                    )? {
                        return Ok(());
                    }
                }
                gather::pack_rows(
                    self.ctx(),
                    self.fire_wide(*x),
                    self.tensor(*perm),
                    &mut self.tensor(*y),
                )
            }
            Gather::UnpackRows { x, perm, y } => {
                let packed = self.tensor(*x);
                let whole = self.fire_wide(*y);
                {
                    let aligned16 = (packed.ptr & 15) == 0 && (whole.ptr & 15) == 0;
                    let aligned4 = (packed.ptr & 3) == 0 && (whole.ptr & 3) == 0;
                    if self.try_gather_primitive(
                        "gather.unpack_rows",
                        vec![Some(*x), Some(*perm)],
                        vec![Some(*y)],
                        vec![
                            poem_ir::BoundAttr::Bool(aligned16),
                            poem_ir::BoundAttr::Bool(aligned4),
                        ],
                        crate::plugins::PrimitiveMeta::default(),
                    )? {
                        return Ok(());
                    }
                }
                gather::unpack_rows(
                    self.ctx(),
                    packed,
                    self.tensor(*perm),
                    &mut crate::kernels_cuda::Tensor::new(
                        whole.ptr,
                        packed.rows,
                        whole.width,
                        whole.dtype,
                    ),
                )
            }
            Gather::Rows { x, rows, y } => {
                if self.is_adapter_bank(*x) {
                    return crate::dispatch::linear_bank_gather(
                        self.ctx(),
                        self.tensor(*x),
                        self.tensor(*rows),
                        &mut self.tensor(*y),
                    );
                }
                // The rows name the fire's rows (a lane's, its readouts'),
                // whichever window gathers them.
                let wide_x = self.lane_shaped(*x) || self.indexed_fire_wide(*x);
                let wide = if wide_x {
                    self.fire_wide(*x)
                } else {
                    self.tensor(*x)
                };
                {
                    let yt = self.tensor(*y);
                    let aligned16 = (wide.ptr & 15) == 0 && (yt.ptr & 15) == 0;
                    let aligned4 = (wide.ptr & 3) == 0 && (yt.ptr & 3) == 0;
                    if self.try_gather_primitive(
                        "gather.rows",
                        vec![Some(*x), Some(*rows)],
                        vec![Some(*y)],
                        vec![
                            poem_ir::BoundAttr::Bool(wide_x),
                            poem_ir::BoundAttr::Bool(aligned16),
                            poem_ir::BoundAttr::Bool(aligned4),
                        ],
                        crate::plugins::PrimitiveMeta {
                            unwindowed: true,
                            ..Default::default()
                        },
                    )? {
                        return Ok(());
                    }
                }
                gather::gather_rows(self.ctx(), wide, self.tensor(*rows), &mut self.tensor(*y))
            }
            Gather::Slice {
                x,
                offset,
                width,
                y,
            } => self.dispatch_gather_slice(*x, *offset, *width, *y),
            Gather::Transpose { x, dims, perm, y } => {
                if dims.len() == perm.len() && !dims.is_empty() && dims.len() <= 4 {
                    let rank = dims.len();
                    let mut in_strides = vec![1u32; rank];
                    for i in (0..rank.saturating_sub(1)).rev() {
                        in_strides[i] = in_strides[i + 1].saturating_mul(dims[i + 1]);
                    }
                    let mut out_dims = [1i32; 4];
                    let mut out_strides = [0i32; 4];
                    let pad = 4 - rank;
                    let mut valid = true;
                    for (o, &p) in perm.iter().enumerate() {
                        let src_ax = usize::from(p);
                        if src_ax >= rank {
                            valid = false;
                            break;
                        }
                        let (Ok(d), Ok(s)) = (
                            i32::try_from(dims[src_ax]),
                            i32::try_from(in_strides[src_ax]),
                        ) else {
                            valid = false;
                            break;
                        };
                        out_dims[pad + o] = d;
                        out_strides[pad + o] = s;
                    }
                    if valid
                        && self.try_gather_primitive(
                            "gather.transpose",
                            vec![Some(*x)],
                            vec![Some(*y)],
                            vec![
                                poem_ir::BoundAttr::I32(out_dims[0]),
                                poem_ir::BoundAttr::I32(out_dims[1]),
                                poem_ir::BoundAttr::I32(out_dims[2]),
                                poem_ir::BoundAttr::I32(out_dims[3]),
                                poem_ir::BoundAttr::I32(out_strides[0]),
                                poem_ir::BoundAttr::I32(out_strides[1]),
                                poem_ir::BoundAttr::I32(out_strides[2]),
                                poem_ir::BoundAttr::I32(out_strides[3]),
                            ],
                            crate::plugins::PrimitiveMeta::default(),
                        )?
                    {
                        return Ok(());
                    }
                }
                gather::transpose(
                    self.ctx(),
                    self.tensor(*x),
                    dims,
                    perm,
                    &mut self.tensor(*y),
                )
            }
            Gather::CodebookLut { .. } => {
                Err(crate::kernels_cuda::Error::Unsupported { op: op.name() })
            }
        }
    }
}
