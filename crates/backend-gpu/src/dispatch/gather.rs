use poem_exec::{DispatchGather, KernelError};
use poem_ir::Gather;
use poem_ir::Operands;

use crate::backend::GpuApi;
use crate::run::Run;

impl<B: GpuApi> DispatchGather for Run<'_, B> {
    fn dispatch(&mut self, op: &Gather) -> Result<(), KernelError> {
        if !matches!(
            op,
            Gather::Slice { .. }
                | Gather::SplitCols { .. }
                | Gather::SplitHeads { .. }
                | Gather::ConcatCols { .. }
        ) {
            return self.gather(op).map_err(crate::error::kernel);
        }
        self.op_in_runs(op, |run| run.gather(op))
    }
}

impl<B: GpuApi> Run<'_, B> {
    fn try_gather_primitive(
        &mut self,
        op: &'static str,
        ins: Vec<Option<poem_ir::ValueId>>,
        outs: Vec<Option<poem_ir::ValueId>>,
        attrs: Vec<poem_ir::BoundAttr>,
    ) -> Result<bool, crate::kernels_slang::Error> {
        let is_vulkan = matches!(
            self.ctx.target(),
            crate::kernels_slang::encode::Target::Spirv
        );
        let packs = crate::plugins::builtin_packs(is_vulkan);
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
        packs.try_dispatch_primitive(self, &call, 0).map_err(|e| {
            crate::kernels_slang::Error::Backend {
                op,
                detail: format!("{e}"),
            }
        })
    }

    fn gather(&mut self, op: &Gather) -> Result<(), crate::kernels_slang::Error> {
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
            } if self
                .rs_seat()
                .is_some_and(|seat| seat.layout.in_of.contains_key(&ids.0)) =>
            {
                // The id window the rs buffer covers: its ids extend by the
                // lane's buffered ones, its own rows hash, and the window is
                // kept as of the fold, as a committed conv's history is.
                const OP: &str = "gather.ngram_ids_committed";
                let Some(hash) = self.ple_hash(mults, primes, offsets) else {
                    return Err(crate::kernels_slang::Error::Unsupported { op: op.name() });
                };
                let seat = self.rs_seat().expect("guarded");
                let ext_ids = self.rs_extend(OP, &seat, *ids)?;
                let pool = self.recurrent(*state);
                crate::kernels_slang::gather::ngram::ngram_ids_committed(
                    self.ctx,
                    ext_ids,
                    self.qo_indptr(),
                    &self.rs_committed(&seat),
                    &crate::kernels_slang::ssm::StatePool {
                        bank: pool.state,
                        slots: pool.slots,
                        pool: pool.pool,
                        origin: pool.origin,
                        slot_stride: pool.slot_stride,
                        pieces: pool.pieces,
                        piece_first: pool.piece_first,
                        piece_atoms: pool.piece_atoms,
                        snapshots: None,
                    },
                    hash,
                    *eos,
                    mults,
                    primes,
                    offsets,
                    *heads_per_ngram,
                    map.map(|map| self.tensor(map)),
                    self.tensor(*ngram_ids),
                )
            }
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
                let Some(hash) = self.ple_hash(mults, primes, offsets) else {
                    return Err(crate::kernels_slang::Error::Unsupported { op: op.name() });
                };
                let pool = self.recurrent(*state);
                let state_pool = crate::kernels_slang::ssm::StatePool {
                    bank: pool.state,
                    slots: pool.slots,
                    pool: pool.pool,
                    origin: pool.origin,
                    slot_stride: pool.slot_stride,
                    pieces: pool.pieces,
                    piece_first: pool.piece_first,
                    piece_atoms: pool.piece_atoms,
                    snapshots: None,
                };
                if self.is_step_window() {
                    crate::kernels_slang::gather::ngram::ngram_ids(
                        self.ctx,
                        self.tensor(*ids),
                        &state_pool,
                        hash,
                        *eos,
                        mults,
                        primes,
                        offsets,
                        *heads_per_ngram,
                        map.map(|map| self.tensor(map)),
                        self.tensor(*ngram_ids),
                        self.row0(),
                    )
                } else {
                    let ids = self.ragged(*ids);
                    crate::kernels_slang::gather::ngram::ngram_ids_chunked(
                        self.ctx,
                        ids.data,
                        ids.indptr,
                        &state_pool,
                        hash,
                        *eos,
                        mults,
                        primes,
                        offsets,
                        *heads_per_ngram,
                        map.map(|map| self.tensor(map)),
                        self.tensor(*ngram_ids),
                        self.row0(),
                    )
                }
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
            } => match self.banked(*table) {
                // A bank past one binding lands a run of its rows at a time.
                Some(_) if !self.bank_pieces(*table).is_empty() => {
                    for &(first, bank) in self.bank_pieces(*table) {
                        crate::kernels_slang::gather::embed::embed_banked_rows(
                            self.ctx,
                            self.tensor(*ids),
                            bank,
                            first,
                            bank.codes.rows.min(vocab.saturating_sub(first)),
                            self.tensor(*y),
                        )?;
                    }
                    Ok(())
                }
                Some(bank) => {
                    if self.try_gather_primitive(
                        "gather.embed",
                        vec![Some(*ids), Some(*table), None],
                        vec![Some(*y)],
                        vec![
                            poem_ir::BoundAttr::U32(2),
                            poem_ir::BoundAttr::U32(*vocab),
                            poem_ir::BoundAttr::Bool(false),
                            poem_ir::BoundAttr::Bool(true),
                            poem_ir::BoundAttr::U32(0),
                            poem_ir::BoundAttr::U32(0),
                            poem_ir::BoundAttr::U32(bank.group),
                            poem_ir::BoundAttr::U32(bank.bits),
                            poem_ir::BoundAttr::U32(0),
                            poem_ir::BoundAttr::U32(0),
                        ],
                    )? {
                        return Ok(());
                    }
                    crate::kernels_slang::gather::embed::embed_banked(
                        self.ctx,
                        self.tensor(*ids),
                        bank,
                        *vocab,
                        self.tensor(*y),
                    )
                }
                // A table the weight cache streams by its rows.
                None if let Some(rows) = self.row_table(*table, *ids)? => {
                    crate::kernels_slang::gather::embed::embed_tabled(
                        self.ctx,
                        self.tensor(*ids),
                        &rows,
                        *vocab,
                        self.tensor(*y),
                    )
                }
                None => {
                    if self.try_gather_primitive(
                        "gather.embed",
                        vec![Some(*ids), Some(*table), None],
                        vec![Some(*y)],
                        vec![
                            poem_ir::BoundAttr::U32(0),
                            poem_ir::BoundAttr::U32(*vocab),
                            poem_ir::BoundAttr::Bool(false),
                            poem_ir::BoundAttr::Bool(true),
                            poem_ir::BoundAttr::U32(0),
                            poem_ir::BoundAttr::U32(0),
                            poem_ir::BoundAttr::U32(0),
                            poem_ir::BoundAttr::U32(0),
                            poem_ir::BoundAttr::U32(0),
                            poem_ir::BoundAttr::U32(0),
                        ],
                    )? {
                        return Ok(());
                    }
                    crate::kernels_slang::gather::embed::embed(
                        self.ctx,
                        self.tensor(*ids),
                        self.tensor(*table),
                        *vocab,
                        self.tensor(*y),
                    )
                }
            },

            Gather::Embed {
                scales: Some(_),
                weights: None,
                concat: true,
                ..
            } => Err(crate::kernels_slang::Error::Unsupported {
                op: "gather.embed(mxfp8)",
            }),
            Gather::Embed {
                ids,
                table,
                scales: None,
                vocab,
                y,
                weights: None,
                concat: true,
            } => match self.banked(*table) {
                Some(bank) => {
                    let (bank, ids) = match self.gathered_table(bank, self.tensor(*ids))? {
                        Some(seated) => seated,
                        None => (bank, self.tensor(*ids)),
                    };
                    let guard = bank.codes.rows.min(*vocab);
                    crate::kernels_slang::gather::embed::embed_concat_banked(
                        self.ctx,
                        ids,
                        bank,
                        guard,
                        self.tensor(*y),
                    )
                }
                None => {
                    let plane = self.tensor(*table);
                    let guard = plane.rows.min(*vocab);
                    if self.try_gather_primitive(
                        "gather.embed",
                        vec![Some(*ids), Some(*table), None],
                        vec![Some(*y)],
                        vec![
                            poem_ir::BoundAttr::U32(0),
                            poem_ir::BoundAttr::U32(guard),
                            poem_ir::BoundAttr::Bool(true),
                            poem_ir::BoundAttr::Bool(true),
                            poem_ir::BoundAttr::U32(0),
                            poem_ir::BoundAttr::U32(0),
                            poem_ir::BoundAttr::U32(0),
                            poem_ir::BoundAttr::U32(0),
                            poem_ir::BoundAttr::U32(0),
                            poem_ir::BoundAttr::U32(0),
                        ],
                    )? {
                        return Ok(());
                    }
                    crate::kernels_slang::gather::embed::embed_concat(
                        self.ctx,
                        self.tensor(*ids),
                        plane,
                        guard,
                        self.tensor(*y),
                    )
                }
            },
            Gather::SplitHeads {
                x,
                heads,
                left_dim,
                right_dim,
                left,
                right,
            } => {
                if self.try_gather_primitive(
                    "gather.split_heads",
                    vec![Some(*x)],
                    vec![Some(*left), Some(*right)],
                    vec![
                        poem_ir::BoundAttr::U32(*heads),
                        poem_ir::BoundAttr::U32(*left_dim),
                        poem_ir::BoundAttr::U32(*right_dim),
                        poem_ir::BoundAttr::Bool(true),
                    ],
                )? {
                    return Ok(());
                }
                if left_dim == right_dim {
                    crate::kernels_slang::gather::rows::split_q_gate(
                        self.ctx,
                        self.tensor(*x),
                        *left_dim,
                        self.tensor(*left),
                        self.tensor(*right),
                    )
                } else {
                    crate::kernels_slang::attn::mla::split_q_b(
                        self.ctx,
                        self.tensor(*x),
                        *heads,
                        *left_dim,
                        *right_dim,
                        self.tensor(*left),
                        self.tensor(*right),
                    )
                }
            }
            Gather::SplitCols { x, widths, outs } => {
                let src = self.tensor(*x);
                match (widths.as_slice(), outs.as_slice()) {
                    ([w0, _], [left, right]) => {
                        if self.try_gather_primitive(
                            "gather.split_cols",
                            vec![Some(*x)],
                            vec![Some(*left), Some(*right), None],
                            vec![poem_ir::BoundAttr::Bool(true)],
                        )? {
                            return Ok(());
                        }
                        crate::kernels_slang::gather::rows::split_rows(
                            self.ctx,
                            self.led(*x),
                            *w0,
                            self.led(*left),
                            self.led(*right),
                        )
                    }
                    ([q_width, kv_width, kv_width2], [q, k, v])
                        if kv_width == kv_width2 && src.dtype == poem_ir::Dtype::Bf16 =>
                    {
                        if self.try_gather_primitive(
                            "gather.split_cols",
                            vec![Some(*x)],
                            vec![Some(*q), Some(*k), Some(*v)],
                            vec![poem_ir::BoundAttr::Bool(true)],
                        )? {
                            return Ok(());
                        }
                        crate::kernels_slang::gather::rows::split_qkv(
                            self.ctx,
                            src,
                            *q_width,
                            *kv_width,
                            self.tensor(*q),
                            self.tensor(*k),
                            self.tensor(*v),
                        )
                    }
                    _ => {
                        let mut offset = 0u32;
                        for (&w, &out) in widths.iter().zip(outs.iter()) {
                            crate::kernels_slang::gather::rows::slice(
                                self.ctx,
                                self.led(*x),
                                offset,
                                w,
                                self.led(out),
                            )?;
                            offset += w;
                        }
                        Ok(())
                    }
                }
            }

            Gather::PoolRows { x, side, y } => {
                if self.try_gather_primitive(
                    "gather.pool_rows",
                    vec![Some(*x)],
                    vec![Some(*y)],
                    vec![poem_ir::BoundAttr::U32(*side)],
                )? {
                    return Ok(());
                }
                crate::kernels_slang::gather::rows::pool_rows(
                    self.ctx,
                    self.tensor(*x),
                    *side,
                    self.tensor(*y),
                )
            }

            Gather::MergeRows { x, side, y } => {
                if self.try_gather_primitive(
                    "gather.merge_rows",
                    vec![Some(*x)],
                    vec![Some(*y)],
                    vec![poem_ir::BoundAttr::U32(*side)],
                )? {
                    return Ok(());
                }
                crate::kernels_slang::gather::rows::merge_rows(
                    self.ctx,
                    self.tensor(*x),
                    *side,
                    self.tensor(*y),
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
                let order_u32 = u32::from(*order != poem_ir::PixelOrder::Chw);
                if self.try_gather_primitive(
                    "gather.pixels",
                    vec![Some(*x)],
                    vec![Some(*y)],
                    vec![
                        poem_ir::BoundAttr::U32(*patch),
                        poem_ir::BoundAttr::U32(order_u32),
                        poem_ir::BoundAttr::U32(*temporal),
                        poem_ir::BoundAttr::F32(mean[0]),
                        poem_ir::BoundAttr::F32(mean[1]),
                        poem_ir::BoundAttr::F32(mean[2]),
                        poem_ir::BoundAttr::F32(std[0]),
                        poem_ir::BoundAttr::F32(std[1]),
                        poem_ir::BoundAttr::F32(std[2]),
                    ],
                )? {
                    return Ok(());
                }
                crate::kernels_slang::gather::pixels::pixels(
                    self.ctx,
                    self.tensor(*x),
                    *patch,
                    *mean,
                    *std,
                    *order == poem_ir::PixelOrder::Chw,
                    *temporal,
                    self.tensor(*y),
                )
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
                    vec![],
                )? {
                    return Ok(());
                }
                crate::kernels_slang::conv::rule::group_first(
                    self.ctx,
                    self.uncut(*x),
                    self.tensor(*csr),
                    self.tensor(*groups),
                    self.tensor(*lanes),
                    self.tensor(*y),
                )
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
                    vec![],
                )? {
                    return Ok(());
                }
                crate::kernels_slang::conv::rule::group_rows(
                    self.ctx,
                    self.tensor(*csr),
                    self.tensor(*groups),
                    self.tensor(*lanes),
                    self.tensor(*y),
                )
            }
            Gather::ConcatCols { xs, y } => {
                if xs.len() > 1 && xs.iter().all(|v| *v == xs[0]) {
                    let x0 = self.tensor(xs[0]);
                    // (a whole-word fan: an odd width lands as any concat)
                    if x0.dtype == poem_ir::Dtype::Bf16 && x0.width.is_multiple_of(2) {
                        return crate::kernels_slang::elemwise::hc::expand(
                            self.ctx,
                            x0,
                            xs.len() as u32,
                            self.tensor(*y),
                        );
                    }
                }
                let xs: Vec<_> = xs.iter().map(|x| self.led(*x)).collect();
                crate::kernels_slang::gather::rows::concat_cols(self.ctx, &xs, self.led(*y))
            }
            Gather::SplitQkvPadded {
                packed,
                heads,
                widths,
                head_dim,
                q,
                k,
                v,
            } => crate::kernels_slang::gather::qkv_padded::split_qkv_padded(
                self.ctx,
                self.tensor(*packed),
                *heads,
                *widths,
                *head_dim,
                [self.tensor(*q), self.tensor(*k), self.tensor(*v)],
            ),
            Gather::GridTaps {
                kind: poem_ir::TapKind::CentresEdge,
                ..
            } => Err(crate::kernels_slang::Error::Backend {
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
                )? {
                    return Ok(());
                }
                crate::kernels_slang::gather::pixels::grid_taps(
                    self.ctx,
                    self.tensor(*positions),
                    self.tensor(*grids),
                    self.tensor(*segments),
                    kind.code(),
                    *side,
                    self.tensor(*ids),
                    self.tensor(*weights),
                )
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
                    vec![],
                )? {
                    return Ok(());
                }
                crate::kernels_slang::gather::rows::scatter_live_rows(
                    self.ctx,
                    self.tensor(*src),
                    self.tensor(*routes),
                    self.uncut(*y),
                )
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
                if self.try_gather_primitive(
                    "gather.embed",
                    vec![Some(*ids), Some(*table), Some(*weights)],
                    vec![Some(*y)],
                    vec![
                        poem_ir::BoundAttr::U32(1),
                        poem_ir::BoundAttr::U32(*vocab),
                        poem_ir::BoundAttr::Bool(false),
                        poem_ir::BoundAttr::Bool(true),
                        poem_ir::BoundAttr::U32(0),
                        poem_ir::BoundAttr::U32(0),
                        poem_ir::BoundAttr::U32(0),
                        poem_ir::BoundAttr::U32(0),
                        poem_ir::BoundAttr::U32(0),
                        poem_ir::BoundAttr::U32(0),
                    ],
                )? {
                    return Ok(());
                }
                crate::kernels_slang::gather::embed::embed_weighted(
                    self.ctx,
                    self.tensor(*ids),
                    self.tensor(*weights),
                    self.tensor(*table),
                    *vocab,
                    self.tensor(*y),
                )
            }

            // The forms no builder makes.
            Gather::Embed { .. } => Err(crate::kernels_slang::Error::Unsupported { op: op.name() }),
            // The bounds name the fire's rows (a selection's packing starts
            // at its first), whichever window pools them: `x` bound whole.
            Gather::SegmentPool { x, csr, pooling, y } => {
                let Some(bounds) = self.lane_bounds(*csr) else {
                    return Err(crate::kernels_slang::Error::Backend {
                        op: op.name(),
                        detail: "it pools a selection's lanes, and its bounds are not those of one"
                            .to_string(),
                    });
                };
                crate::kernels_slang::gather::rows::segment_pool(
                    self.ctx,
                    self.uncut(*x),
                    bounds,
                    pooling.code(),
                    self.tensor(*y),
                )
            }

            Gather::PackRows { x, perm, y } => {
                if self.try_gather_primitive(
                    "gather.pack_rows",
                    vec![Some(*x), Some(*perm)],
                    vec![Some(*y)],
                    vec![
                        poem_ir::BoundAttr::Bool(true),
                        poem_ir::BoundAttr::Bool(true),
                    ],
                )? {
                    return Ok(());
                }
                crate::kernels_slang::gather::rows::pack_rows(
                    self.ctx,
                    self.uncut(*x),
                    self.tensor(*perm),
                    self.tensor(*y),
                )
            }
            Gather::UnpackRows { x, perm, y } => {
                if self.try_gather_primitive(
                    "gather.unpack_rows",
                    vec![Some(*x), Some(*perm)],
                    vec![Some(*y)],
                    vec![
                        poem_ir::BoundAttr::Bool(true),
                        poem_ir::BoundAttr::Bool(true),
                    ],
                )? {
                    return Ok(());
                }
                crate::kernels_slang::gather::rows::unpack_rows(
                    self.ctx,
                    self.tensor(*x),
                    self.tensor(*perm),
                    self.uncut(*y),
                )
            }
            Gather::Rows { x, rows, y } => {
                if self.is_adapter_bank(*x) {
                    let t = self.tensor(*x);
                    let bank_t = crate::kernels_slang::Tensor::new(
                        t.buf,
                        crate::weights::ADAPTER_IDS,
                        t.width,
                        t.dtype,
                    );
                    return crate::kernels_slang::gather::rows::gather_rows(
                        self.ctx,
                        bank_t,
                        self.tensor(*rows),
                        self.tensor(*y),
                    );
                }
                if self.try_gather_primitive(
                    "gather.rows",
                    vec![Some(*x), Some(*rows)],
                    vec![Some(*y)],
                    vec![
                        poem_ir::BoundAttr::Bool(false),
                        poem_ir::BoundAttr::Bool(true),
                        poem_ir::BoundAttr::Bool(true),
                    ],
                )? {
                    return Ok(());
                }
                crate::kernels_slang::gather::rows::gather_rows(
                    self.ctx,
                    self.uncut(*x),
                    self.tensor(*rows),
                    self.led(*y),
                )
            }
            Gather::Slice {
                x,
                offset,
                width,
                y,
            } => {
                if self.try_gather_primitive(
                    "gather.slice",
                    vec![Some(*x)],
                    vec![Some(*y)],
                    vec![
                        poem_ir::BoundAttr::U32(*offset),
                        poem_ir::BoundAttr::U32(*width),
                    ],
                )? {
                    return Ok(());
                }
                crate::kernels_slang::gather::rows::slice(
                    self.ctx,
                    self.led(*x),
                    *offset,
                    *width,
                    self.led(*y),
                )
            }
            Gather::Transpose { x, dims, perm, y } => {
                crate::kernels_slang::gather::rows::transpose(
                    self.ctx,
                    self.led(*x),
                    dims,
                    perm,
                    self.led(*y),
                )
            }
            Gather::CodebookLut { .. } => {
                Err(crate::kernels_slang::Error::Unsupported { op: op.name() })
            }
        }
    }
}
