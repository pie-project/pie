use crate::kernels_metal::elemwise::gate;
use crate::kernels_metal::gather;
use poem_exec::{DispatchGather, KernelError};
use poem_ir::Dtype;
use poem_ir::Gather;
use poem_ir::Operands;

use crate::run::Run;

impl DispatchGather for Run<'_> {
    fn dispatch(&mut self, op: &Gather) -> Result<(), KernelError> {
        self.gather(op).map_err(crate::error::kernel)
    }
}

impl Run<'_> {
    fn try_gather_primitive(
        &mut self,
        op: &'static str,
        ins: Vec<Option<poem_ir::ValueId>>,
        outs: Vec<Option<poem_ir::ValueId>>,
        attrs: Vec<poem_ir::BoundAttr>,
    ) -> Result<bool, crate::kernels_metal::Error> {
        let packs = crate::plugins::builtin_packs();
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
            crate::kernels_metal::Error::Backend {
                op,
                detail: format!("{e}"),
            }
        })
    }

    fn gather(&mut self, op: &Gather) -> Result<(), crate::kernels_metal::Error> {
        // A ring-filled table has the rows this fire's ids name seated
        // first: its gather reads slots only, never a window over the file.
        if let Gather::Embed {
            ids, table, vocab, ..
        } = op
        {
            self.fill_rows(*ids, *table, *vocab)?;
        }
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
            } if self.rs_seat().is_some() => {
                const OP: &str = "gather.ngram_ids_committed";
                let seat = self.rs_seat().expect("guarded");
                let hash = self.ple_hash(mults, primes, offsets)?;
                // Each n-gram window buffers the ids in its own state's row.
                let window = match self.values().get(state.0 as usize).map(|d| &d.def) {
                    Some(poem_ir::Def::Cache(row)) => Some(*row),
                    _ => None,
                };
                let ext_ids = self.rs_extend_into(OP, &seat, *ids, window)?;
                gather::ngram::ngram_ids_committed(
                    self.ctx(),
                    ext_ids,
                    self.qo_indptr()?,
                    &self.rs_committed(&seat, *state)?,
                    &self.recurrent(*state)?,
                    hash,
                    *eos,
                    mults,
                    primes,
                    offsets,
                    *heads_per_ngram,
                    map.map(|id| self.tensor(id)).transpose()?,
                    self.tensor(*ngram_ids)?,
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
                let hash = self.ple_hash(mults, primes, offsets)?;
                if self.is_step_window() {
                    gather::ngram::ngram_ids(
                        self.ctx(),
                        self.tensor(*ids)?,
                        &self.recurrent(*state)?,
                        hash,
                        *eos,
                        mults,
                        primes,
                        offsets,
                        *heads_per_ngram,
                        map.map(|id| self.tensor(id)).transpose()?,
                        self.tensor(*ngram_ids)?,
                    )
                } else {
                    gather::ngram::ngram_ids_chunked(
                        self.ctx(),
                        self.ragged(*ids)?,
                        &self.recurrent(*state)?,
                        hash,
                        *eos,
                        mults,
                        primes,
                        offsets,
                        *heads_per_ngram,
                        map.map(|id| self.tensor(id)).transpose()?,
                        self.tensor(*ngram_ids)?,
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
            } => match self.banked(*table)? {
                // (never streamed, so its rows lie in the bound plane)
                Some(bank) if bank.codes.dtype == Dtype::Ptq1_0 => gather::embed_ptq1_0(
                    self.ctx(),
                    self.tensor(*ids)?,
                    bank.codes,
                    *vocab,
                    self.tensor(*y)?,
                ),
                Some(bank) => {
                    if self.bank_rows(*table).is_none()
                        && self.try_gather_primitive(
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
                        )?
                    {
                        return Ok(());
                    }
                    gather::embed_gather_mb_4bit(
                        self.ctx(),
                        self.tensor(*ids)?,
                        bank,
                        self.bank_rows(*table),
                        *vocab,
                        self.tensor(*y)?,
                    )
                }
                // A tensor-parallel rank's band of a vocab-split table.
                None if self.row_table(*table).is_none() && self.tensor(*table)?.rows < *vocab => {
                    let local = self.tensor(*table)?.rows;
                    let offset = self.tp_rank().saturating_mul(local);
                    if self.try_gather_primitive(
                        "gather.embed",
                        vec![Some(*ids), Some(*table), None],
                        vec![Some(*y)],
                        vec![
                            poem_ir::BoundAttr::U32(1),
                            poem_ir::BoundAttr::U32(*vocab),
                            poem_ir::BoundAttr::Bool(false),
                            poem_ir::BoundAttr::Bool(true),
                            poem_ir::BoundAttr::U32(offset),
                            poem_ir::BoundAttr::U32(local),
                            poem_ir::BoundAttr::U32(0),
                            poem_ir::BoundAttr::U32(0),
                            poem_ir::BoundAttr::U32(0),
                            poem_ir::BoundAttr::U32(0),
                        ],
                    )? {
                        return Ok(());
                    }
                    gather::embed_vocab_shard(
                        self.ctx(),
                        self.tensor(*ids)?,
                        self.tensor(*table)?,
                        self.tp_rank(),
                        self.tensor(*y)?,
                    )
                }
                None => {
                    if self.row_table(*table).is_none()
                        && self.try_gather_primitive(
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
                        )?
                    {
                        return Ok(());
                    }
                    gather::embed_tabled(
                        self.ctx(),
                        self.tensor(*ids)?,
                        self.tensor(*table)?,
                        self.row_table(*table),
                        *vocab,
                        self.tensor(*y)?,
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
                let rows = match (self.row_table(*table), self.row_table(*scales)) {
                    (Some(codes), Some(exps)) => Some((codes, exps)),
                    (None, None) => None,
                    _ => {
                        return Err(crate::kernels_metal::Error::Unsupported {
                            op: "gather.embed(mxfp8, codes and exponents streamed apart)",
                        });
                    }
                };
                // A tensor-parallel rank's band of a vocab-split table
                // (fewer rows than the vocabulary it is gathered over) holds
                // the rank's rows of it, which the trace's all-reduce after
                // the gather sums: ids are read past the band's start.
                let codes = self.tensor(*table)?;
                let guard = codes.rows.min(*vocab);
                let offset = gather::band_start(codes.rows, *vocab, self.tp_rank());
                gather::embed_concat_mxfp8(
                    self.ctx(),
                    self.tensor(*ids)?,
                    codes,
                    self.tensor(*scales)?,
                    rows,
                    guard,
                    offset,
                    self.tensor(*y)?,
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
            } => match self.banked(*table)? {
                Some(bank) => {
                    let guard = bank.codes.rows.min(*vocab);
                    let rows = self.bank_rows(*table);
                    if rows.is_none()
                        && self.try_gather_primitive(
                            "gather.embed",
                            vec![Some(*ids), Some(*table), None],
                            vec![Some(*y)],
                            vec![
                                poem_ir::BoundAttr::U32(2),
                                poem_ir::BoundAttr::U32(guard),
                                poem_ir::BoundAttr::Bool(true),
                                poem_ir::BoundAttr::Bool(true),
                                poem_ir::BoundAttr::U32(0),
                                poem_ir::BoundAttr::U32(0),
                                poem_ir::BoundAttr::U32(bank.group),
                                poem_ir::BoundAttr::U32(bank.bits),
                                poem_ir::BoundAttr::U32(0),
                                poem_ir::BoundAttr::U32(0),
                            ],
                        )?
                    {
                        return Ok(());
                    }
                    gather::embed_concat_mb_4bit(
                        self.ctx(),
                        self.tensor(*ids)?,
                        bank,
                        rows,
                        guard,
                        self.tensor(*y)?,
                    )
                }
                None => {
                    let plane = self.tensor(*table)?;
                    let guard = plane.rows.min(*vocab);
                    let rows = self.row_table(*table);
                    if rows.is_none()
                        && self.try_gather_primitive(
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
                        )?
                    {
                        return Ok(());
                    }
                    gather::embed_concat(
                        self.ctx(),
                        self.tensor(*ids)?,
                        plane,
                        rows,
                        guard,
                        self.tensor(*y)?,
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
                    gate::split_q_gate(
                        self.ctx(),
                        self.tensor(*x)?,
                        *left_dim,
                        self.tensor(*left)?,
                        self.tensor(*right)?,
                    )
                } else {
                    crate::kernels_metal::attn::mla::split_q_b(
                        self.ctx(),
                        self.tensor(*x)?,
                        *heads,
                        *left_dim,
                        *right_dim,
                        self.tensor(*left)?,
                        self.tensor(*right)?,
                    )
                }
            }
            // A segment launch of the projection it splits landed both halves.
            Gather::SplitCols { outs, .. } if outs.len() == 2 && self.landed_ahead(outs[0]) => {
                Ok(())
            }
            Gather::SplitCols { x, widths, outs } => {
                match (widths.as_slice(), outs.as_slice()) {
                    ([_, _], [left, right])
                        if self.try_gather_primitive(
                            "gather.split_cols",
                            vec![Some(*x)],
                            vec![Some(*left), Some(*right), None],
                            vec![poem_ir::BoundAttr::Bool(true)],
                        )? =>
                    {
                        return Ok(());
                    }
                    ([_, kv_width, kv_width2], [q, k, v])
                        if kv_width == kv_width2
                            && self.try_gather_primitive(
                                "gather.split_cols",
                                vec![Some(*x)],
                                vec![Some(*q), Some(*k), Some(*v)],
                                vec![poem_ir::BoundAttr::Bool(true)],
                            )? =>
                    {
                        return Ok(());
                    }
                    _ => {}
                }
                let src = self.tensor(*x)?;
                match (widths.as_slice(), outs.as_slice()) {
                    ([w0, _], [left, right]) => gather::split_rows(
                        self.ctx(),
                        src,
                        *w0,
                        self.tensor(*left)?,
                        self.tensor(*right)?,
                    ),
                    ([q_width, kv_width, kv_width2], [q, k, v])
                        if kv_width == kv_width2 && src.dtype == poem_ir::Dtype::Bf16 =>
                    {
                        gather::split_qkv(
                            self.ctx(),
                            src,
                            *q_width,
                            *kv_width,
                            self.tensor(*q)?,
                            self.tensor(*k)?,
                            self.tensor(*v)?,
                        )
                    }
                    _ => {
                        let mut offset = 0u32;
                        for (&w, &out) in widths.iter().zip(outs.iter()) {
                            gather::slice(self.ctx(), src, offset, w, self.tensor(out)?)?;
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
                gather::pool_rows(self.ctx(), self.tensor(*x)?, *side, self.tensor(*y)?)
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
                gather::merge_rows(self.ctx(), self.tensor(*x)?, *side, self.tensor(*y)?)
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
                gather::pixels(
                    self.ctx(),
                    self.tensor(*x)?,
                    *patch,
                    *mean,
                    *std,
                    *order == poem_ir::PixelOrder::Chw,
                    *temporal,
                    self.tensor(*y)?,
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
                crate::kernels_metal::conv::rule::group_first(
                    self.ctx(),
                    self.uncut(*x)?,
                    self.tensor(*csr)?,
                    self.tensor(*groups)?,
                    self.tensor(*lanes)?,
                    self.tensor(*y)?,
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
                crate::kernels_metal::conv::rule::group_rows(
                    self.ctx(),
                    self.tensor(*csr)?,
                    self.tensor(*groups)?,
                    self.tensor(*lanes)?,
                    self.tensor(*y)?,
                )
            }
            Gather::ConcatCols { xs, y } => {
                if xs.len() > 1 && xs.iter().all(|v| *v == xs[0]) {
                    let x0 = self.tensor(xs[0])?;
                    if x0.dtype == poem_ir::Dtype::Bf16 {
                        return crate::kernels_metal::elemwise::hc::expand(
                            self.ctx(),
                            x0,
                            xs.len() as u32,
                            self.tensor(*y)?,
                        );
                    }
                }
                let xs = xs
                    .iter()
                    .map(|x| self.tensor(*x))
                    .collect::<crate::run::Ran<Vec<_>>>()?;
                gather::concat_cols(self.ctx(), &xs, self.tensor(*y)?)
            }
            Gather::SplitQkvPadded {
                packed,
                heads,
                widths,
                head_dim,
                q,
                k,
                v,
            } => gather::split_qkv_padded(
                self.ctx(),
                self.tensor(*packed)?,
                *heads,
                *widths,
                *head_dim,
                self.tensor(*q)?,
                self.tensor(*k)?,
                self.tensor(*v)?,
            ),
            Gather::GridTaps {
                kind: poem_ir::TapKind::CentresEdge,
                ..
            } => Err(crate::kernels_metal::Error::Backend {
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
                gather::grid_taps(
                    self.ctx(),
                    self.tensor(*positions)?,
                    self.tensor(*grids)?,
                    self.tensor(*segments)?,
                    kind.code(),
                    *side,
                    self.tensor(*ids)?,
                    self.tensor(*weights)?,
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
                gather::scatter_live_rows(
                    self.ctx(),
                    self.tensor(*src)?,
                    self.tensor(*routes)?,
                    self.uncut(*y)?,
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
                        poem_ir::BoundAttr::U32(3),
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
                gather::embed_weighted(
                    self.ctx(),
                    self.tensor(*ids)?,
                    self.tensor(*weights)?,
                    self.tensor(*table)?,
                    *vocab,
                    self.tensor(*y)?,
                )
            }
            // The forms no builder makes.
            Gather::Embed { .. } => Err(crate::kernels_metal::Error::Unsupported { op: op.name() }),
            Gather::SegmentPool { x, csr, pooling, y } => {
                let Some(bounds) = self.lane_bounds(*csr)? else {
                    return Err(crate::kernels_metal::Error::Backend {
                        op: op.name(),
                        detail: "it pools a selection's lanes, and its bounds are not those of one"
                            .to_string(),
                    });
                };
                gather::segment_pool(
                    self.ctx(),
                    self.uncut(*x)?,
                    bounds,
                    pooling.code(),
                    self.tensor(*y)?,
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
                gather::pack_rows(
                    self.ctx(),
                    self.uncut(*x)?,
                    self.tensor(*perm)?,
                    self.tensor(*y)?,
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
                gather::unpack_rows(
                    self.ctx(),
                    self.tensor(*x)?,
                    self.tensor(*perm)?,
                    self.uncut(*y)?,
                )
            }
            Gather::Rows { x, rows, y } => {
                if self.is_adapter_bank(*x) {
                    return crate::kernels_metal::linear::lora::bank_gather(
                        self.ctx(),
                        self.tensor(*x)?,
                        self.tensor(*rows)?,
                        self.tensor(*y)?,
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
                gather::gather_rows(
                    self.ctx(),
                    self.uncut(*x)?,
                    self.tensor(*rows)?,
                    self.tensor(*y)?,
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
                gather::slice(
                    self.ctx(),
                    self.tensor(*x)?,
                    *offset,
                    *width,
                    self.tensor(*y)?,
                )
            }
            Gather::Transpose { x, dims, perm, y } => {
                gather::transpose(self.ctx(), self.tensor(*x)?, dims, perm, self.tensor(*y)?)
            }
            Gather::CodebookLut { .. } => {
                Err(crate::kernels_metal::Error::Unsupported { op: op.name() })
            }
        }
    }
}
