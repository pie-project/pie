use crate::lower::stablehlo::gather;
use poem_exec::{DispatchGather, KernelError};
use poem_ir::Gather;

use poem_ir::Operands;

use crate::run::Run;

impl DispatchGather for Run<'_> {
    fn dispatch(&mut self, op: &Gather) -> Result<(), KernelError> {
        self.ctx().scope(op.name());
        self.gather(op).map_err(crate::error::kernel)
    }
}

impl Run<'_> {
    fn gather(&mut self, op: &Gather) -> Result<(), crate::lower::stablehlo::Error> {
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
                let pool = self.recurrent(*state);
                let out = self.tensor(*ngram_ids);
                if self.is_step_window() {
                    crate::lower::lower(self.ctx(), |l| {
                        let ids = l.read(self.tensor(*ids))?;
                        let slab = l.read(pool.state)?;
                        let map = l.read_opt(map.map(|m| self.tensor(m)))?;
                        let slots = l.slots(&pool)?;
                        let (rows, next) = gather::ngram::ngram_ids(
                            l.f(),
                            ids,
                            slab,
                            slots,
                            *eos,
                            mults,
                            primes,
                            offsets,
                            *heads_per_ngram,
                            map,
                            out.landing(),
                        )?;
                        l.land(out, rows)?;
                        l.land(pool.state, next)
                    })
                } else {
                    let ids = self.ragged(*ids);
                    crate::lower::lower(self.ctx(), |l| {
                        let data = l.read(ids.data)?;
                        let slab = l.read(pool.state)?;
                        let map = l.read_opt(map.map(|m| self.tensor(m)))?;
                        let indptr = l.read(ids.indptr)?;
                        let slots = l.slots(&pool)?;
                        let (rows, next) = gather::ngram::ngram_ids_chunked(
                            l.f(),
                            crate::lower::stablehlo::tensor::RaggedTensor { data, indptr },
                            slab,
                            slots,
                            *eos,
                            mults,
                            primes,
                            offsets,
                            *heads_per_ngram,
                            map,
                            out.landing(),
                        )?;
                        l.land(out, rows)?;
                        l.land(pool.state, next)
                    })
                }
            }
            // A streamed table: each token row's row of the pool, as the
            // host placed it (`crate::store::streamed`).
            Gather::Embed {
                ids,
                table,
                y,
                weights: None,
                scales: None,
                concat: false,
                ..
            } if self.streamed_rows(*table).is_some() => {
                let (view, idx) = self.streamed_rows(*table).expect("checked");
                let ids_t = self.tensor(*ids);
                let skip = self.handles().locate(ids_t.buf).map_or(0, |(_, at)| at);
                let idx = self.handles().cut(idx, skip, ids_t.rows);
                crate::lower::lower(self.ctx(), |l| {
                    let idx_v = l.read(idx)?;
                    let view_v = l.read(view)?;
                    let o_y = self.tensor(*y);
                    let f = l.f();
                    let at = f.reshape(idx_v.val, &[i64::from(idx.rows)])?;
                    let v = f.take_rows(view_v.val, at)?;
                    l.land(o_y, v)
                })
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
                Some(bank) => crate::lower::lower(self.ctx(), |l| {
                    let ids_v = l.read(self.tensor(*ids))?;
                    let table_v = l.bank(bank)?;
                    let o_y = self.tensor(*y);
                    let v =
                        gather::embed_gather_mb_4bit(l.f(), ids_v, table_v, *vocab, o_y.landing())?;
                    l.land(o_y, v)
                }),
                // Landed folded (`weights::gather_only`): whole rows of
                // several table rows.
                None if {
                    let (t, w) = (self.tensor(*table), self.tensor(*y).width);
                    t.width != w && w > 0 && t.width.is_multiple_of(w)
                } =>
                {
                    crate::lower::lower(self.ctx(), |l| {
                        let ids_v = l.read(self.tensor(*ids))?;
                        let table_v = l.read(self.tensor(*table))?;
                        let o_y = self.tensor(*y);
                        let v = gather::embed_folded(l.f(), ids_v, table_v, *vocab, o_y.landing())?;
                        l.land(o_y, v)
                    })
                }
                None if self.tensor(*table).rows < *vocab => crate::lower::lower(self.ctx(), |l| {
                    let ids_v = l.read(self.tensor(*ids))?;
                    let table_v = l.read(self.tensor(*table))?;
                    let o_y = self.tensor(*y);
                    let v = gather::embed_vocab_shard(
                        l.f(),
                        ids_v,
                        table_v,
                        self.rank(),
                        o_y.landing(),
                    )?;
                    l.land(o_y, v)
                }),
                None => crate::lower::lower(self.ctx(), |l| {
                    let ids_v = l.read(self.tensor(*ids))?;
                    let table_v = l.read(self.tensor(*table))?;
                    let o_y = self.tensor(*y);
                    let v = gather::embed(l.f(), ids_v, table_v, *vocab, o_y.landing())?;
                    l.land(o_y, v)
                }),
            },

            Gather::Embed {
                scales: Some(_),
                weights: None,
                concat: true,
                ..
            } => Err(crate::lower::stablehlo::Error::Unsupported {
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
                    let ids = self.tensor(*ids);
                    let width = self.tensor(*y).width / ids.width.max(1);
                    let guard = gather::table_rows(&bank, width).min(*vocab);
                    crate::lower::lower(self.ctx(), |l| {
                        let ids_v = l.read(ids)?;
                        let table_v = l.bank(bank)?;
                        let o_y = self.tensor(*y);
                        let v = gather::embed_concat_mb_4bit(
                            l.f(),
                            ids_v,
                            table_v,
                            guard,
                            o_y.landing(),
                        )?;
                        l.land(o_y, v)
                    })
                }
                None => {
                    let plane = self.tensor(*table);
                    let ids = self.tensor(*ids);
                    let width = self.tensor(*y).width / ids.width.max(1);
                    // a gather-only table whose rows do not tile 128 lanes lands
                    // folded, `[V/f, f·row]` (`crate::weights::gather_only`)
                    let fold =
                        if width > 0 && plane.width > width && plane.width.is_multiple_of(width) {
                            plane.width / width
                        } else {
                            1
                        };
                    let guard = plane.rows.saturating_mul(fold).min(*vocab);
                    crate::lower::lower(self.ctx(), |l| {
                        let ids_v = l.read(ids)?;
                        let table_v = l.read(plane)?;
                        let o_y = self.tensor(*y);
                        let v = gather::embed_concat(
                            l.f(),
                            ids_v,
                            table_v,
                            guard,
                            fold,
                            o_y.landing(),
                        )?;
                        l.land(o_y, v)
                    })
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
                if left_dim == right_dim {
                    crate::lower::lower(self.ctx(), |l| {
                        let x_v = l.read(self.tensor(*x))?;
                        let o_left = self.tensor(*left);
                        let o_right = self.tensor(*right);
                        let (v0, v1) = gather::split_q_gate(
                            l.f(),
                            x_v,
                            *left_dim,
                            o_left.landing(),
                            o_right.landing(),
                        )?;
                        l.land(o_left, v0)?;
                        l.land(o_right, v1)?;
                        Ok(())
                    })
                } else {
                    crate::lower::attn::mla::split_q_b(
                        self.ctx(),
                        self.tensor(*x),
                        *heads,
                        *left_dim,
                        *right_dim,
                        self.tensor(*left),
                        self.tensor(*right),
                    )
                }
            }
            Gather::SplitCols { x, widths, outs } => match (widths.as_slice(), outs.as_slice()) {
                ([w0, _], [left, right]) => crate::lower::lower(self.ctx(), |l| {
                    let x_v = l.read(self.tensor(*x))?;
                    let o_left = self.tensor(*left);
                    let o_right = self.tensor(*right);
                    let (v0, v1) =
                        gather::split_rows(l.f(), x_v, *w0, o_left.landing(), o_right.landing())?;
                    l.land(o_left, v0)?;
                    l.land(o_right, v1)?;
                    Ok(())
                }),
                ([q_width, kv_width, kv_width2], [q, k, v]) if kv_width == kv_width2 => {
                    crate::lower::lower(self.ctx(), |l| {
                        let packed_v = l.read(self.tensor(*x))?;
                        let o_q = self.tensor(*q);
                        let o_k = self.tensor(*k);
                        let o_v = self.tensor(*v);
                        let (v0, v1, v2) = gather::split_qkv(
                            l.f(),
                            packed_v,
                            *q_width,
                            *kv_width,
                            o_q.landing(),
                            o_k.landing(),
                            o_v.landing(),
                        )?;
                        l.land(o_q, v0)?;
                        l.land(o_k, v1)?;
                        l.land(o_v, v2)?;
                        Ok(())
                    })
                }
                _ => crate::lower::lower(self.ctx(), |l| {
                    let x_v = l.read(self.tensor(*x))?;
                    let mut offset = 0u32;
                    for (&w, &out) in widths.iter().zip(outs.iter()) {
                        let o_y = self.tensor(out);
                        let v = gather::slice(l.f(), x_v, offset, w, o_y.landing())?;
                        l.land(o_y, v)?;
                        offset += w;
                    }
                    Ok(())
                }),
            },

            Gather::PoolRows { x, side, y } => crate::lower::lower(self.ctx(), |l| {
                let x_v = l.read(self.tensor(*x))?;
                let o_y = self.tensor(*y);
                let v = gather::pool_rows(l.f(), x_v, *side, o_y.landing())?;
                l.land_head(o_y, v)
            }),

            Gather::MergeRows { x, side, y } => crate::lower::lower(self.ctx(), |l| {
                let x_v = l.read(self.tensor(*x))?;
                let o_y = self.tensor(*y);
                let v = gather::merge_rows(l.f(), x_v, *side, o_y.landing())?;
                l.land_head(o_y, v)
            }),

            Gather::Pixels {
                x,
                patch,
                mean,
                std,
                order,
                temporal,
                y,
            } => crate::lower::lower(self.ctx(), |l| {
                let x_v = l.read(self.tensor(*x))?;
                let o_y = self.tensor(*y);
                if let Some(v) = gather::pixels(
                    l.f(),
                    x_v,
                    *patch,
                    *mean,
                    *std,
                    *order == poem_ir::PixelOrder::Chw,
                    *temporal,
                    o_y.landing(),
                )? {
                    l.land_head(o_y, v)?;
                }
                Ok(())
            }),

            Gather::GroupRows {
                csr,
                groups,
                lanes,
                y,
            } => crate::lower::lower(self.ctx(), |l| {
                let csr_v = l.read(self.tensor(*csr))?;
                let groups_v = l.read(self.tensor(*groups))?;
                let lanes_v = l.read(self.tensor(*lanes))?;
                let o_y = self.tensor(*y);
                let v = crate::lower::stablehlo::conv::rule::group_rows(
                    l.f(),
                    csr_v,
                    groups_v,
                    lanes_v,
                    o_y.landing(),
                )?;
                l.land(o_y, v)
            }),
            Gather::GroupFirst {
                x,
                csr,
                groups,
                lanes,
                y,
            } => crate::lower::lower(self.ctx(), |l| {
                let x_v = l.read(self.uncut(*x))?;
                let csr_v = l.read(self.tensor(*csr))?;
                let groups_v = l.read(self.tensor(*groups))?;
                let lanes_v = l.read(self.tensor(*lanes))?;
                let o_y = self.tensor(*y);
                let v = crate::lower::stablehlo::conv::rule::group_first(
                    l.f(),
                    x_v,
                    csr_v,
                    groups_v,
                    lanes_v,
                    o_y.landing(),
                )?;
                l.land(o_y, v)
            }),
            Gather::ConcatCols { xs, y } => crate::lower::lower(self.ctx(), |l| {
                if xs.len() > 1 && xs.iter().all(|v| *v == xs[0]) {
                    let x_v = l.read(self.tensor(xs[0]))?;
                    let o_y = self.tensor(*y);
                    let v = crate::lower::stablehlo::elemwise::hc::expand(
                        l.f(),
                        x_v,
                        xs.len() as u32,
                        o_y.landing(),
                    )?;
                    return l.land(o_y, v);
                }
                let mut vals = Vec::with_capacity(xs.len());
                for x in xs {
                    vals.push(l.read(self.tensor(*x))?);
                }
                let o_y = self.tensor(*y);
                let v = gather::concat_cols(l.f(), &vals, o_y.landing())?;
                l.land(o_y, v)
            }),
            Gather::SplitQkvPadded {
                packed,
                heads,
                widths,
                head_dim,
                q,
                k,
                v,
            } => crate::lower::lower(self.ctx(), |l| {
                let p = l.read(self.tensor(*packed))?;
                let (o_q, o_k, o_v) = (self.tensor(*q), self.tensor(*k), self.tensor(*v));
                let (qv, kv, vv) = gather::split_qkv_padded(
                    l.f(),
                    p,
                    *heads,
                    *widths,
                    *head_dim,
                    o_q.landing(),
                    o_k.landing(),
                    o_v.landing(),
                )?;
                l.land(o_q, qv)?;
                l.land(o_k, kv)?;
                l.land(o_v, vv)
            }),
            Gather::SegmentPool { x, csr, pooling, y } => {
                let Some(bounds) = self.lane_bounds(*csr) else {
                    return Err(crate::lower::stablehlo::error::refuse(
                        op.name(),
                        "it pools a selection's lanes, and its bounds are not those of one",
                    ));
                };
                crate::lower::lower(self.ctx(), |l| {
                    let x_v = l.read(self.uncut(*x))?;
                    let bounds_v = l.read(bounds)?;
                    let o_y = self.tensor(*y);
                    let v = gather::segment_pool(l.f(), x_v, bounds_v, *pooling, o_y.landing())?;
                    l.land(o_y, v)
                })
            }
            Gather::GridTaps {
                kind: poem_ir::TapKind::CentresEdge,
                ..
            } => Err(crate::lower::stablehlo::Error::Backend {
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
            } => crate::lower::lower(self.ctx(), |l| {
                let positions_v = l.read(self.tensor(*positions))?;
                let (grids, segments) = (self.tensor(*grids), self.tensor(*segments));
                let bilinear = if *kind != poem_ir::TapKind::Axes {
                    let segments = l.read(segments)?;
                    Some(gather::Bilinear {
                        segments,
                        grids: l.read(grids)?,
                        centered: *kind == poem_ir::TapKind::CentresZeros,
                    })
                } else {
                    None
                };
                let o_ids = self.tensor(*ids);
                let o_weights = self.tensor(*weights);
                if let Some((v0, v1)) = gather::grid_taps(
                    l.f(),
                    positions_v,
                    grids,
                    segments,
                    bilinear,
                    *side,
                    o_ids.landing(),
                    o_weights.landing(),
                )? {
                    l.land_head(o_ids, v0)?;
                    l.land_head(o_weights, v1)?;
                }
                Ok(())
            }),

            Gather::ScatterLiveRows {
                src,
                routes,
                y,
                y_out: _,
            } => crate::lower::lower(self.ctx(), |l| {
                let routes_v = l.read(self.tensor(*routes))?;
                let src_v = l.read(self.tensor(*src))?;
                let y_v = l.read(self.uncut(*y))?;
                let o_y = self.uncut(*y);
                let v = gather::scatter_live_rows(l.f(), src_v, routes_v, y_v)?;
                l.land(o_y, v)
            }),

            Gather::Embed {
                ids,
                weights: Some(weights),
                table,
                vocab,
                y,
                scales: None,
                concat: false,
                ..
            } => crate::lower::lower(self.ctx(), |l| {
                let table_v = l.read(self.tensor(*table))?;
                let ids_v = l.read(self.tensor(*ids))?;
                let weights_v = l.read(self.tensor(*weights))?;
                let o_y = self.tensor(*y);
                let v = gather::embed_weighted(
                    l.f(),
                    ids_v,
                    weights_v,
                    table_v,
                    *vocab,
                    o_y.landing(),
                )?;
                l.land(o_y, v)
            }),

            // The forms no builder makes.
            Gather::Embed { .. } => {
                Err(crate::lower::stablehlo::Error::Unsupported { op: op.name() })
            }

            Gather::PackRows { x, perm, y } => crate::lower::lower(self.ctx(), |l| {
                let perm_v = l.read(self.tensor(*perm))?;
                let x_v = l.read(self.uncut(*x))?;
                let o_y = self.tensor(*y);
                let v = gather::pack_rows(l.f(), x_v, perm_v, o_y.landing())?;
                l.land(o_y, v)
            }),
            Gather::UnpackRows { x, perm, y } => crate::lower::lower(self.ctx(), |l| {
                let perm_v = l.read(self.tensor(*perm))?;
                let x_v = l.read(self.tensor(*x))?;
                let y_v = l.read(self.uncut(*y))?;
                let o_y = self.uncut(*y);
                let v = gather::unpack_rows(l.f(), x_v, perm_v, y_v)?;
                l.land(o_y, v)
            }),
            Gather::Rows { x, rows, y } => crate::lower::lower(self.ctx(), |l| {
                let index_v = l.read(self.tensor(*rows))?;
                let o_tight = self.tensor(*y);
                if self.is_adapter_bank(*x) {
                    let bank_v = self.gather_adapter_plane(*x, "gather.rows", l)?;
                    if let Some(v) =
                        crate::lower::stablehlo::linear::lora::bank_gather(l.f(), bank_v, index_v)?
                    {
                        l.land(o_tight, v)?;
                    }
                    return Ok(());
                }
                let wide_v = l.read(self.uncut(*x))?;
                let v = gather::gather_rows(l.f(), wide_v, index_v, o_tight.landing())?;
                l.land(o_tight, v)
            }),
            Gather::Slice {
                x,
                offset,
                width,
                y,
            } => crate::lower::lower(self.ctx(), |l| {
                let x_v = l.read(self.tensor(*x))?;
                let o_y = self.tensor(*y);
                let v = gather::slice(l.f(), x_v, *offset, *width, o_y.landing())?;
                l.land(o_y, v)
            }),
            Gather::Transpose { x, dims, perm, y } => crate::lower::lower(self.ctx(), |l| {
                let x_v = l.read(self.tensor(*x))?;
                let o_y = self.tensor(*y);
                let v = gather::transpose(l.f(), x_v, dims, perm, o_y.landing())?;
                l.land(o_y, v)
            }),
            Gather::CodebookLut { .. } => {
                Err(crate::lower::stablehlo::Error::Unsupported { op: op.name() })
            }
        }
    }
}
