use crate::kernels_metal::elemwise::gate;
use crate::kernels_metal::gather;
use poem_exec::{DispatchGather, KernelError};
use poem_ir::Gather;
use poem_ir::Operands;

use crate::run::Run;

impl DispatchGather for Run<'_> {
    fn dispatch(&mut self, op: &Gather) -> Result<(), KernelError> {
        self.gather(op).map_err(crate::error::kernel)
    }
}

impl Run<'_> {
    fn gather(&mut self, op: &Gather) -> Result<(), crate::kernels_metal::Error> {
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
                let Some(hash) = self.ple_hash(mults, primes, offsets)? else {
                    return Err(crate::kernels_metal::Error::Unsupported { op: op.name() });
                };
                let ext_ids = self.rs_extend(OP, &seat, *ids)?;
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
                let Some(hash) = self.ple_hash(mults, primes, offsets)? else {
                    return Err(crate::kernels_metal::Error::Unsupported { op: op.name() });
                };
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
                Some(bank) => gather::embed_gather_mb_4bit(
                    self.ctx(),
                    self.tensor(*ids)?,
                    bank,
                    self.bank_rows(*table),
                    *vocab,
                    self.tensor(*y)?,
                ),
                // A tensor-parallel rank's band of a vocab-split table.
                None if self.row_table(*table).is_none() && self.tensor(*table)?.rows < *vocab => {
                    gather::embed_vocab_shard(
                        self.ctx(),
                        self.tensor(*ids)?,
                        self.tensor(*table)?,
                        self.tp_rank(),
                        self.tensor(*y)?,
                    )
                }
                None => gather::embed_tabled(
                    self.ctx(),
                    self.tensor(*ids)?,
                    self.tensor(*table)?,
                    self.row_table(*table),
                    *vocab,
                    self.tensor(*y)?,
                ),
            },
            Gather::Embed {
                scales: Some(_),
                weights: None,
                concat: true,
                ..
            } => Err(crate::kernels_metal::Error::Unsupported {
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
            } => match self.banked(*table)? {
                Some(bank) => {
                    let guard = bank.codes.rows.min(*vocab);
                    gather::embed_concat_mb_4bit(
                        self.ctx(),
                        self.tensor(*ids)?,
                        bank,
                        guard,
                        self.tensor(*y)?,
                    )
                }
                None => {
                    let plane = self.tensor(*table)?;
                    let guard = plane.rows.min(*vocab);
                    gather::embed_concat(
                        self.ctx(),
                        self.tensor(*ids)?,
                        plane,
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
            Gather::SplitCols { outs, .. }
                if outs.len() == 2 && self.landed_ahead(outs[0]) =>
            {
                Ok(())
            }
            Gather::SplitCols { x, widths, outs } => {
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
                gather::pool_rows(self.ctx(), self.tensor(*x)?, *side, self.tensor(*y)?)
            }
            Gather::MergeRows { x, side, y } => {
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
            } => gather::pixels(
                self.ctx(),
                self.tensor(*x)?,
                *patch,
                *mean,
                *std,
                *order == poem_ir::PixelOrder::Chw,
                *temporal,
                self.tensor(*y)?,
            ),
            Gather::GroupFirst {
                x,
                csr,
                groups,
                lanes,
                y,
            } => crate::kernels_metal::conv::rule::group_first(
                self.ctx(),
                self.tensor(*x)?,
                self.tensor(*csr)?,
                self.tensor(*groups)?,
                self.tensor(*lanes)?,
                self.tensor(*y)?,
            ),
            Gather::GroupRows {
                csr,
                groups,
                lanes,
                y,
            } => crate::kernels_metal::conv::rule::group_rows(
                self.ctx(),
                self.tensor(*csr)?,
                self.tensor(*groups)?,
                self.tensor(*lanes)?,
                self.tensor(*y)?,
            ),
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
            Gather::SplitQkvPadded { .. } => Err(crate::kernels_metal::Error::Unsupported {
                op: "gather.split_qkv_padded",
            }),
            Gather::GridTaps {
                positions,
                grids,
                segments,
                kind,
                side,
                ids,
                weights,
            } => gather::grid_taps(
                self.ctx(),
                self.tensor(*positions)?,
                self.tensor(*grids)?,
                self.tensor(*segments)?,
                *kind == poem_ir::TapKind::Bilinear,
                *side,
                self.tensor(*ids)?,
                self.tensor(*weights)?,
            ),
            Gather::ScatterLiveRows {
                src,
                routes,
                y,
                y_out: _,
            } => gather::scatter_live_rows(
                self.ctx(),
                self.tensor(*src)?,
                self.tensor(*routes)?,
                self.uncut(*y)?,
            ),
            Gather::Embed {
                ids,
                weights: Some(weights),
                table,
                vocab,
                y,
                scales: None,
                concat: false,
                ..
            } => gather::embed_weighted(
                self.ctx(),
                self.tensor(*ids)?,
                self.tensor(*weights)?,
                self.tensor(*table)?,
                *vocab,
                self.tensor(*y)?,
            ),
            // The forms no builder makes.
            Gather::Embed { .. } => Err(crate::kernels_metal::Error::Unsupported { op: op.name() }),
            Gather::PackRows { x, perm, y } => gather::pack_rows(
                self.ctx(),
                self.uncut(*x)?,
                self.tensor(*perm)?,
                self.tensor(*y)?,
            ),
            Gather::UnpackRows { x, perm, y } => gather::unpack_rows(
                self.ctx(),
                self.tensor(*x)?,
                self.tensor(*perm)?,
                self.uncut(*y)?,
            ),
            Gather::Rows { x, rows, y } => gather::gather_rows(
                self.ctx(),
                self.uncut(*x)?,
                self.tensor(*rows)?,
                self.tensor(*y)?,
            ),
            Gather::Slice {
                x,
                offset,
                width,
                y,
            } => gather::slice(
                self.ctx(),
                self.tensor(*x)?,
                *offset,
                *width,
                self.tensor(*y)?,
            ),
            Gather::Transpose { .. } | Gather::CodebookLut { .. } => {
                Err(crate::kernels_metal::Error::Unsupported { op: op.name() })
            }
        }
    }
}
