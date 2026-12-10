use crate::kernels_metal::sampling;
use poem_exec::{DispatchSampling, KernelError};
use poem_ir::Sampling;

use crate::run::Run;

impl DispatchSampling for Run<'_> {
    fn dispatch(&mut self, op: &Sampling) -> Result<(), KernelError> {
        self.sampling(op).map_err(crate::error::kernel)
    }
}

impl Run<'_> {
    fn try_sampling_primitive(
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

    fn sampling(&mut self, op: &Sampling) -> Result<(), crate::kernels_metal::Error> {
        match op {
            Sampling::TopK {
                x,
                k,
                values,
                indices,
            } => {
                if self.try_sampling_primitive(
                    "sampling.top_k",
                    vec![Some(*x)],
                    vec![Some(*values), Some(*indices)],
                    vec![poem_ir::BoundAttr::U32(*k)],
                )? {
                    return Ok(());
                }
                sampling::topk(
                    self.ctx(),
                    self.tensor(*x)?,
                    *k,
                    self.tensor(*values)?,
                    self.tensor(*indices)?,
                )
            }
            Sampling::Argmax { xs, y } => {
                for (column, x) in xs.iter().enumerate() {
                    let col = u32::try_from(column).expect("a draft depth inside u32");
                    if self.try_sampling_primitive(
                        "sampling.argmax",
                        vec![Some(*x)],
                        vec![Some(*y)],
                        vec![poem_ir::BoundAttr::U32(col)],
                    )? {
                        continue;
                    }
                    sampling::argmax(self.ctx(), self.tensor(*x)?, col, self.tensor(*y)?)?;
                }
                Ok(())
            }
            Sampling::SelectorWalk {
                cand,
                unary,
                hp,
                tokens,
                pred,
                succ,
                first,
                picks,
            } => {
                let ragged = self.ragged(*cand)?;
                let lanes = ragged.indptr.rows.saturating_sub(1);
                if lanes > 0
                    && self.try_sampling_primitive(
                        "sampling.selector_walk",
                        vec![
                            Some(*cand),
                            Some(*unary),
                            *hp,
                            Some(*tokens),
                            Some(*pred),
                            Some(*succ),
                        ],
                        vec![Some(*picks)],
                        vec![
                            poem_ir::BoundAttr::U32(*first),
                            poem_ir::BoundAttr::U32(lanes),
                        ],
                    )?
                {
                    return Ok(());
                }
                sampling::selector_walk::walk(
                    self.ctx(),
                    ragged,
                    self.tensor(*unary)?,
                    hp.map(|hp| self.tensor(hp)).transpose()?,
                    self.tensor(*tokens)?,
                    self.tensor(*pred)?,
                    self.tensor(*succ)?,
                    *first,
                    self.tensor(*picks)?,
                )
            }
            Sampling::MarkovWalk {
                logits,
                tokens,
                positions,
                ends,
                embed,
                head,
                block,
                biased,
                picks,
            } => sampling::markov_walk(
                self.ctx(),
                self.tensor(*logits)?,
                self.tensor(*tokens)?,
                self.tensor(*positions)?,
                self.tensor(*ends)?,
                self.tensor(*embed)?,
                self.tensor(*head)?,
                *block,
                self.tensor(*biased)?,
                self.tensor(*picks)?,
            ),
        }
    }
}
