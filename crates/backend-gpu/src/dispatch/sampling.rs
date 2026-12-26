use poem_exec::{DispatchSampling, KernelError};
use poem_ir::Sampling;

use crate::backend::GpuApi;
use crate::kernels_slang::sampling::{markov_walk, selector_walk, topk};
use crate::run::Run;

impl<B: GpuApi> DispatchSampling for Run<'_, B> {
    fn dispatch(&mut self, op: &Sampling) -> Result<(), KernelError> {
        self.sampling(op).map_err(crate::error::kernel)
    }
}

impl<B: GpuApi> Run<'_, B> {
    fn try_sampling_primitive(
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

    fn sampling(&mut self, op: &Sampling) -> Result<(), crate::kernels_slang::Error> {
        match op {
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
                    crate::kernels_slang::sampling::argmax::argmax(
                        self.ctx,
                        self.tensor(*x),
                        col,
                        self.tensor(*y),
                    )?;
                }
                Ok(())
            }
            Sampling::TopK {
                x,
                k,
                values,
                indices,
            } => topk::top_k(
                self.ctx,
                self.halves(*x, self.tensor(*x)),
                *k,
                self.tensor(*values),
                self.tensor(*indices),
            ),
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
            } => markov_walk::markov_walk(
                self.ctx,
                self.halves(*logits, self.tensor(*logits)),
                self.tensor(*tokens),
                self.tensor(*positions),
                self.tensor(*ends),
                self.tensor(*embed),
                self.tensor(*head),
                *block,
                self.halves(*biased, self.tensor(*biased)),
                self.tensor(*picks),
            ),
            Sampling::SelectorWalk {
                cand,
                unary,
                hp,
                tokens,
                pred,
                succ,
                first,
                picks,
            } => selector_walk::selector_walk(
                self.ctx,
                self.tensor(*cand),
                self.csr(),
                self.tensor(*unary),
                hp.map(|hp| self.halves(hp, self.tensor(hp))),
                self.tensor(*tokens),
                self.tensor(*pred),
                self.tensor(*succ),
                *first,
                self.tensor(*picks),
            ),
        }
    }
}
