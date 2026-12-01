use poem_exec::{DispatchSampling, KernelError};
use poem_ir::Sampling;

use crate::run::Run;

impl DispatchSampling for Run<'_> {
    fn dispatch(&mut self, op: &Sampling) -> Result<(), KernelError> {
        self.sampling(op).map_err(crate::error::kernel)
    }
}

impl Run<'_> {
    fn sampling(&mut self, op: &Sampling) -> Result<(), crate::kernels_cuda::Error> {
        match op {
            Sampling::TopK {
                x,
                k,
                values,
                indices,
            } => {
                if let Some(packs) = self.loaded_packs()
                    && packs.has_primitive("sampling.top_k")
                {
                    let call = poem_ir::BoundCall {
                        symbol: "sampling.top_k".to_owned(),
                        alt: 0,
                        ins: vec![Some(*x)].into(),
                        outs: vec![Some(*values), Some(*indices)].into(),
                        attrs: vec![poem_ir::BoundAttr::U32(*k)].into(),
                    };
                    match packs.try_dispatch_primitive(
                        self,
                        &call,
                        crate::plugins::PrimitiveMeta::default(),
                    ) {
                        Ok(true) => return Ok(()),
                        Ok(false) => {}
                        Err(e) => {
                            return Err(crate::kernels_cuda::Error::Backend {
                                op: "sampling.top_k",
                                detail: format!("{e}"),
                            });
                        }
                    }
                }
                #[cfg(feature = "rocm")]
                {
                    crate::kernels_cuda::sampling::top_k(
                        self.ctx(),
                        self.tensor(*x),
                        *k,
                        &mut self.tensor(*values),
                        &mut self.tensor(*indices),
                    )
                }
                #[cfg(not(feature = "rocm"))]
                {
                    Err(crate::kernels_cuda::Error::Unsupported {
                        op: "sampling.top_k",
                    })
                }
            }
            Sampling::Argmax { xs, y } => {
                for (column, x) in xs.iter().enumerate() {
                    let col = u32::try_from(column).expect("a draft depth inside u32");
                    if let Some(packs) = self.loaded_packs()
                        && packs.has_primitive("sampling.argmax")
                    {
                        let call = poem_ir::BoundCall {
                            symbol: "sampling.argmax".to_owned(),
                            alt: 0,
                            ins: vec![Some(*x)].into(),
                            outs: vec![Some(*y)].into(),
                            attrs: vec![poem_ir::BoundAttr::U32(col)].into(),
                        };
                        match packs.try_dispatch_primitive(
                            self,
                            &call,
                            crate::plugins::PrimitiveMeta::default(),
                        ) {
                            Ok(true) => continue,
                            Ok(false) => {}
                            Err(e) => {
                                return Err(crate::kernels_cuda::Error::Backend {
                                    op: "sampling.argmax",
                                    detail: format!("{e}"),
                                });
                            }
                        }
                    }
                    #[cfg(feature = "rocm")]
                    crate::kernels_cuda::sampling::argmax(
                        self.ctx(),
                        self.tensor(*x),
                        col,
                        &mut self.tensor(*y),
                    )?;
                    #[cfg(not(feature = "rocm"))]
                    return Err(crate::kernels_cuda::Error::Unsupported {
                        op: "sampling.argmax",
                    });
                }
                Ok(())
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
            } => {
                if let Some(packs) = self.loaded_packs()
                    && packs.has_primitive("sampling.markov_walk")
                {
                    let call = poem_ir::BoundCall {
                        symbol: "sampling.markov_walk".to_owned(),
                        alt: 0,
                        ins: vec![
                            Some(*logits),
                            Some(*tokens),
                            Some(*positions),
                            Some(*ends),
                            Some(*embed),
                            Some(*head),
                        ]
                        .into(),
                        outs: vec![Some(*biased), Some(*picks)].into(),
                        attrs: vec![poem_ir::BoundAttr::U32(*block)].into(),
                    };
                    match packs.try_dispatch_primitive(
                        self,
                        &call,
                        crate::plugins::PrimitiveMeta {
                            unwindowed: true,
                            ..Default::default()
                        },
                    ) {
                        Ok(true) => return Ok(()),
                        Ok(false) => {}
                        Err(e) => {
                            return Err(crate::kernels_cuda::Error::Backend {
                                op: "sampling.markov_walk",
                                detail: format!("{e}"),
                            });
                        }
                    }
                }
                #[cfg(feature = "rocm")]
                {
                    crate::kernels_cuda::sampling::markov_walk(
                        self.ctx(),
                        self.tensor(*logits),
                        self.tensor(*tokens),
                        self.tensor(*positions),
                        self.tensor(*ends),
                        self.tensor(*embed),
                        self.tensor(*head),
                        *block,
                        &mut self.tensor(*biased),
                        &mut self.tensor(*picks),
                    )
                }
                #[cfg(not(feature = "rocm"))]
                {
                    Err(crate::kernels_cuda::Error::Unsupported {
                        op: "sampling.markov_walk",
                    })
                }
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
                if let Some(packs) = self.loaded_packs()
                    && packs.has_primitive("sampling.selector_walk")
                {
                    let r_win = self.ragged(*cand);
                    let r_q = self.ragged_q(*cand);
                    if r_win.indptr.ptr == r_q.indptr.ptr
                        && let Some(lanes) = r_win.indptr.rows.checked_sub(1)
                        && lanes > 0
                    {
                        let call = poem_ir::BoundCall {
                            symbol: "sampling.selector_walk".to_owned(),
                            alt: 0,
                            ins: vec![
                                Some(*cand),
                                Some(*unary),
                                *hp,
                                Some(*tokens),
                                Some(*pred),
                                Some(*succ),
                            ]
                            .into(),
                            outs: vec![Some(*picks)].into(),
                            attrs: vec![
                                poem_ir::BoundAttr::U32(*first),
                                poem_ir::BoundAttr::U32(lanes),
                            ]
                            .into(),
                        };
                        match packs.try_dispatch_primitive(
                            self,
                            &call,
                            crate::plugins::PrimitiveMeta {
                                ragged_slot: Some(*cand),
                                ..Default::default()
                            },
                        ) {
                            Ok(true) => return Ok(()),
                            Ok(false) => {}
                            Err(e) => {
                                return Err(crate::kernels_cuda::Error::Backend {
                                    op: "sampling.selector_walk",
                                    detail: format!("{e}"),
                                });
                            }
                        }
                    }
                }
                crate::kernels_cuda::sampling::selector_walk(
                    self.ctx(),
                    self.ragged(*cand),
                    self.tensor(*unary),
                    hp.map(|hp| self.tensor(hp)),
                    self.tensor(*tokens),
                    self.tensor(*pred),
                    self.tensor(*succ),
                    *first,
                    &mut self.tensor(*picks),
                )
            }
        }
    }
}
