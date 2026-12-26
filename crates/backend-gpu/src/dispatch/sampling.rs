use poem_exec::{DispatchSampling, KernelError};
use poem_ir::{Operands, Sampling};

use crate::backend::GpuApi;
use crate::run::Run;

impl<B: GpuApi> DispatchSampling for Run<'_, B> {
    fn dispatch(&mut self, op: &Sampling) -> Result<(), KernelError> {
        let done = self.sampling(op).map_err(crate::error::kernel);
        crate::zz::note(op, done)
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
            Sampling::TopK { .. } | Sampling::MarkovWalk { .. } | Sampling::SelectorWalk { .. } => {
                Err(crate::kernels_slang::Error::Unsupported { op: op.name() })
            }
        }
    }
}
