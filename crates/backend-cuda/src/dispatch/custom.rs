use poem_exec::{DispatchFused, KernelError};

use crate::run::Run;

impl DispatchFused for Run<'_> {
    fn cover(
        &mut self,
        trace: &poem_ir::Trace,
        cover: &poem_ir::Cover,
        rows: u32,
    ) -> Result<bool, KernelError> {
        self.dispatch_cover(trace, cover, rows)
    }
}
