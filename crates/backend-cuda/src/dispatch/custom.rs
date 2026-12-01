use poem_exec::{DispatchFused, KernelError};

use crate::run::Run;

/// The cover symbols this backend's dispatch turns away.
/// With `try_pack_cover` removed (Phase K3), every spec declared in
/// `kernels/cuda/**/*.poem` is a Tier-1 `PoemConfigure` kernel handled directly
/// by `LoadedPacks::try_dispatch`.
#[cfg(test)]
pub(crate) fn refuses_symbol(symbol: &str) -> bool {
    !poem_compiler::kernels::builtin_specs("cuda")
        .iter()
        .any(|s| s.symbol == symbol)
}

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
