use crate::kernels_metal::collective;
use poem_exec::{DispatchCollective, KernelError};
use poem_ir::Collective;

use crate::run::Run;

impl DispatchCollective for Run<'_> {
    fn dispatch(&mut self, op: &Collective) -> Result<(), KernelError> {
        self.collective(op).map_err(crate::error::kernel)
    }
}

impl Run<'_> {
    fn collective(&mut self, op: &Collective) -> Result<(), crate::kernels_metal::Error> {
        match op {
            Collective::AllReduce { buf, buf_out: _ } => {
                collective::all_reduce(self.ctx(), self.tensor(*buf)?)
            }
            Collective::AllGather { x, y } => {
                collective::all_gather(self.ctx(), self.tensor(*x)?, self.tensor(*y)?)
            }
            Collective::ReduceScatter { x, y } => {
                collective::reduce_scatter(self.ctx(), self.tensor(*x)?, self.tensor(*y)?)
            }
            Collective::Dispatch { .. } => {
                Err(crate::kernels_metal::Error::Unsupported { op: "dispatch" })
            }
            Collective::Combine { .. } => Err(crate::kernels_metal::Error::Unsupported { op: "combine" }),
        }
    }
}
