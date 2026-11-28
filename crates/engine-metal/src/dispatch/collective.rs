use kernels_metal::collective;
use poem_exec::{DispatchCollective, KernelError};
use poem_ir::Collective;

use crate::run::Run;

impl DispatchCollective for Run<'_> {
    fn dispatch(&mut self, op: &Collective) -> Result<(), KernelError> {
        self.collective(op).map_err(crate::error::kernel)
    }
}

impl Run<'_> {
    fn collective(&mut self, op: &Collective) -> Result<(), kernels_metal::Error> {
        match op {
            Collective::AllReduce { buf, .. } => {
                if self.is_dry() {
                    return Ok(());
                }
                collective::all_reduce(self.ctx(), self.tensor(*buf)?)
            }
            Collective::AllGather { x, y, .. } => {
                if self.is_dry() {
                    return Ok(());
                }
                collective::all_gather(self.ctx(), self.tensor(*x)?, self.tensor(*y)?)
            }
            Collective::ReduceScatter { x, y, .. } => {
                if self.is_dry() {
                    return Ok(());
                }
                collective::reduce_scatter(self.ctx(), self.tensor(*x)?, self.tensor(*y)?)
            }
            Collective::Send { .. } => {
                if self.is_dry() || self.host_comm_active() {
                    Ok(())
                } else {
                    Err(kernels_metal::Error::Unsupported { op: "send" })
                }
            }
            Collective::Recv { .. } => {
                if self.is_dry() || self.host_comm_active() {
                    Ok(())
                } else {
                    Err(kernels_metal::Error::Unsupported { op: "recv" })
                }
            }
            Collective::Dispatch { .. } => {
                Err(kernels_metal::Error::Unsupported { op: "dispatch" })
            }
            Collective::Combine { .. } => Err(kernels_metal::Error::Unsupported { op: "combine" }),
        }
    }
}
