use crate::lower::stablehlo::collective;
use poem_exec::{DispatchCollective, KernelError};
use poem_ir::{Collective, Operands};

use crate::run::Run;

impl DispatchCollective for Run<'_> {
    fn dispatch(&mut self, op: &Collective) -> Result<(), KernelError> {
        self.ctx().scope(op.name());
        self.collective(op).map_err(crate::error::kernel)
    }
}

impl Run<'_> {
    fn collective(&mut self, op: &Collective) -> Result<(), crate::lower::stablehlo::Error> {
        let world = self.world();
        match op {
            Collective::AllReduce { buf, comm, .. } => crate::lower::lower(self.ctx(), |l| {
                let o_buf = self.tensor(*buf);
                let x_v = l.read(o_buf)?;
                let ch = (world > 1).then_some(i64::from(comm.0) + 1);
                let v = collective::all_reduce(l.f(), x_v, world, ch)?;
                l.land(o_buf, v)
            }),
            Collective::AllGather { x, y, comm } => crate::lower::lower(self.ctx(), |l| {
                let x_v = l.read(self.tensor(*x))?;
                let o_y = self.tensor(*y);
                let ch = (world > 1).then_some(i64::from(comm.0) + 1);
                let v = collective::all_gather(l.f(), x_v, o_y.landing(), world, ch)?;
                l.land(o_y, v)
            }),
            Collective::ReduceScatter { x, y, comm } => crate::lower::lower(self.ctx(), |l| {
                let x_v = l.read(self.tensor(*x))?;
                let o_y = self.tensor(*y);
                let ch = (world > 1).then_some(i64::from(comm.0) + 1);
                let v = collective::reduce_scatter(l.f(), x_v, o_y.landing(), world, ch)?;
                l.land(o_y, v)
            }),
            Collective::Send { x, comm, .. } => {
                if world > 1 {
                    let pairs: Vec<(i64, i64)> = (0..i64::from(world))
                        .map(|r| (r, (r + 1) % i64::from(world)))
                        .collect();
                    crate::lower::lower(self.ctx(), |l| {
                        let o_x = self.tensor(*x);
                        let x_v = l.read(o_x)?;
                        let v = collective::collective_permute(
                            l.f(),
                            x_v,
                            &pairs,
                            Some(i64::from(comm.0) + 1),
                        )?;
                        l.land(o_x, v)
                    })
                } else if self.host_comm_active() {
                    Ok(())
                } else {
                    Err(crate::lower::stablehlo::Error::Unsupported { op: "send" })
                }
            }
            Collective::Recv { y, comm, .. } => {
                if world > 1 {
                    let pairs: Vec<(i64, i64)> = (0..i64::from(world))
                        .map(|r| (r, (r + 1) % i64::from(world)))
                        .collect();
                    crate::lower::lower(self.ctx(), |l| {
                        let o_y = self.tensor(*y);
                        let y_v = l.read(o_y)?;
                        let v = collective::collective_permute(
                            l.f(),
                            y_v,
                            &pairs,
                            Some(i64::from(comm.0) + 1),
                        )?;
                        l.land(o_y, v)
                    })
                } else if self.host_comm_active() {
                    Ok(())
                } else {
                    Err(crate::lower::stablehlo::Error::Unsupported { op: "recv" })
                }
            }
            Collective::Dispatch { .. } => {
                Err(crate::lower::stablehlo::Error::Unsupported { op: "dispatch" })
            }
            Collective::Combine { .. } => {
                Err(crate::lower::stablehlo::Error::Unsupported { op: "combine" })
            }
        }
    }
}
