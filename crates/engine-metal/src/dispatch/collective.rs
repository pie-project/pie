use kernels_metal::collective;
use poem_exec::{DispatchCollective, KernelError};
use poem_ir::Collective;

use crate::run::Run;

impl DispatchCollective for Run<'_> {
    fn dispatch(&mut self, op: &Collective) -> Result<(), KernelError> {
        self.collective(op).map_err(crate::error::kernel)
    }
}

fn tensor_bytes(t: kernels_metal::Tensor) -> Result<usize, kernels_metal::Error> {
    let elem = poem_compiler::arena::elem_bytes(t.dtype).ok_or_else(|| {
        kernels_metal::Error::Backend {
            op: "collective",
            detail: format!("unsupported collective dtype {:?}", t.dtype),
        }
    })? as usize;
    Ok((t.rows as usize)
        .saturating_mul(t.width as usize)
        .saturating_mul(elem))
}

impl Run<'_> {
    fn collective(&mut self, op: &Collective) -> Result<(), kernels_metal::Error> {
        match op {
            Collective::AllReduce { buf, comm, .. } => {
                if self.is_dry() {
                    return Ok(());
                }
                if let Some(hc) = self.host_comm()
                    && hc.has_channel(*comm)
                {
                    let t = self.tensor(*buf)?;
                    let nbytes = tensor_bytes(t)?;
                    if nbytes == 0 {
                        return Ok(());
                    }
                    self.ctx().sync_for_host()?;
                    let raw = self.handles().read(t.buf, nbytes as u64).map_err(|e| {
                        kernels_metal::Error::Backend {
                            op: "collective.all_reduce",
                            detail: e.to_string(),
                        }
                    })?;
                    let mut vals = comm::decode_bytes_to_f32(t.dtype, &raw).map_err(|e| {
                        kernels_metal::Error::Backend {
                            op: "collective.all_reduce",
                            detail: e.to_string(),
                        }
                    })?;
                    hc.all_reduce_f32(*comm, comm::ReduceOp::Sum, &mut vals)
                        .map_err(|e| kernels_metal::Error::Backend {
                            op: "collective.all_reduce",
                            detail: e.to_string(),
                        })?;
                    let mut out = vec![0u8; nbytes];
                    comm::encode_f32_to_bytes(t.dtype, &vals, &mut out).map_err(|e| {
                        kernels_metal::Error::Backend {
                            op: "collective.all_reduce",
                            detail: e.to_string(),
                        }
                    })?;
                    return self.handles().write(t.buf, &out).map_err(|e| {
                        kernels_metal::Error::Backend {
                            op: "collective.all_reduce",
                            detail: e.to_string(),
                        }
                    });
                }
                collective::all_reduce(self.ctx(), self.tensor(*buf)?)
            }
            Collective::AllGather { x, y, comm } => {
                if self.is_dry() {
                    return Ok(());
                }
                if let Some(hc) = self.host_comm()
                    && hc.has_channel(*comm)
                {
                    let tx = self.tensor(*x)?;
                    let ty = self.tensor(*y)?;
                    let x_bytes = tensor_bytes(tx)?;
                    let y_bytes = tensor_bytes(ty)?;
                    if y_bytes == 0 {
                        return Ok(());
                    }
                    self.ctx().sync_for_host()?;
                    let send = self.handles().read(tx.buf, x_bytes as u64).map_err(|e| {
                        kernels_metal::Error::Backend {
                            op: "collective.all_gather",
                            detail: e.to_string(),
                        }
                    })?;
                    let mut recv = vec![0u8; y_bytes];
                    hc.all_gather_bytes(*comm, &send, &mut recv).map_err(|e| {
                        kernels_metal::Error::Backend {
                            op: "collective.all_gather",
                            detail: e.to_string(),
                        }
                    })?;
                    return self.handles().write(ty.buf, &recv).map_err(|e| {
                        kernels_metal::Error::Backend {
                            op: "collective.all_gather",
                            detail: e.to_string(),
                        }
                    });
                }
                collective::all_gather(self.ctx(), self.tensor(*x)?, self.tensor(*y)?)
            }
            Collective::ReduceScatter { x, y, comm } => {
                if self.is_dry() {
                    return Ok(());
                }
                if let Some(hc) = self.host_comm()
                    && hc.has_channel(*comm)
                {
                    let tx = self.tensor(*x)?;
                    let ty = self.tensor(*y)?;
                    let x_bytes = tensor_bytes(tx)?;
                    let y_bytes = tensor_bytes(ty)?;
                    if y_bytes == 0 {
                        return Ok(());
                    }
                    self.ctx().sync_for_host()?;
                    let raw = self.handles().read(tx.buf, x_bytes as u64).map_err(|e| {
                        kernels_metal::Error::Backend {
                            op: "collective.reduce_scatter",
                            detail: e.to_string(),
                        }
                    })?;
                    let send_vals = comm::decode_bytes_to_f32(tx.dtype, &raw).map_err(|e| {
                        kernels_metal::Error::Backend {
                            op: "collective.reduce_scatter",
                            detail: e.to_string(),
                        }
                    })?;
                    let recv_elems = (ty.rows as usize).saturating_mul(ty.width as usize);
                    let mut recv_vals = vec![0.0f32; recv_elems];
                    hc.reduce_scatter_f32(*comm, comm::ReduceOp::Sum, &send_vals, &mut recv_vals)
                        .map_err(|e| kernels_metal::Error::Backend {
                            op: "collective.reduce_scatter",
                            detail: e.to_string(),
                        })?;
                    let mut out = vec![0u8; y_bytes];
                    comm::encode_f32_to_bytes(ty.dtype, &recv_vals, &mut out).map_err(|e| {
                        kernels_metal::Error::Backend {
                            op: "collective.reduce_scatter",
                            detail: e.to_string(),
                        }
                    })?;
                    return self.handles().write(ty.buf, &out).map_err(|e| {
                        kernels_metal::Error::Backend {
                            op: "collective.reduce_scatter",
                            detail: e.to_string(),
                        }
                    });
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
