use poem_exec::{DispatchCollective, KernelError};
use poem_ir::Collective;

#[cfg(not(target_arch = "wasm32"))]
use crate::backend::Buffer as _;
use crate::backend::GpuApi;
#[cfg(not(target_arch = "wasm32"))]
use crate::run::HostCommMode;
use crate::run::Run;

impl<B: GpuApi> DispatchCollective for Run<'_, B> {
    fn dispatch(&mut self, op: &Collective) -> Result<(), KernelError> {
        self.collective(op).map_err(crate::error::kernel)
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn backend_err(op: &'static str, detail: impl ToString) -> crate::kernels_slang::Error {
    crate::kernels_slang::Error::Backend {
        op,
        detail: detail.to_string(),
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn tensor_bytes(t: crate::kernels_slang::Tensor) -> Result<usize, crate::kernels_slang::Error> {
    let elem = poem_compiler::arena::elem_bytes(t.dtype).ok_or_else(|| {
        backend_err(
            "collective",
            format!(
                "unsupported dtype {:?} for host-bridged collective",
                t.dtype
            ),
        )
    })? as usize;
    (t.rows as usize)
        .checked_mul(t.width as usize)
        .and_then(|n| n.checked_mul(elem))
        .ok_or_else(|| backend_err("collective", "tensor byte size overflow"))
}

impl<B: GpuApi> Run<'_, B> {
    #[cfg(not(target_arch = "wasm32"))]
    fn read_tensor_bytes(
        &self,
        op: &'static str,
        t: crate::kernels_slang::Tensor,
    ) -> Result<Vec<u8>, crate::kernels_slang::Error> {
        B::flush_recording().map_err(|e| backend_err(op, e))?;
        let nbytes = tensor_bytes(t)?;
        let binding = self
            .handles()
            .get(t.buf)
            .ok_or_else(|| backend_err(op, format!("unbound tensor handle {}", t.buf)))?;
        let mut raw = vec![0u8; nbytes];
        binding
            .buffer()
            .read(binding.offset(), &mut raw)
            .map_err(|e| backend_err(op, e))?;
        Ok(raw)
    }

    #[cfg(not(target_arch = "wasm32"))]
    fn write_tensor_bytes(
        &self,
        op: &'static str,
        t: crate::kernels_slang::Tensor,
        raw: &[u8],
    ) -> Result<(), crate::kernels_slang::Error> {
        B::flush_recording().map_err(|e| backend_err(op, e))?;
        let expected = tensor_bytes(t)?;
        if raw.len() != expected {
            return Err(backend_err(
                op,
                format!(
                    "byte size mismatch: expected {expected} ({}x{} {:?}), got {}",
                    t.rows,
                    t.width,
                    t.dtype,
                    raw.len()
                ),
            ));
        }
        let binding = self
            .handles()
            .get(t.buf)
            .ok_or_else(|| backend_err(op, format!("unbound tensor handle {}", t.buf)))?;
        binding
            .buffer()
            .write_shared(binding.offset(), raw)
            .map_err(|e| backend_err(op, e))
    }

    fn collective(&mut self, op: &Collective) -> Result<(), crate::kernels_slang::Error> {
        #[cfg(not(target_arch = "wasm32"))]
        let t = |id| self.tensor(id);
        match op {
            Collective::AllReduce { buf, comm, .. } => {
                if capture_row(self.values(), *buf) && self.scored().rows() == 0 {
                    return Ok(());
                }
                #[cfg(not(target_arch = "wasm32"))]
                match self.host_comm() {
                    HostCommMode::DryNoOp => return Ok(()),
                    HostCommMode::Live(hc) if hc.has_channel(*comm) => {
                        let mut tensor = t(*buf);
                        if capture_row(self.values(), *buf) {
                            tensor.rows = self.scored().rows();
                        }
                        let mut raw = self.read_tensor_bytes("collective.all_reduce", tensor)?;
                        let mut vals = comm::decode_bytes_to_f32(tensor.dtype, &raw)
                            .map_err(|e| backend_err("collective.all_reduce", e))?;
                        hc.all_reduce_f32(*comm, comm::ReduceOp::Sum, &mut vals)
                            .map_err(|e| backend_err("collective.all_reduce", e))?;
                        comm::encode_f32_to_bytes(tensor.dtype, &vals, &mut raw)
                            .map_err(|e| backend_err("collective.all_reduce", e))?;
                        return self.write_tensor_bytes("collective.all_reduce", tensor, &raw);
                    }
                    _ => {}
                }
                let _ = comm;
                Err(crate::kernels_slang::Error::Unsupported {
                    op: "collective.all_reduce",
                })
            }
            Collective::AllGather { x, y, comm } => {
                #[cfg(not(target_arch = "wasm32"))]
                match self.host_comm() {
                    HostCommMode::DryNoOp => return Ok(()),
                    HostCommMode::Live(hc) if hc.has_channel(*comm) => {
                        let src = t(*x);
                        let dst = t(*y);
                        let send = self.read_tensor_bytes("collective.all_gather", src)?;
                        let mut gathered = vec![0u8; tensor_bytes(dst)?];
                        hc.all_gather_bytes(*comm, &send, &mut gathered)
                            .map_err(|e| backend_err("collective.all_gather", e))?;
                        let rows = src.rows as usize;
                        let world = if !send.is_empty() {
                            gathered.len() / send.len()
                        } else {
                            1
                        };
                        if rows > 1 && world > 1 {
                            let row_bytes = send.len() / rows;
                            let mut transposed = vec![0u8; gathered.len()];
                            for r in 0..rows {
                                for w in 0..world {
                                    let s = w * send.len() + r * row_bytes;
                                    let d = (r * world + w) * row_bytes;
                                    transposed[d..d + row_bytes]
                                        .copy_from_slice(&gathered[s..s + row_bytes]);
                                }
                            }
                            return self.write_tensor_bytes(
                                "collective.all_gather",
                                dst,
                                &transposed,
                            );
                        }
                        return self.write_tensor_bytes("collective.all_gather", dst, &gathered);
                    }
                    _ => {}
                }
                let _ = (x, y, comm);
                Err(crate::kernels_slang::Error::Unsupported {
                    op: "collective.all_gather",
                })
            }
            Collective::ReduceScatter { x, y, comm } => {
                #[cfg(not(target_arch = "wasm32"))]
                match self.host_comm() {
                    HostCommMode::DryNoOp => return Ok(()),
                    HostCommMode::Live(hc) if hc.has_channel(*comm) => {
                        let src = t(*x);
                        let dst = t(*y);
                        let send_raw = self.read_tensor_bytes("collective.reduce_scatter", src)?;
                        let send_f32 = comm::decode_bytes_to_f32(src.dtype, &send_raw)
                            .map_err(|e| backend_err("collective.reduce_scatter", e))?;
                        let recv_elems = (dst.rows as usize).saturating_mul(dst.width as usize);
                        let mut recv_f32 = vec![0.0f32; recv_elems];
                        hc.reduce_scatter_f32(*comm, comm::ReduceOp::Sum, &send_f32, &mut recv_f32)
                            .map_err(|e| backend_err("collective.reduce_scatter", e))?;
                        let mut recv_raw = vec![0u8; tensor_bytes(dst)?];
                        comm::encode_f32_to_bytes(dst.dtype, &recv_f32, &mut recv_raw)
                            .map_err(|e| backend_err("collective.reduce_scatter", e))?;
                        return self.write_tensor_bytes(
                            "collective.reduce_scatter",
                            dst,
                            &recv_raw,
                        );
                    }
                    _ => {}
                }
                let _ = (x, y, comm);
                Err(crate::kernels_slang::Error::Unsupported {
                    op: "collective.reduce_scatter",
                })
            }
            Collective::Send { x, comm, tag, .. } => {
                let is_cap = capture_row(self.values(), *x);
                if is_cap && self.scored().rows() == 0 {
                    return Ok(());
                }
                #[cfg(not(target_arch = "wasm32"))]
                match self.host_comm() {
                    HostCommMode::DryNoOp => return Ok(()),
                    HostCommMode::Live(hc) => {
                        let mut tensor = t(*x);
                        if is_cap {
                            tensor.rows = self.scored().rows();
                        }
                        let raw = self.read_tensor_bytes("collective.send", tensor)?;
                        return hc
                            .send_bytes(*comm, *tag, &raw)
                            .map_err(|e| backend_err("collective.send", e));
                    }
                    HostCommMode::Disabled => {}
                }
                if is_cap {
                    return Ok(());
                }
                let _ = (x, comm, tag);
                Err(crate::kernels_slang::Error::Unsupported {
                    op: "collective.send",
                })
            }
            Collective::Recv { y, comm, tag, .. } => {
                let is_cap = capture_row(self.values(), *y);
                if is_cap && self.scored().rows() == 0 {
                    return Ok(());
                }
                #[cfg(not(target_arch = "wasm32"))]
                match self.host_comm() {
                    HostCommMode::DryNoOp => return Ok(()),
                    HostCommMode::Live(hc) => {
                        let mut tensor = t(*y);
                        if is_cap {
                            tensor.rows = self.scored().rows();
                        }
                        let raw = hc
                            .recv_bytes(*comm, *tag)
                            .map_err(|e| backend_err("collective.recv", e))?;
                        return self.write_tensor_bytes("collective.recv", tensor, &raw);
                    }
                    HostCommMode::Disabled => {}
                }
                if is_cap {
                    return Ok(());
                }
                let _ = (y, comm, tag);
                Err(crate::kernels_slang::Error::Unsupported {
                    op: "collective.recv",
                })
            }
            Collective::Dispatch { .. } => Err(crate::kernels_slang::Error::Unsupported {
                op: "collective.dispatch",
            }),
            Collective::Combine { .. } => Err(crate::kernels_slang::Error::Unsupported {
                op: "collective.combine",
            }),
        }
    }
}

/// Whether `id` is a capturing lane's row (`Dim::Capturing`), which no arena
/// value holds.
fn capture_row(values: &[poem_ir::ValueDecl], id: poem_ir::ValueId) -> bool {
    matches!(
        &values[id.0 as usize].ty,
        poem_ir::Ty::Tensor { shape, .. } if shape.first() == Some(&poem_ir::Dim::Capturing)
    )
}
