#![allow(unsafe_code)]
use crate::kernels_cuda::error::Error;

use crate::kernels_cuda::jit::{Ctx, refuse};
use crate::kernels_cuda::tensor::Tensor;

/// Bytes of one `vllm::Signal`, rounded up to what a rank allocates.
pub const SIGNAL_BYTES: u64 = 4096;

/// A rank's view of a group whose ranks map one another's memory; its
/// collectives read the peers' stages directly instead of going through NCCL.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Peers {
    pub rank: u32,
    pub world: u32,
    pub stage: u64,
    pub stage_bytes: u64,
    pub signal: u64,
    /// `vllm::RankData`: every rank's stage, in rank order.
    pub stages: u64,
    /// `vllm::RankSignals`: every rank's signal block, in rank order.
    pub signals: u64,
}

impl Peers {
    /// No peer kernels on ROCm: the handshake refuses, and NCCL carries the
    /// group's messages.
    pub fn answer(&self, _ctx: &Ctx, _status: u64) -> Result<(), Error> {
        Err(Error::Unsupported {
            op: "collective.peers_answer",
        })
    }
}

pub fn all_reduce(ctx: &Ctx, buf: &mut Tensor) -> Result<(), Error> {
    const OP: &str = "collective.all_reduce";
    let comm = ctx.comm(OP)?;

    #[cfg(feature = "rocm")]
    {
        let nccl = rccl(OP)?;
        let dtype = wire_dtype(OP, buf.dtype)?;
        let Some((send, count)) = message(*buf) else {
            return Ok(());
        };
        // SAFETY: `comm` and `ctx.stream()` are the live communicator and
        // stream `Ctx::with_comm` and `Ctx::on` promise; `send` is `buf`'s own
        // device storage, `count` elements, reduced in place.
        let code = unsafe {
            if crate::kernels_cuda::sizing::active() {
                // A size-only walk (`crate::kernels_cuda::sizing`) runs no collective.
                sys::NCCL_SUCCESS
            } else {
                (nccl.ncclAllReduce)(
                    send,
                    send.cast_mut(),
                    count,
                    dtype,
                    sys::NCCL_SUM,
                    comm,
                    ctx.stream(),
                )
            }
        };
        answered(OP, "ncclAllReduce", code)
    }
    #[cfg(not(feature = "rocm"))]
    {
        let _ = (comm, buf);
        Err(crate::kernels_cuda::jit::runtimeless(OP))
    }
}

pub fn all_gather(ctx: &Ctx, x: Tensor, y: &mut Tensor) -> Result<(), Error> {
    const OP: &str = "collective.all_gather";
    let comm = ctx.comm(OP)?;
    debug_assert_eq!(x.dtype, y.dtype, "a gather does not change the dtype");
    debug_assert!(
        x.elements() > 0 && y.elements().is_multiple_of(x.elements()),
        "the gathered rectangle is a whole number of shards"
    );

    #[cfg(feature = "rocm")]
    {
        let nccl = rccl(OP)?;
        let dtype = wire_dtype(OP, x.dtype)?;
        let Some((send, count)) = message(x) else {
            return Ok(());
        };

        if x.rows <= 1 {
            // SAFETY: `send` is `count` elements of `x`, and `y` holds one such
            // shard per rank (its elements are a whole multiple of `x`'s);
            // `comm` and the stream are live per `Ctx::with_comm` and
            // `Ctx::on`.
            let code = unsafe {
                if crate::kernels_cuda::sizing::active() {
                    // A size-only walk (`crate::kernels_cuda::sizing`) runs no collective.
                    sys::NCCL_SUCCESS
                } else {
                    (nccl.ncclAllGather)(
                        send,
                        y.ptr as usize as *mut core::ffi::c_void,
                        count,
                        dtype,
                        comm,
                        ctx.stream(),
                    )
                }
            };
            return answered(OP, "ncclAllGather", code);
        }

        let world = u32::try_from(y.elements() / x.elements()).map_err(|_| {
            refuse(
                OP,
                "the gathered rectangle is more shards than a u32 counts",
            )
        })?;
        let bytes = usize::try_from(y.elements().saturating_mul(y.dtype.bytes_ceil()))
            .map_err(|_| refuse(OP, "the gathered rectangle does not fit this address space"))?;
        let stage = ctx.scratch(OP, "all_gather_stage", bytes)?;
        // SAFETY: `stage` is a slab of `bytes`, the whole gathered rectangle;
        // `send`, `comm` and the stream as in the one-row case.
        let code = unsafe {
            if crate::kernels_cuda::sizing::active() {
                // A size-only walk (`crate::kernels_cuda::sizing`) runs no collective.
                sys::NCCL_SUCCESS
            } else {
                (nccl.ncclAllGather)(send, stage, count, dtype, comm, ctx.stream())
            }
        };
        answered(OP, "ncclAllGather", code)?;
        crate::kernels_cuda::gather::rows::gather_width_concat(
            ctx,
            stage as usize as u64,
            y,
            x.width,
            world,
        )
    }
    #[cfg(not(feature = "rocm"))]
    {
        let _ = comm;
        Err(crate::kernels_cuda::jit::runtimeless(OP))
    }
}

/// Runs `body`'s collectives as one NCCL group, so several small gathers on
/// the same communicator and stream go out as one launch instead of one each.
pub fn grouped<R>(op: &'static str, body: impl FnOnce() -> Result<R, Error>) -> Result<R, Error> {
    #[cfg(feature = "rocm")]
    {
        let nccl = rccl(op)?;
        // SAFETY: `ncclGroupStart` takes no arguments; it opens a group on this
        // thread.
        answered(op, "ncclGroupStart", unsafe {
            if crate::kernels_cuda::sizing::active() {
                // A size-only walk (`crate::kernels_cuda::sizing`) runs no collective.
                sys::NCCL_SUCCESS
            } else {
                (nccl.ncclGroupStart)()
            }
        })?;
        let ran = body();
        // SAFETY: closes the group opened above, on the same thread, whatever
        // `body` answered.
        let ended = answered(op, "ncclGroupEnd", unsafe {
            if crate::kernels_cuda::sizing::active() {
                // A size-only walk (`crate::kernels_cuda::sizing`) runs no collective.
                sys::NCCL_SUCCESS
            } else {
                (nccl.ncclGroupEnd)()
            }
        });
        let out = ran?;
        ended?;
        Ok(out)
    }
    #[cfg(not(feature = "rocm"))]
    {
        let _ = op;
        body()
    }
}

pub fn reduce_scatter(ctx: &Ctx, x: Tensor, y: &mut Tensor) -> Result<(), Error> {
    const OP: &str = "collective.reduce_scatter";
    let comm = ctx.comm(OP)?;
    if x.rows > 1 {
        return Err(refuse(
            OP,
            format!(
                "this scatter keeps each rank its columns of every row (the IR shapes it \
                 `[rows, width / world]`) and ncclReduceScatter hands each rank a \
                 contiguous block of the flat buffer; the two are the same layout only at \
                 one row, and this fire brought {}. Scattering wider wants a permute before \
                 the collective, which is not built.",
                x.rows,
            ),
        ));
    }
    debug_assert_eq!(x.dtype, y.dtype, "a reduction does not change the dtype");
    debug_assert!(
        y.elements() > 0 && x.elements().is_multiple_of(y.elements()),
        "the reduced rectangle is a whole number of shards"
    );

    #[cfg(feature = "rocm")]
    {
        let nccl = rccl(OP)?;
        let dtype = wire_dtype(OP, x.dtype)?;
        let Some((recv, count)) = message(*y) else {
            return Ok(());
        };
        // SAFETY: `x` is the whole one-row input and `recv` is `count` elements
        // of `y`, this rank's shard; `comm` and the stream are live per
        // `Ctx::with_comm` and `Ctx::on`.
        let code = unsafe {
            if crate::kernels_cuda::sizing::active() {
                // A size-only walk (`crate::kernels_cuda::sizing`) runs no collective.
                sys::NCCL_SUCCESS
            } else {
                (nccl.ncclReduceScatter)(
                    x.ptr as usize as *const core::ffi::c_void,
                    recv.cast_mut(),
                    count,
                    dtype,
                    sys::NCCL_SUM,
                    comm,
                    ctx.stream(),
                )
            }
        };
        answered(OP, "ncclReduceScatter", code)
    }
    #[cfg(not(feature = "rocm"))]
    {
        let _ = comm;
        Err(crate::kernels_cuda::jit::runtimeless(OP))
    }
}

#[cfg(feature = "rocm")]
use crate::kernels_cuda::hip::sys;

#[cfg(feature = "rocm")]
pub(crate) fn rccl(op: &'static str) -> Result<&'static sys::Rccl, Error> {
    sys::rccl().map_err(|detail| refuse(op, detail))
}

#[cfg(feature = "rocm")]
fn wire_dtype(op: &'static str, dtype: dtype::Dtype) -> Result<sys::NcclDataType, Error> {
    Ok(crate::kernels_cuda::jit::dtype_dispatch!(op, dtype, {
        Bf16 => sys::NCCL_BFLOAT16,
        F16 => sys::NCCL_FLOAT16,
        F32 => sys::NCCL_FLOAT32,
    }))
}

#[cfg(feature = "rocm")]
fn message(t: Tensor) -> Option<(*const core::ffi::c_void, usize)> {
    let count = usize::try_from(t.elements()).ok()?;
    (count > 0).then_some((t.ptr as usize as *const core::ffi::c_void, count))
}

#[cfg(feature = "rocm")]
pub(crate) fn answered(
    op: &'static str,
    call: &'static str,
    code: sys::NcclResult,
) -> Result<(), Error> {
    if code == sys::NCCL_SUCCESS {
        return Ok(());
    }
    Err(crate::kernels_cuda::jit::Fault::Device { call, code }.at(op))
}

// Expert-parallel dispatch and combine: kernels-cuda's interface, which
// this backend does not carry yet. Every call refuses by name.

/// `kernels_cuda::collective::EP_MAX_RANKS`.
pub const EP_MAX_RANKS: u32 = 8;

/// `kernels_cuda::collective::EP_SIGNAL_BYTES`.
pub const EP_SIGNAL_BYTES: u64 = 4096;

/// `kernels_cuda::collective::ep_scratch_bytes`.
#[must_use]
pub const fn ep_scratch_bytes(tokens: u32, world: u32) -> u64 {
    EP_MAX_RANKS as u64 * 4 + tokens as u64 * world as u64 * 4
}

/// `kernels_cuda::collective::Ep`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Ep {
    pub rank: u32,
    pub world: u32,
    pub signals: [u64; EP_MAX_RANKS as usize],
    pub scratch: u64,
    pub scratch_tokens: u32,
}

/// `kernels_cuda::collective::Placement`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Placement {
    pub table: u64,
    pub stride: u32,
    pub experts: u32,
    pub slots: u32,
    pub loads: u64,
}

/// `kernels_cuda::collective::Landing`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Landing {
    pub rows: Tensor,
    pub local: Tensor,
    pub row_weights: Option<Tensor>,
    pub origin: Tensor,
}

/// `kernels_cuda::collective::Tokens`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Tokens {
    pub x: Tensor,
    pub routes: Tensor,
    pub weights: Option<Tensor>,
    pub step: u32,
}

pub fn load_ep() -> Result<(), Error> {
    Err(Error::Unsupported {
        op: "collective.load_ep",
    })
}

pub fn dispatch(
    _: &Ctx,
    _: &Ep,
    _: Placement,
    _: Tokens,
    _: &[Landing],
    _: &mut Tensor,
) -> Result<(), Error> {
    Err(Error::Unsupported {
        op: "collective.dispatch",
    })
}

pub fn combine(_: &Ctx, _: &Ep, _: &Landing, _: Tensor, _: &[Tensor]) -> Result<(), Error> {
    Err(Error::Unsupported {
        op: "collective.combine",
    })
}
