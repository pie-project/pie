pub mod abi;

#[cfg(feature = "cuda")]
pub mod cache;
pub(crate) mod ctx;
mod kernel;
#[cfg(feature = "cuda")]
mod launch;

#[cfg(feature = "cuda")]
pub(crate) mod device;
/// Without a device runtime there is no card to ask.
#[cfg(not(feature = "cuda"))]
pub(crate) mod device {
    pub(crate) fn compute_capability_major() -> Option<u32> {
        None
    }

    /// No slab is ever taken: a walk sizes nothing.
    pub(crate) fn sizing_reset() {}

    pub(crate) fn sizing_take() -> crate::kernels_cuda::sizing::Footprint {
        crate::kernels_cuda::sizing::Footprint::default()
    }
}
#[cfg(all(test, feature = "cuda"))]
mod launches;
#[cfg(feature = "cuda")]
pub mod nvrtc;
mod root;
pub(crate) use root::FLOAT_CONTRACT;

pub use abi::{Arg, ArgValue};
pub use ctx::{Ctx, Fire, Launch, Pad, SlabKey, Slabs};
pub(crate) use kernel::generated;
pub use kernel::{Kernel, kernel, load_batch};
pub use root::{Features, Root, Toolchain, specific_of};

/// Binds the current device's primary context to this thread, once a
/// thread: the context already current, or else the device's primary one
/// retained and made current through the driver, no call that waits on the
/// device (or on a peer spinning in an expert-parallel barrier that waits
/// on this thread's launches) or that a capture open on this thread
/// refuses. A kernel's first resolution on a thread does it otherwise.
#[cfg(feature = "cuda")]
pub fn bind_context() -> Result<(), crate::kernels_cuda::Error> {
    cache::bind_context().map_err(|fault| crate::kernels_cuda::Error::Backend {
        op: "jit.bind_context",
        detail: fault.to_string(),
    })
}

use crate::kernels_cuda::error::Error;

/// The device's compute capability major, `None` without the device half.
#[must_use]
pub(crate) fn compute_capability_major() -> Option<u32> {
    #[cfg(feature = "cuda")]
    {
        device::compute_capability_major()
    }
    #[cfg(not(feature = "cuda"))]
    {
        None
    }
}

/// The shared memory a block may opt into, `None` without the device half.
#[must_use]
pub(crate) fn max_shared_memory_per_block_optin() -> Option<u32> {
    #[cfg(feature = "cuda")]
    {
        device::max_shared_memory_per_block_optin()
    }
    #[cfg(not(feature = "cuda"))]
    {
        None
    }
}

#[must_use]
pub const fn aligned16(addr: u64) -> bool {
    addr & 15 == 0
}

pub(crate) fn refuse(op: &'static str, detail: impl Into<String>) -> Error {
    Error::Backend {
        op,
        detail: detail.into(),
    }
}

/// Refuses `op` where `what` a program states is not as the kernel reads it.
pub(crate) fn reads<T: PartialEq + std::fmt::Debug>(
    op: &'static str,
    what: &str,
    stated: T,
    want: T,
) -> Result<(), Error> {
    if stated == want {
        return Ok(());
    }
    Err(refuse(
        op,
        format!("{what} is {stated:?}, and this kernel reads {want:?}"),
    ))
}

pub(crate) fn nonzero(op: &'static str, axis: &'static str, v: u32) -> Result<u32, Error> {
    if v == 0 {
        return Err(refuse(op, format!("`{axis}` is zero")));
    }
    Ok(v)
}

pub(crate) fn stated(op: &'static str, v: u32) -> Result<i32, Error> {
    i32::try_from(v).map_err(|_| refuse(op, format!("{v} does not fit the kernel's int")))
}

/// A flat launch of `n` elements, a thread an element: its grid as wide as
/// the grid's x extent lets (2^31 - 1 blocks), so an element count past 32
/// bits launches whole; a kernel launched so takes `n` and indexes it as
/// `i64` (an `i32` count wraps on a fire of 2^31 elements of one plane).
pub(crate) fn flat_wide(op: &'static str, n: u64, block: u32) -> Result<Launch, Error> {
    let blocks = n.div_ceil(u64::from(block.max(1)));
    let blocks = u32::try_from(blocks)
        .ok()
        .filter(|&b| b <= i32::MAX as u32)
        .ok_or_else(|| {
            refuse(
                op,
                format!("{n} elements take more blocks than a grid holds"),
            )
        })?;
    let mut launch = Launch::flat(0, block);
    launch.grid = [blocks, 1, 1];
    Ok(launch)
}

pub(crate) fn count(op: &'static str, axis: &'static str, v: u32) -> Result<i32, Error> {
    stated(op, nonzero(op, axis, v)?)
}

#[cfg(not(feature = "cuda"))]
pub(crate) fn runtimeless(op: &'static str) -> Error {
    Error::Backend {
        op,
        detail: "this build carries no CUDA runtime: enable `cuda`".into(),
    }
}

#[cfg(feature = "cuda")]
#[derive(Clone, Debug)]
pub(crate) enum Fault {
    /// A library that does not load on this machine.
    Absent {
        library: &'static str,
    },
    Device {
        call: &'static str,
        code: i32,
    },
    Compile {
        unit: &'static str,
        log: String,
    },
    /// A take past the slabs laid for its arena: a fire no walk sized.
    Unplaced {
        name: &'static str,
        have: usize,
        need: usize,
    },
}

#[cfg(feature = "cuda")]
impl core::fmt::Display for Fault {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Absent { library } => write!(f, "`{library}` does not load on this machine"),
            Self::Device { call, code } => write!(f, "`{call}` answered {code}"),
            Self::Compile { unit, log } => write!(f, "`{unit}` would not compile: {log}"),
            Self::Unplaced { name, have, need } => write!(
                f,
                "the `{name}` scratch is laid at {have} bytes and this launch needs {need}: \
                 slabs are laid ahead from a size-only walk of the fires they serve, and \
                 none grows, so this fire is one no walk sized"
            ),
        }
    }
}

#[cfg(feature = "cuda")]
impl Fault {
    #[must_use]
    pub(crate) fn at(self, op: &'static str) -> Error {
        let detail = self.to_string();
        match self {
            Self::Unplaced { .. } => Error::Unplaced { op, detail },
            Self::Absent { .. } | Self::Device { .. } | Self::Compile { .. } => {
                Error::Backend { op, detail }
            }
        }
    }
}

#[cfg(all(test, feature = "cuda"))]
mod tests {
    use super::Fault;

    #[test]
    fn unplaced_fault_preserves_is_unplaced_flag() {
        let err = Fault::Unplaced {
            name: "attn.mla.expand",
            have: 0,
            need: 1 << 30,
        }
        .at("attn.mla_expand");
        assert!(err.is_unplaced());
        let dev = Fault::Device {
            call: "cudaLaunchKernel",
            code: 2,
        }
        .at("attn.mla_expand");
        assert!(!dev.is_unplaced());
    }
}

macro_rules! dtype_dispatch {
    ($op:expr, $dtype:expr, { $($stamped:ident => $arm:expr),+ $(,)? }) => {
        match $dtype {
            $(::dtype::Dtype::$stamped => $arm,)+
            other => {
                return Err(crate::kernels_cuda::error::Error::DtypeUnsupported {
                    op: $op,
                    dtype: other,
                });
            }
        }
    };
}

pub(crate) use dtype_dispatch;

/// The unsigned type a kernel that only moves elements moves `dtype`'s as,
/// and its bytes: an element's bits, whatever they mean, so one kernel
/// copies every whole element exactly. A packed element (under a byte, or a
/// block's) is refused by name.
pub(crate) fn moved(op: &'static str, dtype: dtype::Dtype) -> Result<(&'static str, u32), Error> {
    match dtype.elem().map(|_| dtype.bits()) {
        Some(8) => Ok(("::pie::u8", 1)),
        Some(16) => Ok(("::pie::u16", 2)),
        Some(32) => Ok(("::pie::u32", 4)),
        Some(64) => Ok(("::pie::u64", 8)),
        _ => Err(Error::DtypeUnsupported { op, dtype }),
    }
}
