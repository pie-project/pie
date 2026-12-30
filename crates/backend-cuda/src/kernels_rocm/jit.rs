pub mod abi;

#[cfg(feature = "rocm")]
pub mod cache;
pub(crate) mod ctx;
mod kernel;
#[cfg(feature = "rocm")]
mod launch;

#[cfg(feature = "rocm")]
pub(crate) mod device;
/// Without the HIP half there is no slab to take: a walk sizes nothing.
#[cfg(not(feature = "rocm"))]
pub(crate) mod device {
    pub(crate) fn sizing_reset() {}

    pub(crate) fn sizing_take() -> crate::kernels_cuda::sizing::Footprint {
        crate::kernels_cuda::sizing::Footprint::default()
    }
}
#[cfg(feature = "rocm")]
pub mod hiprtc;
pub(crate) mod root;

pub use abi::{Arg, ArgValue};
pub use ctx::{Ctx, Fire, Launch, Pad, SlabKey, Slabs};
pub(crate) use kernel::generated;
pub use kernel::{Kernel, kernel};
pub use root::Root;

use crate::kernels_cuda::error::Error;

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

pub(crate) fn count(op: &'static str, axis: &'static str, v: u32) -> Result<i32, Error> {
    stated(op, nonzero(op, axis, v)?)
}

#[cfg(not(feature = "rocm"))]
pub(crate) fn runtimeless(op: &'static str) -> Error {
    Error::Backend {
        op,
        detail: "this build carries no CUDA runtime: enable `cuda`".into(),
    }
}

#[cfg(feature = "rocm")]
#[derive(Clone, Debug)]
pub(crate) enum Fault {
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

#[cfg(feature = "rocm")]
impl core::fmt::Display for Fault {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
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

#[cfg(feature = "rocm")]
impl Fault {
    #[must_use]
    pub(crate) fn at(self, op: &'static str) -> Error {
        Error::Backend {
            op,
            detail: self.to_string(),
        }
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
