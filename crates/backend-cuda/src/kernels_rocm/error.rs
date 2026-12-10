use core::fmt;

use dtype::Dtype;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    Unsupported { op: &'static str },

    DtypeUnsupported { op: &'static str, dtype: Dtype },

    Backend { op: &'static str, detail: String },
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Unsupported { op } => write!(f, "this backend has no `{op}`"),
            Self::DtypeUnsupported { op, dtype } => {
                write!(f, "`{op}` has no {dtype:?} kernel")
            }
            Self::Backend { op, detail } => write!(f, "`{op}` would not enqueue: {detail}"),
        }
    }
}

impl std::error::Error for Error {}

/// Ops whose HIP kernels are not written: each refuses as `Unsupported`.
macro_rules! unsupported {
    ($( $(#[$m:meta])* $name:ident = $op:literal ($($arg:ident: $ty:ty),*); )*) => {$(
        $(#[$m])*
        pub fn $name(_ctx: &crate::kernels_cuda::Ctx, $($arg: $ty),*) -> Result<(), crate::kernels_cuda::Error> {
            let _ = ($($arg,)*);
            Err(crate::kernels_cuda::Error::Unsupported { op: $op })
        }
    )*};
}
pub(crate) use unsupported;

#[cfg(feature = "rocm")]
impl From<crate::kernels_cuda::hip::blas::Refused> for Error {
    fn from(why: crate::kernels_cuda::hip::blas::Refused) -> Self {
        Self::Backend {
            op: why.call,
            detail: why.to_string(),
        }
    }
}
