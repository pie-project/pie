use crate::kernels_metal::error::Error;

use crate::kernels_metal::encode::Ctx;
use crate::kernels_metal::tensor::Tensor;

pub fn all_reduce(_ctx: &Ctx<'_>, _buf: Tensor) -> Result<(), Error> {
    Err(Error::Unsupported {
        op: "collective.all_reduce",
    })
}

pub fn all_gather(_ctx: &Ctx<'_>, _x: Tensor, _y: Tensor) -> Result<(), Error> {
    Err(Error::Unsupported {
        op: "collective.all_gather",
    })
}

pub fn reduce_scatter(_ctx: &Ctx<'_>, _x: Tensor, _y: Tensor) -> Result<(), Error> {
    Err(Error::Unsupported {
        op: "collective.reduce_scatter",
    })
}
