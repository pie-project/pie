use crate::kernels_cuda::error::Error;
use crate::kernels_cuda::jit::Ctx;
use crate::kernels_cuda::tensor::{KvPool, Tensor};

pub fn append(
    _ctx: &Ctx,
    _rows: Tensor,
    _pool: &KvPool,
    _write_page: Tensor,
    _write_offset: Tensor,
) -> Result<(), Error> {
    Err(Error::Unsupported {
        op: "attn.kv_append",
    })
}

pub fn store_entries(
    _ctx: &Ctx,
    _entries: Tensor,
    _boundary_pos: Tensor,
    _boundary_req: Tensor,
    _pool: &KvPool,
) -> Result<(), Error> {
    Err(Error::Unsupported {
        op: "attn.pool_kv_append",
    })
}
