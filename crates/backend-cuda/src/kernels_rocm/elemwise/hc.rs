use crate::kernels_cuda::error::Error;
use crate::kernels_cuda::jit::{
    Arg, Ctx, Fire, Launch, dtype_dispatch, kernel, nonzero, refuse, stated,
};
use crate::kernels_cuda::tensor::Tensor;

const FILE: &str = "elemwise/hc.hip";

pub const MAX_HC_MULT: u32 = 8;

/// The stream kernels' threads a block. A thread takes 8 columns, so a
/// 4096-wide stream row is four blocks.
const CHUNK_BLOCK: u32 = 128;

/// Whether a kernel over `hidden`-wide 2-byte rows moves 16-byte packs:
/// every row starts 16-byte aligned when the width is a multiple of 8 and
/// every plane does.
fn packs(hidden: u32, planes: &[&Tensor]) -> &'static str {
    if hidden.is_multiple_of(8) && planes.iter().all(|t| t.ptr.is_multiple_of(16)) {
        "::pie::true_type::value"
    } else {
        "::pie::false_type::value"
    }
}

/// A stream kernel's launch: block (n, lead + c) over chunk c of row n,
/// after `lead` blocks a row that do something else.
fn per_chunk(op: &'static str, rows: u32, hidden: u32, lead: u32) -> Result<Launch, Error> {
    nonzero(op, "rows", rows)?;
    nonzero(op, "the hidden width", hidden)?;
    Ok(Launch::grid(
        [rows, lead + hidden.div_ceil(8 * CHUNK_BLOCK), 1],
        [CHUNK_BLOCK, 1, 1],
    ))
}

fn stream_fan(op: &'static str, wide: u32, hidden: u32) -> Result<u32, Error> {
    nonzero(op, "the hidden width", hidden)?;
    if wide == 0 || !wide.is_multiple_of(hidden) {
        return Err(refuse(
            op,
            format!(
                "the {wide}-wide row is not a whole number of {hidden}-wide \
                 hyper-connection streams"
            ),
        ));
    }
    let fan = wide / hidden;
    if fan > MAX_HC_MULT {
        return Err(refuse(
            op,
            format!(
                "the stream count is {fan}, above the {MAX_HC_MULT} the mixers unroll into \
                 register and shared arrays"
            ),
        ));
    }
    Ok(fan)
}

pub fn expand(ctx: &Ctx, x: Tensor, streams: u32, y: &mut Tensor) -> Result<(), Error> {
    const OP: &str = "elemwise.hc_expand";
    let t = dtype_dispatch!(OP, x.dtype, { Bf16 => "::pie::bf16", F16 => "::pie::f16" });
    debug_assert_eq!(y.rows, x.rows, "the expansion lands one wide row per row");
    let fan = stream_fan(OP, y.width, x.width)?;
    debug_assert_eq!(
        fan, streams,
        "the row's stream fan is the count the statement states"
    );
    let vec = packs(x.width, &[&x, y]);
    ctx.fire(
        OP,
        Fire::at(kernel(
            FILE,
            &format!("::pie::elemwise::hc_expand<{t}, {fan}, {CHUNK_BLOCK}, {vec}>"),
        ))
        .apply(per_chunk(OP, x.rows, x.width, 0)?),
        &[x.arg(), y.arg(), stated(OP, x.width)?.arg(), ctx.stage()],
    )
}
