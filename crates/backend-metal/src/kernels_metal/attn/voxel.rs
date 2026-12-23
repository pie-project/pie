use dtype::Dtype;

use crate::kernels_metal::encode::{Arg, Ctx, Fire, Grid, refuse, stated};
use crate::kernels_metal::error::Error;
use crate::kernels_metal::tensor::Tensor;
use crate::kernels_metal::tuning::Tuning;

const FILE: &str = "attn/voxel.metal";

const OP: &str = "attn.voxel";

const THREADS: u32 = 128;

fn stamp(channels: u32) -> Result<&'static str, Error> {
    match channels {
        1..=256 => Ok("256"),
        257..=512 => Ok("512"),
        513..=1024 => Ok("1024"),
        other => Err(refuse(
            OP,
            format!(
                "no point is stamped for a {other}-wide head; this plane holds 256, 512 \
                 and 1024, which is every VAE mid block under study"
            ),
        )),
    }
}

/// `base`: the rectangles' row 0 in `grid`'s fire-wide rows.
#[allow(clippy::too_many_arguments)]
pub fn attention(
    ctx: &Ctx<'_>,
    tuning: &Tuning,
    q: Tensor,
    k: Tensor,
    v: Tensor,
    grid: Tensor,
    segment: poem_ir::VoxelSegment,
    sm_scale: f32,
    y: Tensor,
    base: u32,
) -> Result<(), Error> {
    for t in [q, k, v, y] {
        if t.dtype != Dtype::Bf16 {
            return Err(Error::DtypeUnsupported {
                op: OP,
                dtype: t.dtype,
            });
        }
    }
    let clips = crate::kernels_metal::conv::clips_of(OP, grid)?;
    let channels = q.width;
    if k.width != channels || v.width != channels || y.width != channels {
        return Err(refuse(
            OP,
            format!(
                "the query is {channels} wide and the key/value/answer are {}/{}/{}; a \
                 VAE's head is the whole channel row",
                k.width, v.width, y.width
            ),
        ));
    }
    if y.rows != q.rows {
        return Err(refuse(
            OP,
            format!("the query has {} rows and the answer {}", q.rows, y.rows),
        ));
    }
    let Some(frames) = segment.code() else {
        return Err(refuse(
            OP,
            "a segment of zero frames names no block; `Clip` is what one block per \
             clip is spelled",
        ));
    };
    if q.rows == 0 {
        return Ok(());
    }
    if let Some(split) = super::ragged::nax_split(tuning, channels) {
        let symbol = crate::kernels_metal::linear::qmm::symbol;
        let entry = symbol(&format!("voxel_nax_c{channels}"));
        let point = symbol(&format!(
            "PIE_VOXEL_NAX_POINT(\"{entry}\",{channels},{split})"
        ));
        let threads = 32 * split;
        let tiles = q.rows.div_ceil(super::ragged::NAX_ROWS);
        return ctx.fire(
            Fire::at(super::ragged::NAX_FILE, entry)
                .stamp(point)
                .apply(Grid::of([tiles * threads, 1, 1], [threads, 1, 1])),
            &[
                q.arg(),
                k.arg(),
                v.arg(),
                y.arg_mut(),
                grid.arg(),
                q.rows.arg(),
                clips.arg(),
                frames.arg(),
                sm_scale.arg(),
                stated(OP, base)?.arg(),
            ],
        );
    }
    let width = stamp(channels)?;
    let entry = match width {
        "256" => "voxel_attention_bfloat16_c_256",
        "512" => "voxel_attention_bfloat16_c_512",
        _ => "voxel_attention_bfloat16_c_1024",
    };
    ctx.fire(
        Fire::at(FILE, entry).apply(Grid::of([q.rows * THREADS, 1, 1], [THREADS, 1, 1])),
        &[
            q.arg(),
            k.arg(),
            v.arg(),
            y.arg_mut(),
            grid.arg(),
            channels.arg(),
            clips.arg(),
            frames.arg(),
            sm_scale.arg(),
            stated(OP, base)?.arg(),
        ],
    )
}
