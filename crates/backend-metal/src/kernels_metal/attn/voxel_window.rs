use dtype::Dtype;

use crate::kernels_metal::encode::{Arg, Ctx, Fire, Grid, refuse, stated, unstamped};
use crate::kernels_metal::error::Error;
use crate::kernels_metal::linear::qmm::symbol;
use crate::kernels_metal::tensor::Tensor;
use crate::kernels_metal::tuning::Tuning;

const OP: &str = "attn.voxel_window";

/// The most scores one launch takes, a voxel's box a head: a launch covers as
/// many rows as that, so none holds the GPU long.
const SCORES_A_LAUNCH: u64 = 1 << 32;

/// The kernel that answers a launch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kernel {
    /// The Metal 4 tensor ops.
    Nax,
    /// The simdgroup matrix unit.
    Simdgroup,
}

/// `[q, k, v]` and `o` are `[voxels, heads · head_dim]`; `grid` its clips and
/// the row of theirs the planes begin at.
#[allow(clippy::too_many_arguments)]
pub fn attention(
    ctx: &Ctx<'_>,
    tuning: &Tuning,
    planes: [Tensor; 3],
    grid: (Tensor, u32),
    window: [u32; 3],
    head_dim: u32,
    sm_scale: f32,
    o: Tensor,
) -> Result<(), Error> {
    let kernel = match tuning.tensor_ops() && head_dim.is_multiple_of(32) {
        true => Kernel::Nax,
        false => Kernel::Simdgroup,
    };
    let read = window.iter().map(|&w| u64::from(w)).product::<u64>();
    let heads = u64::from(planes[0].width / head_dim.max(1));
    let most = SCORES_A_LAUNCH / (read * heads).max(1);
    let most = u32::try_from(most).unwrap_or(u32::MAX);
    fire_kernel(
        ctx,
        (kernel, most),
        planes,
        grid,
        window,
        head_dim,
        sm_scale,
        o,
    )
}

/// [`attention`] by `kernel`, a launch covering `most` rows at most: a tile is
/// its first voxel's row's, so a launch may end at any.
#[allow(clippy::too_many_arguments)]
pub fn fire_kernel(
    ctx: &Ctx<'_>,
    (kernel, most): (Kernel, u32),
    [q, k, v]: [Tensor; 3],
    (grid, base): (Tensor, u32),
    window: [u32; 3],
    head_dim: u32,
    sm_scale: f32,
    o: Tensor,
) -> Result<(), Error> {
    if let Some(t) = [q, k, v, o].iter().find(|t| t.dtype != Dtype::Bf16) {
        return Err(Error::DtypeUnsupported {
            op: OP,
            dtype: t.dtype,
        });
    }
    let clips = crate::kernels_metal::conv::clips_of(OP, grid)?;
    let (rows, width) = (q.rows, q.width);
    if [k, v, o].iter().any(|t| (t.rows, t.width) != (rows, width)) {
        return Err(refuse(
            OP,
            "its query, key, value and answer differ in shape",
        ));
    }
    if head_dim == 0 || head_dim > 160 || !head_dim.is_multiple_of(8) || width % head_dim != 0 {
        return Err(unstamped(
            OP,
            format!(
                "heads of {head_dim} among {width} channels: a head is a whole number of \
                 eights, 160 at most"
            ),
        ));
    }
    if rows == 0 {
        return Ok(());
    }
    let heads = width / head_dim;
    // The heads one threadgroup answers, a simdgroup each.
    let group = [4, 2, 1]
        .into_iter()
        .find(|&n| heads.is_multiple_of(n))
        .unwrap_or(1);
    let (file, entry, point) = match kernel {
        Kernel::Nax => (
            "attn/voxel_window_mpp.metal",
            format!("voxel_window_nax_d{head_dim}"),
            ("PIE_VOXEL_WINDOW_NAX_POINT", head_dim / 16),
        ),
        Kernel::Simdgroup => (
            "attn/voxel_window.metal",
            format!("voxel_window_sg_d{head_dim}"),
            ("PIE_VOXEL_WINDOW_SG_POINT", head_dim / 8),
        ),
    };
    let entry = symbol(&entry);
    let point = symbol(&format!("{}(\"{entry}\",{})", point.0, point.1));
    let [t, h, w] = window.map(|side| stated(OP, side));
    let (t, h, w) = (t?, h?, w?);
    let mut first = 0;
    while first < rows {
        let taken = most.max(1).min(rows - first);
        ctx.fire(
            Fire::at(file, entry)
                .stamp(point)
                .apply(Grid::of([heads * 32, taken, 1], [group * 32, 1, 1])),
            &[
                q.arg(),
                k.arg(),
                v.arg(),
                o.arg_mut(),
                grid.arg(),
                t.arg(),
                h.arg(),
                w.arg(),
                stated(OP, clips)?.arg(),
                stated(OP, rows)?.arg(),
                stated(OP, width)?.arg(),
                stated(OP, base)?.arg(),
                stated(OP, first)?.arg(),
                sm_scale.arg(),
            ],
        )?;
        first += taken;
    }
    Ok(())
}
