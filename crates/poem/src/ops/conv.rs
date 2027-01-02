use super::*;
use poem_ir::{Conv, GridRule, PadMode, ParamLayout, RowAxis, Tiling};

fn grid_ty() -> Ty {
    Ty::Tensor {
        shape: vec![Dim::Clips, Dim::Const(4)],
        dtype: Dtype::I32,
    }
}

pub(super) fn expect_grid(what: &str, grid: &Value) {
    assert!(
        grid.rows() == Dim::Clips && grid.width() == 4 && grid.dtype() == Dtype::I32,
        "{what} must be a `[Clips, 4]` i32 grid table, not {:?}",
        grid.ty()
    );
}

pub(super) fn expect_voxels(what: &str, x: &Value) {
    assert!(
        x.rows().axis() == Some(RowAxis::Voxels),
        "{what} must live on the voxel axis, not {:?}",
        x.rows()
    );
}

/// `rows` scaled by `num / den`, the product reduced before it is held: a
/// stem's share times a deep stage's windows' outgrows a `u32` unreduced.
fn scaled(rows: Dim, (num, den): (u32, u32)) -> Dim {
    let (n, d) = rows
        .voxel_scale()
        .unwrap_or_else(|| panic!("{rows:?} is not a voxel row count"));
    let (n, d) = (u64::from(n) * u64::from(num), u64::from(d) * u64::from(den));
    let (mut a, mut b) = (n, d);
    while b != 0 {
        (a, b) = (b, a % b);
    }
    let held = |v: u64| {
        u32::try_from(v / a)
            .unwrap_or_else(|_| panic!("a voxel scale of {n}/{d} outgrows its reduction"))
    };
    Dim::voxels_scaled(held(n), held(d))
}

fn volume(r: [u32; 3]) -> u32 {
    r[0] * r[1] * r[2]
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ConvShape {
    pub k: [u32; 3],
    pub stride: [u32; 3],
    pub pad: [u32; 3],
    pub pad_back: [u32; 3],
    pub causal_t: bool,
    pub pad_mode: [PadMode; 3],
    pub dilation: [u32; 3],
    pub depthwise: bool,
}

impl ConvShape {
    #[must_use]
    pub const fn conv2d(k: [u32; 2], stride: [u32; 2], pad: [u32; 2]) -> ConvShape {
        ConvShape {
            k: [1, k[0], k[1]],
            stride: [1, stride[0], stride[1]],
            pad: [0, pad[0], pad[1]],
            pad_back: [0, pad[0], pad[1]],
            causal_t: false,
            pad_mode: [PadMode::Zero; 3],
            dilation: [1, 1, 1],
            depthwise: false,
        }
    }

    #[must_use]
    pub const fn conv3d(k: [u32; 3], stride: [u32; 3], pad: [u32; 3]) -> ConvShape {
        ConvShape {
            k,
            stride,
            pad,
            pad_back: pad,
            causal_t: false,
            pad_mode: [PadMode::Zero; 3],
            dilation: [1, 1, 1],
            depthwise: false,
        }
    }

    #[must_use]
    pub const fn pad_back(mut self, back: [u32; 3]) -> ConvShape {
        self.pad_back = back;
        self
    }

    #[must_use]
    pub const fn same3() -> ConvShape {
        ConvShape::conv3d([3, 3, 3], [1, 1, 1], [1, 1, 1])
    }

    /// The taps spaced `dilation` apart; a causal conv's front pad follows.
    #[must_use]
    pub const fn dilated(mut self, dilation: [u32; 3]) -> ConvShape {
        self.dilation = dilation;
        if self.causal_t {
            self.pad[0] = (self.k[0] - 1) * dilation[0];
        }
        self
    }

    /// Each channel convolved alone.
    #[must_use]
    pub const fn depthwise(mut self) -> ConvShape {
        self.depthwise = true;
        self
    }

    /// The kernel's extent along each axis, its taps spread by `dilation`.
    #[must_use]
    pub const fn spread(&self) -> [u32; 3] {
        [
            (self.k[0] - 1) * self.dilation[0] + 1,
            (self.k[1] - 1) * self.dilation[1] + 1,
            (self.k[2] - 1) * self.dilation[2] + 1,
        ]
    }

    #[must_use]
    pub const fn causal(mut self, time_pad: PadMode) -> ConvShape {
        self.causal_t = true;
        self.pad[0] = (self.k[0] - 1) * self.dilation[0];
        self.pad_back[0] = 0;
        self.pad_mode[0] = time_pad;
        self
    }

    /// Time reads `mode` past both its edges, as `pad` and `pad_back` state.
    #[must_use]
    pub const fn time_pad(mut self, mode: PadMode) -> ConvShape {
        self.pad_mode[0] = mode;
        self
    }

    /// Height and width read `mode` past their edges.
    #[must_use]
    pub const fn space_pad(mut self, mode: PadMode) -> ConvShape {
        self.pad_mode[1] = mode;
        self.pad_mode[2] = mode;
        self
    }

    /// Causal along time with an explicit front pad (e.g. `k - stride` for
    /// strided SEANet/Mimi downsampling convs), keeping `causal_t = true` so
    /// cross-fire frame caches remain active.
    #[must_use]
    pub const fn causal_pad(mut self, front: u32, time_pad: PadMode) -> ConvShape {
        self.causal_t = true;
        self.pad[0] = front;
        self.pad_back[0] = 0;
        self.pad_mode[0] = time_pad;
        self
    }

    #[must_use]
    pub const fn taps(&self) -> u32 {
        self.k[0] * self.k[1] * self.k[2]
    }

    #[must_use]
    pub const fn rule(&self) -> GridRule {
        GridRule::Conv {
            k: self.spread(),
            stride: self.stride,
            pad: self.pad,
            pad_back: self.pad_back,
            causal_t: self.causal_t,
        }
    }
}

#[must_use]
pub fn grid(grid: &Value, rule: GridRule) -> Value {
    expect_grid("`conv::grid`'s input", grid);
    let r = grid.rec();
    let y = r.fresh(grid_ty());
    r.push(
        Conv::Grid {
            grid: grid.id(),
            rule,
            y: y.id(),
        },
        &[grid],
    );
    y
}

#[must_use]
pub fn conv3d(
    x: &Value,
    grid: &Value,
    w: &Weight,
    bias: Option<&Weight>,
    conv: ConvShape,
    cache: Option<ValueId>,
) -> (Value, Value) {
    expect_voxels("`conv::conv3d`'s input", x);
    expect_grid("`conv::conv3d`'s grid", grid);
    assert!(
        matches!(x.dtype(), Dtype::Bf16 | Dtype::F16 | Dtype::F32),
        "`conv::conv3d` reads bf16, f16 or f32 rows, not {:?}",
        x.dtype()
    );
    let taps = conv.taps();
    // A convolution reads its weight taps major, `c_in` channels minor (one
    // channel a row for a depthwise one): the order its kernels walk, which a
    // package need not state.
    let c_in = if conv.depthwise { 1 } else { x.width() as u32 };
    assert!(
        !conv.depthwise || w.dim(0) == x.width(),
        "`{}` convolves {} channels each alone and `{}` holds {} rows",
        "conv::conv3d",
        x.width(),
        w.name,
        w.dim(0)
    );
    let laid = ParamLayout::ConvTapsMajor { c_in, taps };
    assert!(
        w.layout == ParamLayout::Natural || w.layout == laid,
        "`{}` is laid {:?}; this convolution reads it {laid:?}",
        w.name,
        w.layout
    );
    let w = &Weight {
        layout: laid,
        ..w.clone()
    };
    assert!(
        w.shape.len() == 2 && w.shape[1] == u64::from(c_in) * u64::from(taps),
        "`{}` is {:?}; `[C_out, {}·{taps}]` is what {} input channels convolve through",
        w.name,
        w.shape,
        c_in,
        c_in
    );
    // An f32 bias adds into the sums before they land; one held at the
    // rows' own width adds after the convolution lands, as torch adds a half
    // model's (the product rounded, then the bias added and rounded again).
    let after = bias.filter(|b| b.dtype != Dtype::F32);
    if let Some(b) = bias {
        assert!(
            b.shape == vec![w.dim(0)] && (b.dtype == Dtype::F32 || b.dtype == x.dtype()),
            "`{}` is {:?} {:?}; a conv bias is `[C_out]` f32 or the rows' {:?}",
            b.name,
            b.shape,
            b.dtype,
            x.dtype()
        );
    }
    let bias = bias.filter(|b| b.dtype == Dtype::F32);
    assert!(
        cache.is_none() || (conv.causal_t && conv.pad[0] > 0),
        "a frame cache is read only under `causal_t` with a front pad"
    );
    let r = x.rec();
    let y_grid = self::grid(grid, conv.rule());
    let y = r.fresh(tensor(
        scaled(x.rows(), conv.rule().row_scale()),
        w.dim(0),
        x.dtype(),
    ));
    r.push(
        Conv::Conv3d {
            x: x.id(),
            grid: grid.id(),
            w: r.weight(w),
            bias: bias.map(|b| r.weight(b)),
            k: conv.k,
            stride: conv.stride,
            pad: conv.pad,
            pad_back: conv.pad_back,
            causal_t: conv.causal_t,
            pad_mode: conv.pad_mode,
            dilation: conv.dilation,
            depthwise: conv.depthwise,
            cache,
            y_grid: y_grid.id(),
            y: y.id(),
        },
        &[x, grid, &y_grid],
    );
    match after {
        Some(b) => (crate::ops::elemwise::add_bias(b, &y), y_grid),
        None => (y, y_grid),
    }
}

#[must_use]
pub fn group_norm(
    x: &Value,
    grid: &Value,
    groups: u32,
    weight: &Weight,
    bias: &Weight,
    eps: f32,
    silu: bool,
) -> Value {
    expect_voxels("`conv::group_norm`'s input", x);
    expect_grid("`conv::group_norm`'s grid", grid);
    assert!(
        groups > 0 && x.width().is_multiple_of(u64::from(groups)),
        "{} channels do not split into {groups} groups",
        x.width()
    );
    for (what, w) in [("weight", weight), ("bias", bias)] {
        assert!(
            w.shape == vec![x.width()] && w.dtype == Dtype::F32,
            "the group norm {what} `{}` is {:?} {:?}; expected [{}] f32",
            w.name,
            w.shape,
            w.dtype,
            x.width()
        );
    }
    let r = x.rec();
    let y = r.fresh(x.ty().clone());
    r.push(
        Conv::GroupNorm {
            x: x.id(),
            grid: grid.id(),
            groups,
            weight: r.weight(weight),
            bias: r.weight(bias),
            eps,
            silu,
            y: y.id(),
        },
        &[x, grid],
    );
    y
}

#[must_use]
pub fn upsample_nearest(
    x: &Value,
    grid: &Value,
    factor: [u32; 3],
    keep_first_frame: bool,
) -> (Value, Value) {
    expect_voxels("`conv::upsample_nearest`'s input", x);
    expect_grid("`conv::upsample_nearest`'s grid", grid);
    assert!(
        volume(factor) > 0,
        "an upsample factor of {factor:?} is empty"
    );
    let rule = GridRule::Upsample {
        factor,
        keep_first_frame,
    };
    let r = x.rec();
    let y_grid = self::grid(grid, rule);
    let y = r.fresh(tensor(
        scaled(x.rows(), rule.row_scale()),
        x.width(),
        x.dtype(),
    ));
    r.push(
        Conv::Upsample {
            x: x.id(),
            grid: grid.id(),
            factor,
            keep_first_frame,
            y_grid: y_grid.id(),
            y: y.id(),
        },
        &[x, grid, &y_grid],
    );
    (y, y_grid)
}

/// The grid [`upsample_nearest`] makes of `grid` by `factor`, alone: a
/// target for an op that resamples onto a grid it is given.
#[must_use]
pub fn upsample_grid(grid: &Value, factor: [u32; 3], keep_first_frame: bool) -> Value {
    expect_grid("`conv::upsample_grid`'s grid", grid);
    assert!(
        volume(factor) > 0,
        "an upsample factor of {factor:?} is empty"
    );
    self::grid(
        grid,
        GridRule::Upsample {
            factor,
            keep_first_frame,
        },
    )
}

/// `x`'s rows on `grid` resampled bilinearly, each frame's plane, onto
/// `to_grid`'s planes, the frames kept: torch's
/// `interpolate(mode="bilinear", size=...)`, a corner pixel's centre on the
/// other's where `align_corners`. Both grids are the input grid or derived
/// from it by rules that keep each clip's frames: the share of rows the
/// target boxes is known, and a clip's frames are alike on both.
#[must_use]
pub fn resize_bilinear(x: &Value, grid: &Value, to_grid: &Value, align_corners: bool) -> Value {
    expect_voxels("`conv::resize_bilinear`'s input", x);
    expect_grid("`conv::resize_bilinear`'s grid", grid);
    expect_grid("`conv::resize_bilinear`'s target grid", to_grid);
    let r = x.rec();
    let traced = |what: &str, g: &Value| {
        let (share, frames) = r.grid_share(g.id()).unwrap_or_else(|| {
            panic!("`conv::resize_bilinear`'s {what} is not the input grid nor one derived from it")
        });
        assert!(
            frames,
            "`conv::resize_bilinear` resamples planes, not frames: its {what} is derived by a rule \
             that changes a clip's frames"
        );
        share
    };
    traced("grid", grid);
    let (num, den) = traced("target grid", to_grid);
    let share = |v: u64| {
        u32::try_from(v).unwrap_or_else(|_| panic!("a voxel share of {num}/{den} outgrows a u32"))
    };
    let g = {
        let (mut a, mut b) = (num, den);
        while b != 0 {
            (a, b) = (b, a % b);
        }
        a
    };
    let y = r.fresh(tensor(
        Dim::voxels_scaled(share(num / g), share(den / g)),
        x.width(),
        x.dtype(),
    ));
    r.push(
        Conv::ResizeBilinear {
            x: x.id(),
            grid: grid.id(),
            align_corners,
            y_grid: to_grid.id(),
            y: y.id(),
        },
        &[x, grid, to_grid],
    );
    y
}

#[must_use]
pub fn pixel_shuffle(x: &Value, grid: &Value, r: [u32; 3]) -> (Value, Value) {
    pixel_shuffle_trimming(x, grid, r, 0)
}

#[must_use]
pub fn pixel_shuffle_trimming(x: &Value, grid: &Value, r: [u32; 3], trim_t: u32) -> (Value, Value) {
    expect_voxels("`conv::pixel_shuffle`'s input", x);
    expect_grid("`conv::pixel_shuffle`'s grid", grid);
    let vol = volume(r);
    assert!(
        vol > 0 && x.width().is_multiple_of(u64::from(vol)),
        "{} channels do not unpack by a {r:?} block",
        x.width()
    );
    let rule = GridRule::Shuffle { r, trim_t };
    let rec = x.rec();
    let y_grid = self::grid(grid, rule);
    let y = rec.fresh(tensor(
        scaled(x.rows(), rule.row_scale()),
        x.width() / u64::from(vol),
        x.dtype(),
    ));
    rec.push(
        Conv::PixelShuffle {
            x: x.id(),
            grid: grid.id(),
            r,
            trim_t,
            y_grid: y_grid.id(),
            y: y.id(),
        },
        &[x, grid, &y_grid],
    );
    (y, y_grid)
}

#[must_use]
pub fn pixel_unshuffle(x: &Value, grid: &Value, r: [u32; 3]) -> (Value, Value) {
    expect_voxels("`conv::pixel_unshuffle`'s input", x);
    expect_grid("`conv::pixel_unshuffle`'s grid", grid);
    let vol = volume(r);
    assert!(vol > 0, "an unshuffle block of {r:?} is empty");
    let rule = GridRule::Unshuffle { r };
    let rec = x.rec();
    let y_grid = self::grid(grid, rule);
    let y = rec.fresh(tensor(
        scaled(x.rows(), rule.row_scale()),
        x.width() * u64::from(vol),
        x.dtype(),
    ));
    rec.push(
        Conv::PixelUnshuffle {
            x: x.id(),
            grid: grid.id(),
            r,
            y_grid: y_grid.id(),
            y: y.id(),
        },
        &[x, grid, &y_grid],
    );
    (y, y_grid)
}

#[must_use]
pub fn avg_down(x: &Value, grid: &Value, factor: [u32; 3], group: u32) -> (Value, Value) {
    expect_voxels("`conv::avg_down`'s input", x);
    expect_grid("`conv::avg_down`'s grid", grid);
    let vol = volume(factor);
    assert!(vol > 0, "an avg-down block of {factor:?} is empty");
    let widened = x.width() * u64::from(vol);
    assert!(
        group > 0 && widened.is_multiple_of(u64::from(group)),
        "{widened} widened channels do not fold into groups of {group}"
    );
    let rule = GridRule::AvgDown { factor };
    let rec = x.rec();
    let y_grid = self::grid(grid, rule);
    let y = rec.fresh(tensor(
        scaled(x.rows(), rule.row_scale()),
        widened / u64::from(group),
        x.dtype(),
    ));
    rec.push(
        Conv::AvgDown {
            x: x.id(),
            grid: grid.id(),
            factor,
            group,
            y_grid: y_grid.id(),
            y: y.id(),
        },
        &[x, grid, &y_grid],
    );
    (y, y_grid)
}

/// Each channel's largest value over each `factor` block of `x`'s rows on
/// `grid`, the channels kept: [`avg_down`]'s box, a max in place of its mean
/// and no fold of the block into channels.
#[must_use]
pub fn max_down(x: &Value, grid: &Value, factor: [u32; 3]) -> (Value, Value) {
    expect_voxels("`conv::max_down`'s input", x);
    expect_grid("`conv::max_down`'s grid", grid);
    assert!(
        volume(factor) > 0,
        "a max-down block of {factor:?} is empty"
    );
    let rule = GridRule::AvgDown { factor };
    let rec = x.rec();
    let y_grid = self::grid(grid, rule);
    let y = rec.fresh(tensor(
        scaled(x.rows(), rule.row_scale()),
        x.width(),
        x.dtype(),
    ));
    rec.push(
        Conv::MaxDown {
            x: x.id(),
            grid: grid.id(),
            factor,
            y_grid: y_grid.id(),
            y: y.id(),
        },
        &[x, grid, &y_grid],
    );
    (y, y_grid)
}

fn tiling(what: &str, window: [u32; 2], share: [u32; 2]) -> Tiling {
    assert!(
        share[0] > 0 && share[1] > 0,
        "{what}'s share of {}/{} is empty",
        share[0],
        share[1]
    );
    Tiling {
        size: window,
        share,
    }
}

/// `x`'s rows on `grid` laid out window-major, each frame tiled into
/// `window` windows (rows by columns; an axis of 0 spans the axis) and
/// padded at its bottom and right with rows of zeros to whole windows, and
/// the windows' row bounds (`[.., 1]` i32, its tail repeating the last
/// bound): the segments `attn::dense` or `attn::ragged` attend within. A
/// padded clip holds at most `share` (`num / den`) of its rows, the share its
/// rows are carved at; a fire past it is refused.
#[must_use]
pub fn windows(x: &Value, grid: &Value, window: [u32; 2], share: [u32; 2]) -> (Value, Value) {
    expect_voxels("`conv::windows`'s input", x);
    expect_grid("`conv::windows`'s grid", grid);
    let tiling = tiling("`conv::windows`", window, share);
    let rec = x.rec();
    let rows = scaled(x.rows(), tiling.row_scale());
    let y = rec.fresh(tensor(rows, x.width(), x.dtype()));
    // (one bound a window and one past the last: a window is at least a
    // row, so twice the padded rows hold them)
    let bounds = scaled(x.rows(), (2 * share[0], share[1]));
    let indptr = rec.fresh(tensor(bounds, 1u64, Dtype::I32));
    rec.push(
        Conv::Windows {
            x: x.id(),
            grid: grid.id(),
            tiling,
            y: y.id(),
            indptr: indptr.id(),
        },
        &[x, grid],
    );
    (y, indptr)
}

/// [`windows`]'s inverse: `x`'s window-major rows (`windows` of the same
/// `window` and `share` over `grid`) back on `grid`'s rows, the padding
/// dropped.
#[must_use]
pub fn unwindows(x: &Value, grid: &Value, window: [u32; 2], share: [u32; 2]) -> Value {
    expect_voxels("`conv::unwindows`'s input", x);
    expect_grid("`conv::unwindows`'s grid", grid);
    let tiling = tiling("`conv::unwindows`", window, share);
    let rec = x.rec();
    let y = rec.fresh(tensor(
        scaled(x.rows(), (share[1], share[0])),
        x.width(),
        x.dtype(),
    ));
    rec.push(
        Conv::Unwindows {
            x: x.id(),
            grid: grid.id(),
            tiling,
            y: y.id(),
        },
        &[x, grid],
    );
    y
}

#[must_use]
pub fn store_frames(x: &Value, grid: &Value, cache: ValueId, frames: u32) -> Value {
    expect_voxels("`conv::store_frames`'s input", x);
    expect_grid("`conv::store_frames`'s grid", grid);
    assert!(frames > 0, "a cache of no frames is no cache");
    let r = x.rec();
    let x_out = r.fresh(x.ty().clone());
    r.push(
        Conv::CacheStore {
            x: x.id(),
            grid: grid.id(),
            frames,
            cache,
            x_out: x_out.id(),
        },
        &[x, grid],
    );
    x_out
}

#[must_use]
pub fn patchify(x: &Value, grid: &Value, p: [u32; 3], tgrid: &Value) -> Value {
    expect_voxels("`conv::patchify`'s input", x);
    expect_grid("`conv::patchify`'s grid", grid);
    expect_grid("`conv::patchify`'s token grid", tgrid);
    let vol = volume(p);
    assert!(vol > 0, "a patch of {p:?} is empty");
    let r = x.rec();
    let y = r.fresh(tensor(Dim::Tokens, x.width() * u64::from(vol), x.dtype()));
    r.push(
        Conv::Patchify {
            x: x.id(),
            grid: grid.id(),
            p,
            tgrid: tgrid.id(),
            y: y.id(),
        },
        &[x, grid, tgrid],
    );
    y
}

/// `x`'s token rows, a cell of `tgrid` each, as `p` voxels of `grid` each:
/// the clips' voxels where `p` is the patch `tgrid` cuts them by, and as
/// many fewer where `grid` is a coarser one (a codec's frames).
#[must_use]
pub fn unpatchify(x: &Value, tgrid: &Value, p: [u32; 3], grid: &Value) -> Value {
    assert!(
        x.rows().axis() == Some(RowAxis::Tokens),
        "`conv::unpatchify` reads token rows, not {:?}",
        x.rows()
    );
    expect_grid("`conv::unpatchify`'s token grid", tgrid);
    expect_grid("`conv::unpatchify`'s grid", grid);
    let vol = volume(p);
    assert!(
        vol > 0 && x.width().is_multiple_of(u64::from(vol)),
        "{} channels do not unpack by a {p:?} patch",
        x.width()
    );
    let r = x.rec();
    let rows = match r.token_patch(tgrid.id()) {
        Some(cut) => scaled(Dim::Voxels, (vol, volume(cut))),
        None => Dim::Voxels,
    };
    let y = r.fresh(tensor(rows, x.width() / u64::from(vol), x.dtype()));
    r.push(
        Conv::Unpatchify {
            x: x.id(),
            tgrid: tgrid.id(),
            p,
            grid: grid.id(),
            y: y.id(),
        },
        &[x, tgrid, grid],
    );
    y
}

/// Each voxel row of `of`'s clip's row of `x`, one i32 a clip, as
/// [`poem_ir::Conv::OfClip`]; `grid` boxes `of`'s rows.
pub(crate) fn of_clip(x: &Value, grid: &Value, of: &Value) -> Value {
    expect_grid("`conv::of_clip`'s grid", grid);
    expect_voxels("`conv::of_clip`'s rows", of);
    assert!(
        matches!(x.ty(), Ty::Tensor { shape, dtype: Dtype::I32 } if shape[..] == [Dim::Clips]),
        "`conv::of_clip` reads an i32 a clip, not {:?}",
        x.ty()
    );
    let rec = x.rec();
    let y = rec.fresh(Ty::Tensor {
        shape: vec![of.rows()],
        dtype: Dtype::I32,
    });
    rec.push(
        Conv::OfClip {
            x: x.id(),
            grid: grid.id(),
            y: y.id(),
        },
        &[x, grid],
    );
    y
}

/// Each token row's cell, as [`poem_ir::Conv::Cells`].
#[must_use]
pub fn cells(tgrid: &Value, positions: &Value, axis: u32) -> Value {
    expect_grid("`conv::cells`'s token grid", tgrid);
    assert!(
        matches!(positions.ty(), Ty::Tensor { shape, dtype: Dtype::I32 }
            if shape.len() == 1 && shape[0].axis() == Some(RowAxis::Tokens)),
        "`conv::cells` reads each token row's i32 runtime position, not {:?}",
        positions.ty()
    );
    assert!(
        axis < 4,
        "a rope turns at most four axes, not column {axis}"
    );
    let r = tgrid.rec();
    let y = r.fresh(tensor(
        positions.rows(),
        u64::from(axis.max(2) + 1 + 3),
        Dtype::F32,
    ));
    r.push(
        Conv::Cells {
            tgrid: tgrid.id(),
            positions: positions.id(),
            axis,
            y: y.id(),
        },
        &[tgrid, positions],
    );
    y
}
