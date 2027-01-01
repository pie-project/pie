use serde::{Deserialize, Serialize};

use crate::Op;
use crate::ops::reads::{Along, Reads, list};
use crate::value::ValueId;

/// What a conv reads past an axis's edge: zeros, the edge voxel, or the
/// voxels inside it mirrored about it, the edge itself not repeated
/// (torch's `reflect`: index -1 reads 1, index `n` reads `n - 2`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PadMode {
    Zero,
    Replicate,
    Reflect,
}

impl PadMode {
    /// The axes (t, h, w) padded with their edge voxel, as bits 0, 1, 2: a
    /// conv kernel's `replicate` argument.
    #[must_use]
    pub fn replicating(modes: [PadMode; 3]) -> u32 {
        Self::axes_of(modes, PadMode::Replicate)
    }

    /// The axes (t, h, w) padded by reflection, as bits 0, 1, 2: a conv
    /// kernel's `reflect` argument.
    #[must_use]
    pub fn reflecting(modes: [PadMode; 3]) -> u32 {
        Self::axes_of(modes, PadMode::Reflect)
    }

    fn axes_of(modes: [PadMode; 3], mode: PadMode) -> u32 {
        modes
            .iter()
            .enumerate()
            .filter(|(_, m)| **m == mode)
            .fold(0, |bits, (at, _)| bits | 1 << at)
    }

    /// The index `at` of an axis of `n` reads, or none (a zero). A
    /// reflected index past the far side of the mirror is clamped into the
    /// axis: no clip is served where that would happen
    /// ([`PadMode::refusal`]), so the clamp only keeps a read inside the
    /// plane.
    #[must_use]
    pub fn read(self, at: i64, n: usize) -> Option<usize> {
        let last = i64::try_from(n).ok()? - 1;
        if (0..=last).contains(&at) {
            return usize::try_from(at).ok();
        }
        let at = match self {
            PadMode::Zero => return None,
            PadMode::Replicate => at,
            PadMode::Reflect if at < 0 => -at,
            PadMode::Reflect => 2 * last - at,
        };
        usize::try_from(at.clamp(0, last.max(0)))
            .ok()
            .filter(|_| n > 0)
    }

    /// Why a clip of `extent` can't be read by a conv reflecting where
    /// `modes` state, padded `pad` in front and `pad_back` behind (behind
    /// none on time where it is causal): a reflected side as wide as its
    /// axis or wider has no voxels to mirror, as torch refuses it.
    #[must_use]
    pub fn refusal(
        modes: [PadMode; 3],
        pad: [u32; 3],
        pad_back: [u32; 3],
        causal_t: bool,
        extent: [u32; 3],
    ) -> Option<String> {
        const AXES: [&str; 3] = ["time", "height", "width"];
        let (axis, widest) = Self::short(modes, pad, pad_back, causal_t, extent)?;
        Some(format!(
            "a conv reflecting its {} pads it by {widest}, and a clip {} long has too few \
             voxels to mirror (each side reflected must be shorter than its axis)",
            AXES[axis], extent[axis]
        ))
    }

    /// The first axis of `extent` too short to mirror ([`PadMode::refusal`]),
    /// and the widest side reflected along it.
    #[must_use]
    pub fn short(
        modes: [PadMode; 3],
        pad: [u32; 3],
        pad_back: [u32; 3],
        causal_t: bool,
        extent: [u32; 3],
    ) -> Option<(usize, u32)> {
        (0..3).find_map(|axis| {
            let back = if causal_t && axis == 0 {
                0
            } else {
                pad_back[axis]
            };
            let widest = pad[axis].max(back);
            (modes[axis] == PadMode::Reflect && widest > 0 && widest >= extent[axis])
                .then_some((axis, widest))
        })
    }
}

/// The voxels each voxel row attends: its whole clip, its block of `n`
/// frames, or (`Causal`) its clip's frames up to and through its own.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum VoxelSegment {
    #[default]
    Clip,
    Frames(u32),
    Causal,
}

impl VoxelSegment {
    /// A voxel kernel's `seg_frames` argument: 0 the clip, `n > 0` blocks of
    /// `n` frames, -1 frame-causal; none for a block of no frames.
    #[must_use]
    pub fn code(self) -> Option<i32> {
        match self {
            VoxelSegment::Clip => Some(0),
            VoxelSegment::Frames(0) => None,
            VoxelSegment::Frames(n) => i32::try_from(n).ok(),
            VoxelSegment::Causal => Some(-1),
        }
    }

    #[must_use]
    pub fn frames(self, t: u32, frame: u32) -> (u32, u32) {
        match self {
            VoxelSegment::Clip => (0, t),
            VoxelSegment::Causal => (0, (frame + 1).min(t)),
            VoxelSegment::Frames(0) => (frame, frame),
            VoxelSegment::Frames(per) => {
                let begin = frame / per * per;
                (begin, (begin + per).min(t))
            }
        }
    }

    #[must_use]
    pub fn bounds(self, [t, h, w]: [u32; 3], row: u32) -> Option<(u32, u32)> {
        let plane = h * w;
        if plane == 0 || row >= t * plane {
            return None;
        }
        let (begin, end) = self.frames(t, row / plane);
        Some((begin * plane, end * plane))
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GridRule {
    Conv {
        k: [u32; 3],
        stride: [u32; 3],
        pad: [u32; 3],
        pad_back: [u32; 3],
        causal_t: bool,
    },
    Upsample {
        factor: [u32; 3],
        keep_first_frame: bool,
    },
    Shuffle {
        r: [u32; 3],
        trim_t: u32,
    },
    Unshuffle {
        r: [u32; 3],
    },
    AvgDown {
        factor: [u32; 3],
    },
}

impl Conv {
    /// The grid whose boxes this op lays its rows on.
    #[must_use]
    pub fn laid_on(&self) -> Option<ValueId> {
        match self {
            Conv::Conv3d { y_grid, .. }
            | Conv::Upsample { y_grid, .. }
            | Conv::ResizeBilinear { y_grid, .. }
            | Conv::PixelShuffle { y_grid, .. }
            | Conv::PixelUnshuffle { y_grid, .. }
            | Conv::AvgDown { y_grid, .. }
            | Conv::MaxDown { y_grid, .. } => Some(*y_grid),
            Conv::GroupNorm { grid, .. }
            | Conv::Windows { grid, .. }
            | Conv::Unwindows { grid, .. }
            | Conv::CacheStore { grid, .. }
            | Conv::OfClip { grid, .. }
            | Conv::Unpatchify { grid, .. } => Some(*grid),
            Conv::Grid { .. } | Conv::Patchify { .. } | Conv::Cells { .. } => None,
        }
    }
}

impl GridRule {
    /// Whether this rule keeps every box as it is.
    #[must_use]
    pub fn keeps(self) -> bool {
        match self {
            GridRule::Conv {
                k,
                stride,
                pad,
                pad_back,
                causal_t,
            } => (0..3).all(|axis| {
                let back = if causal_t && axis == 0 {
                    0
                } else {
                    pad_back[axis]
                };
                stride[axis] <= 1 && pad[axis] + back + 1 == k[axis]
            }),
            GridRule::Upsample { factor, .. } | GridRule::AvgDown { factor } => factor == [1; 3],
            GridRule::Shuffle { r, trim_t } => r == [1; 3] && trim_t == 0,
            GridRule::Unshuffle { r } => r == [1; 3],
        }
    }

    #[must_use]
    pub fn out_extent(self, [t, h, w]: [u32; 3]) -> Option<[u32; 3]> {
        Some([
            self.out_along(0, t)?,
            self.out_along(1, h)?,
            self.out_along(2, w)?,
        ])
    }

    /// The extent this rule makes along `axis` (0 time, 1 height, 2 width)
    /// of `n` there: each axis is its own, none where the rule reads no
    /// box of that extent.
    #[must_use]
    pub fn out_along(self, axis: usize, n: u32) -> Option<u32> {
        match self {
            GridRule::Conv {
                k,
                stride,
                pad,
                pad_back,
                causal_t,
            } => {
                let back = if causal_t && axis == 0 {
                    0
                } else {
                    pad_back[axis]
                };
                (n + pad[axis] + back)
                    .checked_sub(k[axis])
                    .map(|span| span / stride[axis].max(1) + 1)
            }
            GridRule::Upsample {
                factor,
                keep_first_frame,
            } => Some(if axis == 0 && keep_first_frame && n > 0 {
                1 + (n - 1) * factor[0]
            } else {
                n * factor[axis]
            }),
            GridRule::Shuffle { r, trim_t } => {
                let trim = if axis == 0 { trim_t } else { 0 };
                (n * r[axis])
                    .checked_sub(trim)
                    .filter(|n| axis != 0 || *n > 0)
            }
            GridRule::Unshuffle { r } => {
                if r.contains(&0) || !n.is_multiple_of(r[axis]) {
                    return None;
                }
                Some(n / r[axis])
            }
            GridRule::AvgDown { factor } => {
                if factor.contains(&0) || (axis > 0 && !n.is_multiple_of(factor[axis])) {
                    return None;
                }
                Some(if axis == 0 {
                    n.div_ceil(factor[0])
                } else {
                    n / factor[axis]
                })
            }
        }
    }

    /// What an out cell reads along each axis: the other side of
    /// [`Self::out_along`]. A `k` here is the span of a dilated kernel.
    #[must_use]
    pub fn reads(self) -> [Along; 3] {
        std::array::from_fn(|axis| match self {
            GridRule::Conv { k, stride, pad, .. } => Along::Around {
                behind: pad[axis].cast_signed(),
                ahead: k[axis].cast_signed() - 1 - pad[axis].cast_signed(),
                stride: stride[axis],
            },
            GridRule::Upsample {
                factor,
                keep_first_frame,
            } => Along::Under {
                factor: factor[axis],
                skip: if axis == 0 && keep_first_frame {
                    factor[0] - 1
                } else {
                    0
                },
            },
            GridRule::Shuffle { r, trim_t } => Along::Under {
                factor: r[axis],
                skip: if axis == 0 { trim_t } else { 0 },
            },
            // (time is padded in front to whole blocks)
            GridRule::AvgDown { factor } if axis == 0 && factor[0] > 1 => {
                Along::Blocks { stride: factor[0] }
            }
            GridRule::Unshuffle { r: factor } | GridRule::AvgDown { factor } => Along::Around {
                behind: 0,
                ahead: factor[axis].cast_signed() - 1,
                stride: factor[axis],
            },
        })
    }

    /// The most out rows a rule makes of its in rows, as `num/den`: over
    /// every box it accepts, each axis's out extent stays within its share.
    #[must_use]
    pub fn row_scale(self) -> (u32, u32) {
        match self {
            GridRule::Conv {
                k,
                stride,
                pad,
                pad_back,
                causal_t,
            } => {
                let back_t = if causal_t { 0 } else { pad_back[0] };
                let backs = [back_t, pad_back[1], pad_back[2]];
                (0..3).fold((1, 1), |(n, d), at| {
                    let s = stride[at].max(1);
                    let reach = pad[at] + backs[at] + s;
                    // Every extent: out = (n + pad + back - k) / s + 1 <= n / s.
                    let every = reach <= k[at];
                    // A spatial axis padded short of its kernel ("same"-style
                    // strided stems and downsamplers, out = ceil(n / s) at
                    // pad + back = k - 1) makes at most `over` rows past
                    // n / s, a fraction of one: out <= (n + over) / s, with
                    // over = min(pad + back + s - k, s - 1). Its share is
                    // what that bound comes to at n = s, (s + over) / s^2,
                    // which holds every extent of s and more; `admits`
                    // refuses a clip only where the out rows of all its axes
                    // together would pass the rows its planes are carved at.
                    let spatial = at > 0 && pad[at] + backs[at] < k[at];
                    if s > 1 && every {
                        (n, d * s)
                    } else if s > 1 && spatial {
                        let over = (reach - k[at]).min(s - 1);
                        (n * (s + over), d * s * s)
                    } else {
                        (n, d)
                    }
                })
            }
            GridRule::Upsample { factor, .. } => (factor[0] * factor[1] * factor[2], 1),
            GridRule::Shuffle { r, .. } => (r[0] * r[1] * r[2], 1),
            GridRule::Unshuffle { r } => (1, r[0] * r[1] * r[2]),
            GridRule::AvgDown { factor } => (1, factor[1] * factor[2]),
        }
    }

    /// Whether a clip of `extent` keeps this rule's out rows within the
    /// share [`Self::row_scale`] states: out voxels x den <= in voxels x num.
    /// A fire carrying a clip a rule does not admit would write past the
    /// rows its planes were carved at.
    #[must_use]
    pub fn admits(self, extent: [u32; 3]) -> bool {
        // A box a rule maps to nothing (a kernel past its padded extent, an
        // undivided pooling) writes no out rows the share must hold.
        let Some(out) = self.out_extent(extent) else {
            return true;
        };
        let vol = |[t, h, w]: [u32; 3]| u64::from(t) * u64::from(h) * u64::from(w);
        let (num, den) = self.row_scale();
        vol(out) * u64::from(den) <= vol(extent) * u64::from(num)
    }

    #[must_use]
    pub fn apply(self, grid: &[i32]) -> Option<Vec<i32>> {
        let mut out = Vec::with_capacity(grid.len());
        let mut off: i64 = 0;
        for clip in grid.as_chunks::<4>().0 {
            let boxed = [clip[0], clip[1], clip[2]].map(|n| u32::try_from(n).ok());
            let [t, h, w] = self.out_extent([boxed[0]?, boxed[1]?, boxed[2]?])?;
            out.extend_from_slice(&[t as i32, h as i32, w as i32, i32::try_from(off).ok()?]);
            off += i64::from(t) * i64::from(h) * i64::from(w);
        }
        Some(out)
    }
}

/// A tiling of each frame's `h x w` plane into windows of `size` (rows by
/// columns; an axis of 0 is one window across the whole axis), the plane
/// padded at its bottom and right to whole windows. Its rows run clip by
/// clip, frame by frame, window by window in raster order, each window's
/// rows in raster order. A clip's padded box holds at most `share`
/// (`num / den`) of its rows: its rows are carved at that share, and a fire
/// whose clip it does not [admit](Self::admits) is refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Tiling {
    pub size: [u32; 2],
    pub share: [u32; 2],
}

impl Tiling {
    /// One window's extent over an `h x w` plane.
    #[must_use]
    pub fn window(self, [h, w]: [u32; 2]) -> [u32; 2] {
        let side = |size: u32, n: u32| if size == 0 { n } else { size };
        [side(self.size[0], h), side(self.size[1], w)]
    }

    /// The windows across each axis of an `h x w` plane.
    #[must_use]
    pub fn across(self, [h, w]: [u32; 2]) -> [u32; 2] {
        let [wh, ww] = self.window([h, w]);
        let n = |n: u32, side: u32| if side == 0 { 0 } else { n.div_ceil(side) };
        [n(h, wh), n(w, ww)]
    }

    /// A clip's box padded to whole windows.
    #[must_use]
    pub fn padded(self, [t, h, w]: [u32; 3]) -> [u32; 3] {
        let [wh, ww] = self.window([h, w]);
        let [nh, nw] = self.across([h, w]);
        [t, nh * wh, nw * ww]
    }

    /// The windows a clip holds, every frame's.
    #[must_use]
    pub fn windows(self, [t, h, w]: [u32; 3]) -> u64 {
        let [nh, nw] = self.across([h, w]);
        u64::from(t) * u64::from(nh) * u64::from(nw)
    }

    /// The most padded rows a clip's rows make, as `num/den`.
    #[must_use]
    pub fn row_scale(self) -> (u32, u32) {
        (self.share[0], self.share[1])
    }

    /// Whether a clip of `extent` pads within the share: padded rows x den
    /// <= rows x num.
    #[must_use]
    pub fn admits(self, extent: [u32; 3]) -> bool {
        let vol = |[t, h, w]: [u32; 3]| u64::from(t) * u64::from(h) * u64::from(w);
        let (num, den) = self.row_scale();
        vol(self.padded(extent)) * u64::from(den) <= vol(extent) * u64::from(num)
    }
}

/// Ops over voxel rows: each clip's rows are a `t x h x w` grid that a
/// `grid` value (i32, four a clip: extent and row offset) describes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Op)]
#[op(group = "conv")]
pub enum Conv {
    /// The grid `rule` makes of `grid`.
    Grid {
        #[input(I32)]
        grid: ValueId,
        rule: GridRule,
        #[output(I32)]
        y: ValueId,
    },
    Conv3d {
        #[input]
        x: ValueId,
        #[input(I32)]
        grid: ValueId,
        #[input]
        w: ValueId,
        #[input]
        bias: Option<ValueId>,
        k: [u32; 3],
        stride: [u32; 3],
        pad: [u32; 3],
        pad_back: [u32; 3],
        causal_t: bool,
        /// What each axis (t, h, w) reads past its edges.
        pad_mode: [PadMode; 3],
        /// The taps' spacing along each axis: its `k` taps span
        /// `(k - 1) · dilation + 1`.
        dilation: [u32; 3],
        /// Each channel convolved alone: the weight is `[C, taps]`.
        depthwise: bool,
        /// The frames a causal conv carries over from the last fire: it reads
        /// them before its first frame, and leaves its own last `pad[0]`, of
        /// them and `x`'s, for the next fire.
        #[input]
        cache: Option<ValueId>,
        #[input]
        y_grid: ValueId,
        #[output]
        y: ValueId,
    },
    GroupNorm {
        #[input]
        x: ValueId,
        #[input(I32)]
        grid: ValueId,
        groups: u32,
        #[input(F32)]
        weight: ValueId,
        #[input(F32)]
        bias: ValueId,
        eps: f32,
        silu: bool,
        #[output]
        y: ValueId,
    },
    /// Nearest-neighbour upsampling by `factor` an axis.
    Upsample {
        #[input]
        x: ValueId,
        #[input(I32)]
        grid: ValueId,
        factor: [u32; 3],
        keep_first_frame: bool,
        #[input(I32)]
        y_grid: ValueId,
        #[output]
        y: ValueId,
    },
    /// Each frame's plane resampled bilinearly onto `y_grid`'s extent, the
    /// frames kept (a clip's frames on both grids alike): torch's `interpolate(mode="bilinear", size=...)`, a
    /// corner pixel's centre on the other's where `align_corners`.
    ResizeBilinear {
        #[input]
        x: ValueId,
        #[input(I32)]
        grid: ValueId,
        align_corners: bool,
        #[input(I32)]
        y_grid: ValueId,
        #[output]
        y: ValueId,
    },
    PixelShuffle {
        #[input]
        x: ValueId,
        #[input(I32)]
        grid: ValueId,
        r: [u32; 3],
        trim_t: u32,
        #[input(I32)]
        y_grid: ValueId,
        #[output]
        y: ValueId,
    },
    PixelUnshuffle {
        #[input]
        x: ValueId,
        #[input(I32)]
        grid: ValueId,
        r: [u32; 3],
        #[input(I32)]
        y_grid: ValueId,
        #[output]
        y: ValueId,
    },
    AvgDown {
        #[input]
        x: ValueId,
        #[input(I32)]
        grid: ValueId,
        factor: [u32; 3],
        group: u32,
        #[input(I32)]
        y_grid: ValueId,
        #[output]
        y: ValueId,
    },
    /// Each channel's largest value over each `factor` block, the channels
    /// kept: [`GridRule::AvgDown`]'s box. A clip's time axis is padded at its
    /// front to whole blocks, and a padded frame holds nothing the max reads.
    MaxDown {
        #[input]
        x: ValueId,
        #[input(I32)]
        grid: ValueId,
        factor: [u32; 3],
        #[input(I32)]
        y_grid: ValueId,
        #[output]
        y: ValueId,
    },
    /// `x`'s rows on `grid` laid out window-major as `tiling` tiles each
    /// frame ([`Tiling`]), a padding row zero in every channel; `indptr`
    /// (i32, one column) each window's first row, then the end of the last,
    /// repeated to its own rows' end.
    Windows {
        #[input]
        x: ValueId,
        #[input(I32)]
        grid: ValueId,
        tiling: Tiling,
        #[output]
        y: ValueId,
        #[output(I32)]
        indptr: ValueId,
    },
    /// [`Conv::Windows`]'s inverse: `x`'s window-major rows back on `grid`'s
    /// boxes in raster order, the padding rows dropped.
    Unwindows {
        #[input]
        x: ValueId,
        #[input(I32)]
        grid: ValueId,
        tiling: Tiling,
        #[output]
        y: ValueId,
    },
    /// The last `frames` frames of each clip, kept for the next fire.
    CacheStore {
        #[input]
        x: ValueId,
        #[input(I32)]
        grid: ValueId,
        frames: u32,
        #[input]
        cache: ValueId,
        #[output(alias = x)]
        x_out: ValueId,
    },
    Patchify {
        #[input]
        x: ValueId,
        #[input(I32)]
        grid: ValueId,
        p: [u32; 3],
        #[input(I32)]
        tgrid: ValueId,
        #[output]
        y: ValueId,
    },
    Unpatchify {
        #[input]
        x: ValueId,
        #[input(I32)]
        tgrid: ValueId,
        p: [u32; 3],
        #[input(I32)]
        grid: ValueId,
        #[output]
        y: ValueId,
    },
    /// Each voxel row's clip's row of `x`, its clips those of `grid`; `-1` at a
    /// row of no clip.
    OfClip {
        #[input(I32)]
        x: ValueId,
        #[input(I32)]
        grid: ValueId,
        #[output(I32)]
        y: ValueId,
    },
    /// Each token row's cell, `[rows, max(3, axis + 1) + 3]` f32: a clip
    /// row's patch `(t, h, w)` then its clip's size in patches; any other
    /// row `positions[row]` in column `axis`, zeros elsewhere.
    Cells {
        #[input(I32)]
        tgrid: ValueId,
        #[input(I32)]
        positions: ValueId,
        axis: u32,
        #[output]
        y: ValueId,
    },
}

impl Conv {
    /// What a row of the output reads of each input.
    pub(super) fn reads(&self, sink: &mut Vec<(ValueId, Reads)>) {
        use Reads::{Cells, Own, Unrowed, Whole};
        let frame = |space| Cells([Along::OWN, space, space]);
        match self {
            Conv::Grid { grid, .. } => list(sink, Whole, [*grid]),
            Conv::Conv3d {
                x,
                grid,
                w,
                bias,
                k,
                stride,
                pad,
                pad_back,
                causal_t,
                pad_mode,
                dilation,
                cache,
                y_grid,
                ..
            } => {
                let rule = GridRule::Conv {
                    k: std::array::from_fn(|at| (k[at] - 1) * dilation[at] + 1),
                    stride: *stride,
                    pad: *pad,
                    pad_back: *pad_back,
                    causal_t: *causal_t,
                };
                let mut axes = rule.reads();
                for (along, mode) in axes.iter_mut().zip(pad_mode) {
                    // An edge mirrored reads as far inside as past it.
                    if let (Along::Around { behind, ahead, .. }, PadMode::Reflect) = (along, mode) {
                        *behind = (*behind).max(*ahead);
                        *ahead = *behind;
                    }
                }
                if cache.is_some() {
                    axes[0] = Along::Carried { stride: stride[0] };
                }
                list(sink, Cells(axes), [*x]);
                list(sink, Unrowed, [*grid, *w, *y_grid]);
                list(sink, Unrowed, bias.iter().chain(cache).copied());
            }
            Conv::GroupNorm {
                x,
                grid,
                weight,
                bias,
                ..
            } => {
                list(sink, Whole, [*x]);
                list(sink, Unrowed, [*grid, *weight, *bias]);
            }
            Conv::Upsample {
                x,
                grid,
                factor,
                keep_first_frame,
                y_grid,
                ..
            } => {
                let rule = GridRule::Upsample {
                    factor: *factor,
                    keep_first_frame: *keep_first_frame,
                };
                list(sink, Cells(rule.reads()), [*x]);
                list(sink, Unrowed, [*grid, *y_grid]);
            }
            Conv::ResizeBilinear {
                x, grid, y_grid, ..
            } => {
                list(sink, frame(Along::All), [*x]);
                list(sink, Unrowed, [*grid, *y_grid]);
            }
            Conv::PixelShuffle {
                x,
                grid,
                r,
                trim_t,
                y_grid,
                ..
            } => {
                let rule = GridRule::Shuffle {
                    r: *r,
                    trim_t: *trim_t,
                };
                list(sink, Cells(rule.reads()), [*x]);
                list(sink, Unrowed, [*grid, *y_grid]);
            }
            Conv::PixelUnshuffle {
                x, grid, r, y_grid, ..
            } => {
                list(sink, Cells(GridRule::Unshuffle { r: *r }.reads()), [*x]);
                list(sink, Unrowed, [*grid, *y_grid]);
            }
            Conv::AvgDown {
                x,
                grid,
                factor,
                y_grid,
                ..
            }
            | Conv::MaxDown {
                x,
                grid,
                factor,
                y_grid,
                ..
            } => {
                let rule = GridRule::AvgDown { factor: *factor };
                list(sink, Cells(rule.reads()), [*x]);
                list(sink, Unrowed, [*grid, *y_grid]);
            }
            // The rows run window by window, laid from the clip's corner.
            Conv::Windows { x, grid, .. } | Conv::Unwindows { x, grid, .. } => {
                list(sink, frame(Along::All), [*x]);
                list(sink, Unrowed, [*grid]);
            }
            Conv::CacheStore { x, grid, cache, .. } => {
                list(sink, Own, [*x]);
                list(sink, Unrowed, [*grid, *cache]);
            }
            Conv::Patchify {
                x, grid, p, tgrid, ..
            } => {
                list(sink, Cells(GridRule::Unshuffle { r: *p }.reads()), [*x]);
                list(sink, Unrowed, [*grid, *tgrid]);
            }
            Conv::Unpatchify {
                x, tgrid, p, grid, ..
            } => {
                let rule = GridRule::Shuffle { r: *p, trim_t: 0 };
                list(sink, Cells(rule.reads()), [*x]);
                list(sink, Unrowed, [*tgrid, *grid]);
            }
            Conv::OfClip { x, grid, .. } => list(sink, Unrowed, [*x, *grid]),
            Conv::Cells {
                tgrid, positions, ..
            } => {
                list(sink, Whole, [*tgrid]);
                list(sink, Own, [*positions]);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{GridRule, PadMode, Tiling};

    #[test]
    fn conv_every_case() {
        a_grid_rule_maps_boxes_the_way_torch_does();
        a_tiling_pads_each_frame_to_whole_windows_within_its_share();
    }

    fn a_tiling_pads_each_frame_to_whole_windows_within_its_share() {
        // Hiera's third stage: 14-wide windows over a 64 x 64 plane.
        let hiera = Tiling {
            size: [14, 14],
            share: [1225, 1024],
        };
        assert_eq!(hiera.window([64, 64]), [14, 14]);
        assert_eq!(hiera.across([64, 64]), [5, 5]);
        assert_eq!(hiera.padded([1, 64, 64]), [1, 70, 70]);
        assert_eq!(hiera.windows([1, 64, 64]), 25);
        assert!(hiera.admits([1, 64, 64]));
        assert!(hiera.admits([2, 64, 64]), "each frame pads alike");
        assert!(
            !hiera.admits([2, 32, 32]),
            "42 x 42 is past 1225/1024 of 32 x 32"
        );
        assert!(
            !hiera.admits([1, 60, 64]),
            "70 x 70 is past 1225/1024 of 60 x 64"
        );
        // A window of 0 spans its axis: one window a frame.
        let whole = Tiling {
            size: [0, 0],
            share: [1, 1],
        };
        assert_eq!(whole.padded([3, 5, 7]), [3, 5, 7]);
        assert_eq!(whole.windows([3, 5, 7]), 3);
        assert!(whole.admits([3, 5, 7]));
        // Rows of 4 across a 6-wide plane: two windows of each row.
        let rows = Tiling {
            size: [1, 4],
            share: [4, 3],
        };
        assert_eq!(rows.padded([1, 2, 6]), [1, 2, 8]);
        assert_eq!(rows.windows([1, 2, 6]), 4);
        assert!(rows.admits([1, 2, 6]));
        assert_eq!(rows.windows([1, 0, 6]), 0);
    }

    #[test]
    fn a_reflected_axis_reads_what_torch_reads_and_refuses_what_torch_refuses() {
        let reads: Vec<_> = (-3..8).map(|at| PadMode::Reflect.read(at, 5)).collect();
        // torch: F.pad(arange(5), (3, 3), mode="reflect") = [3, 2, 1, 0, 1, 2, 3, 4, 3, 2, 1]
        assert_eq!(reads, [3, 2, 1, 0, 1, 2, 3, 4, 3, 2, 1].map(Some).to_vec());
        assert_eq!(PadMode::Zero.read(-1, 5), None);
        assert_eq!(PadMode::Replicate.read(6, 5), Some(4));
        // Past the mirror's far side, and an axis of one: kept inside it.
        assert_eq!(PadMode::Reflect.read(-6, 5), Some(4));
        assert_eq!(PadMode::Reflect.read(1, 1), Some(0));
        assert_eq!(PadMode::Reflect.read(0, 0), None);
        let space = [PadMode::Zero, PadMode::Reflect, PadMode::Reflect];
        assert_eq!(PadMode::reflecting(space), 0b110);
        assert_eq!(PadMode::replicating(space), 0);
        assert_eq!(
            PadMode::refusal(space, [1, 1, 1], [1, 1, 1], false, [1, 2, 2]),
            None
        );
        let one = PadMode::refusal(space, [0, 1, 1], [0, 1, 1], false, [1, 1, 4]);
        assert!(one.is_some_and(|why| why.contains("height") && why.contains("1 long")));
        // `pad_back` alone as wide as its axis.
        let back = PadMode::refusal(space, [0, 0, 0], [0, 0, 3], false, [1, 4, 3]);
        assert!(back.is_some_and(|why| why.contains("width") && why.contains("by 3")));
        // A causal time pads behind nothing.
        let time = [PadMode::Reflect; 3];
        assert_eq!(
            PadMode::refusal(time, [2, 0, 0], [5, 0, 0], true, [3, 4, 4]),
            None
        );
    }

    fn a_grid_rule_maps_boxes_the_way_torch_does() {
        let conv = GridRule::Conv {
            k: [3, 3, 3],
            stride: [1, 2, 2],
            pad: [1, 1, 1],
            pad_back: [1, 1, 1],
            causal_t: false,
        };
        assert_eq!(conv.out_extent([5, 7, 8]), Some([5, 4, 4]));
        let causal = GridRule::Conv {
            k: [3, 3, 3],
            stride: [1, 1, 1],
            pad: [2, 1, 1],
            pad_back: [2, 1, 1],
            causal_t: true,
        };
        assert_eq!(causal.out_extent([5, 7, 8]), Some([5, 7, 8]));
        let down = GridRule::Conv {
            k: [1, 3, 3],
            stride: [1, 2, 2],
            pad: [0, 0, 0],
            pad_back: [0, 1, 1],
            causal_t: false,
        };
        assert_eq!(down.out_extent([1, 64, 64]), Some([1, 32, 32]));
        assert_eq!(down.out_extent([1, 7, 9]), Some([1, 3, 4]));
        let up = GridRule::Upsample {
            factor: [2, 2, 2],
            keep_first_frame: true,
        };
        assert_eq!(up.out_extent([3, 4, 4]), Some([5, 8, 8]));
        assert_eq!(up.row_scale(), (8, 1));
        assert_eq!(down.row_scale(), (1, 4));
        assert_eq!(
            GridRule::Unshuffle { r: [1, 2, 2] }.out_extent([1, 3, 4]),
            None
        );
        let table = up.apply(&[1, 2, 2, 0, 3, 4, 4, 4]).expect("both boxes map");
        assert_eq!(table, vec![1, 4, 4, 0, 5, 8, 8, 16]);
    }
}
