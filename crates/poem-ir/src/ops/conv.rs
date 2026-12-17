use serde::{Deserialize, Serialize};

use crate::Op;
use crate::value::ValueId;

fn undilated() -> [u32; 3] {
    [1, 1, 1]
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TimePad {
    Zero,
    Replicate,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum VoxelSegment {
    #[default]
    Clip,
    Frames(u32),
}

impl VoxelSegment {
    #[must_use]
    pub fn frames(self, t: u32, frame: u32) -> (u32, u32) {
        match self {
            VoxelSegment::Clip => (0, t),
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

impl GridRule {
    #[must_use]
    pub fn out_extent(self, [t, h, w]: [u32; 3]) -> Option<[u32; 3]> {
        match self {
            GridRule::Conv {
                k,
                stride,
                pad,
                pad_back,
                causal_t,
            } => {
                let axis = |n: u32, k: u32, s: u32, front: u32, back: u32| {
                    (n + front + back)
                        .checked_sub(k)
                        .map(|span| span / s.max(1) + 1)
                };
                let back_t = if causal_t { 0 } else { pad_back[0] };
                Some([
                    axis(t, k[0], stride[0], pad[0], back_t)?,
                    axis(h, k[1], stride[1], pad[1], pad_back[1])?,
                    axis(w, k[2], stride[2], pad[2], pad_back[2])?,
                ])
            }
            GridRule::Upsample {
                factor,
                keep_first_frame,
            } => {
                let t_out = if keep_first_frame && t > 0 {
                    1 + (t - 1) * factor[0]
                } else {
                    t * factor[0]
                };
                Some([t_out, h * factor[1], w * factor[2]])
            }
            GridRule::Shuffle { r, trim_t } => {
                let t_out = (t * r[0]).checked_sub(trim_t).filter(|n| *n > 0)?;
                Some([t_out, h * r[1], w * r[2]])
            }
            GridRule::Unshuffle { r } => {
                if r.contains(&0) || t % r[0] != 0 || h % r[1] != 0 || w % r[2] != 0 {
                    return None;
                }
                Some([t / r[0], h / r[1], w / r[2]])
            }
            GridRule::AvgDown { factor } => {
                if factor.contains(&0) || h % factor[1] != 0 || w % factor[2] != 0 {
                    return None;
                }
                Some([t.div_ceil(factor[0]), h / factor[1], w / factor[2]])
            }
        }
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
        time_pad: TimePad,
        /// The taps' spacing along each axis; `k` is the spread kernel's
        /// extent `(taps - 1) · dilation + 1`.
        #[serde(default = "undilated")]
        dilation: [u32; 3],
        /// Each channel convolved alone: the weight is `[C, taps]`.
        #[serde(default)]
        depthwise: bool,
        /// The frames a causal conv carries over from the last fire.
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

#[cfg(test)]
mod tests {
    use super::{GridRule, Tiling, VoxelSegment};

    #[test]
    fn conv_every_case() {
        a_grid_rule_maps_boxes_the_way_torch_does();
        a_trimmed_shuffle_drops_its_anchor_frames_from_the_box();
        an_avg_down_pads_its_time_axis_to_the_block();
        a_voxel_segment_reads_its_block_off_the_clips_box();
        a_strided_stem_shrinks_its_rows_and_refuses_boxes_past_its_share();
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

    fn a_strided_stem_shrinks_its_rows_and_refuses_boxes_past_its_share() {
        // SAM 2's Hiera stem: 7x7, stride 4, pad 3.
        let stem = GridRule::Conv {
            k: [1, 7, 7],
            stride: [1, 4, 4],
            pad: [0, 3, 3],
            pad_back: [0, 3, 3],
            causal_t: false,
        };
        assert_eq!(stem.row_scale(), (49, 256), "7/16 an axis");
        assert_eq!(stem.out_extent([1, 1024, 1024]), Some([1, 256, 256]));
        assert!(stem.admits([1, 1024, 1024]));
        assert!(stem.admits([2, 64, 1024]));
        assert_eq!(stem.out_extent([1, 1023, 1024]), Some([1, 256, 256]));
        assert!(
            stem.admits([1, 1023, 1024]),
            "ceil(1023 / 4) is well defined"
        );
        assert!(
            stem.admits([1, 5, 5]),
            "2 x 2 of 5 x 5 is within 49/256 of it"
        );
        assert!(
            !stem.admits([1, 1, 1]),
            "one out row of one in row is past its 49/256"
        );
        // A 3x3 stride-2 downsampler holds its quarter on even boxes only.
        let down = GridRule::Conv {
            k: [3, 3, 3],
            stride: [1, 2, 2],
            pad: [1, 1, 1],
            pad_back: [1, 1, 1],
            causal_t: false,
        };
        assert_eq!(down.row_scale(), (9, 16), "3/4 an axis");
        assert!(down.admits([5, 8, 8]));
        assert!(
            down.admits([5, 7, 8]),
            "4 x 4 of 7 x 8 is within 9/16 of it"
        );
        // Qwen3-ASR's stem: 128 mel bands down, a 100-frame chunk across,
        // three times; its third conv takes 32 x 25 to 16 x 13.
        let mut extent = [2, 128, 100];
        for _ in 0..3 {
            assert!(down.admits(extent), "{extent:?}");
            extent = down.out_extent(extent).unwrap();
        }
        assert_eq!(extent, [2, 16, 13]);
        // Its last chunk may be a single frame: the bands' room holds it.
        assert!(down.admits([1, 128, 1]));
        assert!(!down.admits([1, 1, 1]), "1 of 1 is past 9/16 of it");
        // Padded no further than its kernel takes, a downsampler divides
        // every extent and keeps its quarter (the diffusers VAE's, padded
        // only at the back).
        let vae = GridRule::Conv {
            k: [1, 3, 3],
            stride: [1, 2, 2],
            pad: [0, 0, 0],
            pad_back: [0, 1, 1],
            causal_t: false,
        };
        assert_eq!(vae.row_scale(), (1, 4));
        assert!(vae.admits([1, 7, 9]));
        // The time axis keeps the every-extent bound: a causal stride-2 time
        // conv over 1 + 4n frames is not divided.
        let time = GridRule::Conv {
            k: [3, 1, 1],
            stride: [2, 1, 1],
            pad: [2, 0, 0],
            pad_back: [0, 0, 0],
            causal_t: true,
        };
        assert_eq!(time.row_scale(), (1, 1));
        assert!(time.admits([33, 8, 8]));
        // Every rule that existed before admits what it always carved.
        for rule in [
            GridRule::AvgDown { factor: [1, 2, 2] },
            GridRule::Upsample {
                factor: [1, 2, 2],
                keep_first_frame: false,
            },
            GridRule::Unshuffle { r: [1, 2, 2] },
        ] {
            assert!(rule.admits([3, 8, 8]), "{rule:?}");
        }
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

    fn a_trimmed_shuffle_drops_its_anchor_frames_from_the_box() {
        let plain = GridRule::Shuffle {
            r: [2, 2, 2],
            trim_t: 0,
        };
        let trimmed = GridRule::Shuffle {
            r: [2, 2, 2],
            trim_t: 1,
        };
        assert_eq!(plain.out_extent([3, 4, 5]), Some([6, 8, 10]));
        assert_eq!(trimmed.out_extent([3, 4, 5]), Some([5, 8, 10]));
        assert_eq!(trimmed.row_scale(), (8, 1));
        assert_eq!(
            trimmed.apply(&[1, 1, 1, 0, 3, 4, 5, 1]),
            Some(vec![1, 2, 2, 0, 5, 8, 10, 4])
        );
        assert_eq!(
            GridRule::Shuffle {
                r: [1, 2, 2],
                trim_t: 1
            }
            .out_extent([1, 2, 2]),
            None
        );
    }

    fn an_avg_down_pads_its_time_axis_to_the_block() {
        let two = GridRule::AvgDown { factor: [2, 2, 2] };
        assert_eq!(two.out_extent([4, 8, 12]), Some([2, 4, 6]));
        assert_eq!(two.out_extent([1, 8, 12]), Some([1, 4, 6]));
        assert_eq!(
            GridRule::Unshuffle { r: [2, 2, 2] }.out_extent([1, 8, 12]),
            None
        );
        assert_eq!(two.out_extent([3, 8, 12]), Some([2, 4, 6]));
        assert_eq!(two.out_extent([2, 7, 12]), None);
        assert_eq!(
            GridRule::AvgDown { factor: [1, 2, 2] }.out_extent([5, 8, 12]),
            Some([5, 4, 6])
        );
        assert_eq!(
            GridRule::AvgDown { factor: [1, 1, 1] }.out_extent([5, 8, 12]),
            Some([5, 8, 12])
        );
        assert_eq!(two.row_scale(), (1, 4));
        assert_eq!(
            two.apply(&[1, 2, 2, 0, 4, 2, 2, 1]),
            Some(vec![1, 1, 1, 0, 2, 1, 1, 1])
        );
    }

    fn a_voxel_segment_reads_its_block_off_the_clips_box() {
        let clip = [3, 2, 2];
        assert_eq!(VoxelSegment::Clip.bounds(clip, 0), Some((0, 12)));
        assert_eq!(VoxelSegment::Clip.bounds(clip, 11), Some((0, 12)));
        for (row, want) in [(0, (0, 4)), (3, (0, 4)), (4, (4, 8)), (11, (8, 12))] {
            assert_eq!(VoxelSegment::Frames(1).bounds(clip, row), Some(want));
        }
        assert_eq!(VoxelSegment::Frames(2).bounds(clip, 0), Some((0, 8)));
        assert_eq!(VoxelSegment::Frames(2).bounds(clip, 9), Some((8, 12)));
        assert_eq!(VoxelSegment::Frames(1).bounds(clip, 12), None);
    }
}
