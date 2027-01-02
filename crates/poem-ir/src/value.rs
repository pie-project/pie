use serde::{Deserialize, Serialize};

use crate::guard::Guard;

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct ValueId(pub u32);

pub use dtype::Dtype;
pub use dtype::{BIASES, GLOBAL_SCALES, INPUT_SCALES, SCALES, TILED_BAND, TILED_STEP};

/// Hard ceiling on model-declared named ragged row axes (Poem v3.5 §6.2).
pub const MAX_RAGGED_AXES: usize = 8;

/// Named ragged row axis identifier (`0..MAX_RAGGED_AXES`), generalizing the
/// fixed `Tokens`/`Patches`/`Voxels` axes to model-declared modalities (`audio`, etc.).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub struct AxisId(pub u8);

impl AxisId {
    pub const TOKENS: Self = Self(0);
    pub const PATCHES: Self = Self(1);
    pub const VOXELS: Self = Self(2);
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Dim {
    Const(u64),
    Tokens,
    TokensTimes(u32),
    Lanes,
    LanesPlus(u32),
    Readouts,
    Patches,
    Images,
    ImagesPlus(u32),
    Voxels,
    VoxelsScaled(u32, u32),
    Clips,
    ClipsPlus(u32),
    /// Named ragged axis with rational stride `num / den` (e.g. `WindowState.chunk`
    /// with width `B` produces `Dim::Ragged { axis, num: 1, den: B }`).
    Ragged {
        axis: AxisId,
        num: u32,
        den: u32,
    },
    /// The lanes of a fire whose requests capture attention scores, in lane
    /// order and nothing between them. A value of this many rows is no
    /// arena value: each capturing lane's row lies in its reading program's
    /// own guest region, a term of that program's members.
    Capturing,
    /// `n` runs of the load's kv context, one a query head: the keys a lane
    /// may attend, as the load states its context (no constant in the
    /// trace).
    ContextTimes(u32),
    /// The pages of the load's kv context: its context over its page size,
    /// both the load's.
    ContextPages,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub enum RowAxis {
    Tokens,
    Patches,
    Voxels,
}

impl RowAxis {
    pub const PRIMARY: RowAxis = RowAxis::Tokens;

    pub const ALL: [RowAxis; 3] = [RowAxis::Tokens, RowAxis::Patches, RowAxis::Voxels];

    pub const COUNT: usize = RowAxis::ALL.len();

    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            RowAxis::Tokens => "tokens",
            RowAxis::Patches => "patches",
            RowAxis::Voxels => "voxels",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct PerAxis<T>([T; RowAxis::COUNT]);

impl<T> PerAxis<T> {
    pub const fn new(values: [T; RowAxis::COUNT]) -> PerAxis<T> {
        PerAxis(values)
    }

    pub fn from_fn(mut f: impl FnMut(RowAxis) -> T) -> PerAxis<T> {
        PerAxis(RowAxis::ALL.map(&mut f))
    }

    pub fn map<U>(self, mut f: impl FnMut(T) -> U) -> PerAxis<U> {
        PerAxis(self.0.map(&mut f))
    }

    #[must_use]
    pub fn as_slice(&self) -> &[T] {
        &self.0
    }

    pub fn iter(&self) -> impl Iterator<Item = (RowAxis, &T)> {
        RowAxis::ALL.into_iter().zip(self.0.iter())
    }
}

impl<T: Clone> PerAxis<T> {
    #[must_use]
    pub fn splat(value: T) -> PerAxis<T> {
        PerAxis::from_fn(|_| value.clone())
    }
}

impl<T> core::ops::Index<RowAxis> for PerAxis<T> {
    type Output = T;

    fn index(&self, axis: RowAxis) -> &T {
        &self.0[axis as usize]
    }
}

impl<T> core::ops::IndexMut<RowAxis> for PerAxis<T> {
    fn index_mut(&mut self, axis: RowAxis) -> &mut T {
        &mut self.0[axis as usize]
    }
}

impl Dim {
    #[must_use]
    pub fn axis(self) -> Option<RowAxis> {
        match self {
            // A width, not a row axis: the load states it.
            Dim::Const(_) | Dim::ContextTimes(_) | Dim::ContextPages => None,
            // The capturing lanes are some of the fire's lanes, on its
            // token axis.
            Dim::Tokens
            | Dim::TokensTimes(_)
            | Dim::Lanes
            | Dim::LanesPlus(_)
            | Dim::Readouts
            | Dim::Capturing => Some(RowAxis::Tokens),
            Dim::Patches | Dim::Images | Dim::ImagesPlus(_) => Some(RowAxis::Patches),
            Dim::Voxels | Dim::VoxelsScaled(..) | Dim::Clips | Dim::ClipsPlus(_) => {
                Some(RowAxis::Voxels)
            }
            Dim::Ragged { axis, .. } => Some(match axis.0 {
                1 => RowAxis::Patches,
                2 => RowAxis::Voxels,
                _ => RowAxis::Tokens,
            }),
        }
    }

    /// Voxel rows `num/den` of the fire's voxel input, in lowest terms.
    #[must_use]
    pub fn voxels_scaled(num: u32, den: u32) -> Dim {
        assert!(num > 0 && den > 0, "a voxel scale of {num}/{den} is empty");
        let g = gcd(num, den);
        match (num / g, den / g) {
            (1, 1) => Dim::Voxels,
            (n, d) => Dim::VoxelsScaled(n, d),
        }
    }

    #[must_use]
    pub fn voxel_scale(self) -> Option<(u32, u32)> {
        match self {
            Dim::Voxels => Some((1, 1)),
            Dim::VoxelsScaled(n, d) => Some((n, d)),
            _ => None,
        }
    }
}

/// A span of voxel rows `(offset, rows)` under a `num/den` scale.
#[must_use]
pub fn scaled_span(num: u32, den: u32, offset: u32, rows: u32) -> (u32, u32) {
    let at = |n: u32, up: bool| {
        let n = u64::from(n) * u64::from(num);
        let n = if up {
            n.div_ceil(u64::from(den))
        } else {
            n / u64::from(den)
        };
        u32::try_from(n).unwrap_or(u32::MAX)
    };
    (at(offset, false), at(rows, true))
}

#[must_use]
pub fn gcd(mut a: u32, mut b: u32) -> u32 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum StructKind {
    AttnPlan,
    MlaPlan,
}

/// A fire's page geometry. Every kind but the write descriptor reads the
/// All axis: the lanes' rows over the whole sequence, one table for the
/// fire whatever kv rows the model keeps. A write descriptor places the
/// rows of a kv row retained through `window` (`None`: every row), so an
/// engine reads it off the list that window's rows lie in.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum GeomKind {
    Indptr,
    Indices,
    SeqLens,
    LastPageLen,
    KvLen,
    RowValid,
    RequestOfToken,
    WritePage {
        window: Option<u32>,
    },
    WriteOffset {
        window: Option<u32>,
    },
    GroupOfLane,
    GroupIndptr {
        select: Selection,
    },
    /// A selection's group bounds over the voxel rows of a grid its clips
    /// reach by dividing each extent by `down` (a UNet's stage below its
    /// first): each group's clips' rows there, a clip whose extent `down`
    /// does not divide refused by name.
    GroupIndptrAt {
        select: Selection,
        down: [u32; 3],
    },
    LaneIndptr {
        select: Selection,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Selection {
    pub mask: u32,
    pub value: u32,
}

impl Selection {
    pub const ALL: Selection = Selection { mask: 0, value: 0 };

    #[must_use]
    pub fn of(guard: &Guard) -> Option<Selection> {
        let mut select = Selection::ALL;
        select.gather(guard).then_some(select)
    }

    fn gather(&mut self, guard: &Guard) -> bool {
        match guard {
            Guard::Always => true,
            Guard::Fact(bit) => self.literal(*bit, true),
            Guard::Not(inner) => match inner.as_ref() {
                Guard::Fact(bit) => self.literal(*bit, false),
                _ => false,
            },
            Guard::And(a, b) => self.gather(a) && self.gather(b),
            Guard::Or(..) => false,
        }
    }

    fn literal(&mut self, bit: u8, set: bool) -> bool {
        if bit >= 32 {
            return false;
        }
        let one = 1u32 << bit;
        let want = if set { one } else { 0 };
        if self.mask & one != 0 && self.value & one != want {
            return false;
        }
        self.mask |= one;
        self.value |= want;
        true
    }

    #[must_use]
    pub fn holds(self, word: u64) -> bool {
        (word as u32) & self.mask == self.value
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum RuntimeInput {
    Tokens,
    Positions,
    /// `[Tokens, 3]` i32: each token row's `(time, row, column)`, its
    /// position three times where the lane states none.
    MropePositions,
    /// Each lane's attention mask, as per-lane data: every lane of a fire
    /// has an entry, its mask's bits over its keys past its committed
    /// boundary or a word stating it has none (it reads every key its own
    /// bounds give). Whether a lane states a mask is never part of its
    /// class: one body serves masked and unmasked lanes, each reading its
    /// own entry. The layout of the entries is the backend's.
    Mask,
    Geometry {
        kind: GeomKind,
    },
    ReadoutRows,
    /// `[Tokens]` i32: each token row's lane's adapter, below zero for a lane
    /// of none.
    AdapterRoutes,
    /// `[Clips]` i32: each clip's lane's adapter, as
    /// [`RuntimeInput::AdapterRoutes`]; its voxel rows read it through
    /// [`crate::Conv::OfClip`].
    ClipAdapters,
    /// `[Patches, _]` u8: each patch's pixels, `(row, column, channel)`. A
    /// lane's pictures lie in turn, a picture's patches block by block: the
    /// blocks row by row, and row by row within each.
    Patches,
    /// `[ImagesPlus(1)]` i32: the patch rows' pictures as an indptr.
    PatchSegments,
    /// `[Patches]` i32: the token row each row a tower makes lands on, a
    /// lane's from its first; below zero for one that lands nowhere.
    PatchRoutes,
    /// `[Tokens]` i32: each token row's image mark, 1 where a row of a
    /// still's blocks ends, 2 where the still ends, 0 elsewhere (a block's
    /// row, a text row); what a model fills those rows with is its own.
    ImageMarks,
    /// `[Tokens]` i32: each token row's last key, in its lane's keys: its
    /// picture's last row's for a picture's own rows (those its tower lands
    /// on), the row's own elsewhere: what a picture's rows read to where they
    /// attend one another both ways.
    PictureEnds,
    /// `[Patches, 3]` i32: each patch's `(frame, row, column)` in its
    /// picture.
    PatchPositions,
    /// `[Images, 3]` i32: each picture's `(frames, rows, columns)` of
    /// patches.
    ImageGrids,
    /// `[Patches, 4]` i32: each patch row's still's place in its run's
    /// mosaic, `(row, col, rows, cols)`; `-1` four times for a still laid
    /// at rows.
    PatchPlaces,
    /// `[ImagesPlus(1)]` i32: the patch rows' runs as an indptr, one
    /// segment a run, the rest empty at the end.
    RunSegments,
    RowPermutation {
        select: Selection,
    },
    Grid,
    /// `[Clips, 4]` i32, each clip's `[t / p0, h / p1, w / p2, first token row]`; a voxel lane's
    /// token rows are its clips' patches, (t, h, w) row-major, then pad rows.
    TokenGrid {
        p: [u32; 3],
    },
    /// Entry `id` of [`crate::Trace::inputs`].
    Guest {
        id: u32,
        axis: InputAxis,
        width: u32,
        dtype: Dtype,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum InputAxis {
    Lane,
    Row,
    Voxel,
}

impl InputAxis {
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            InputAxis::Lane => "lane",
            InputAxis::Row => "row",
            InputAxis::Voxel => "voxel",
        }
    }

    #[must_use]
    pub fn dim(self) -> Dim {
        match self {
            InputAxis::Lane => Dim::Lanes,
            InputAxis::Row => Dim::Tokens,
            InputAxis::Voxel => Dim::Voxels,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Ty {
    Tensor { shape: Vec<Dim>, dtype: Dtype },
    Struct(StructKind),
}

impl Ty {
    /// For a rowed Rank-N tensor `[Dim, Const(d1), ..., Const(dk)]` (`k >= 1`,
    /// leading dim symbolic), returns `(shape[0], prod(d1..=dk))`.
    #[must_use]
    pub fn row_shape(&self) -> Option<(Dim, u64)> {
        let Ty::Tensor { shape, .. } = self else {
            return None;
        };
        if shape.len() < 2 || matches!(shape[0], Dim::Const(_)) {
            return None;
        }
        let mut width = 1u64;
        for d in &shape[1..] {
            match d {
                Dim::Const(n) => width = width.checked_mul(*n)?,
                _ => return None,
            }
        }
        Some((shape[0], width))
    }

    /// For a static Rank-N table `[Const(rows), Const(d1), ..., Const(dk)]`
    /// (`k >= 1`), returns `(rows, prod(d1..=dk))`.
    #[must_use]
    pub fn table_shape(&self) -> Option<(u64, u64)> {
        let Ty::Tensor { shape, .. } = self else {
            return None;
        };
        if shape.len() < 2 {
            return None;
        }
        let Dim::Const(rows) = shape[0] else {
            return None;
        };
        let mut width = 1u64;
        for d in &shape[1..] {
            match d {
                Dim::Const(n) => width = width.checked_mul(*n)?,
                _ => return None,
            }
        }
        Some((rows, width))
    }

    /// Product of trailing static dimensions `shape[1..]` for a tensor of rank >= 2,
    /// or `shape[0]` for a 1D static tensor `[Const(w)]`.
    #[must_use]
    pub fn static_width(&self) -> Option<u64> {
        let Ty::Tensor { shape, .. } = self else {
            return None;
        };
        match shape.as_slice() {
            [Dim::Const(w)] => Some(*w),
            [_, rest @ ..] if !rest.is_empty() => {
                let mut width = 1u64;
                for d in rest {
                    match d {
                        Dim::Const(n) => width = width.checked_mul(*n)?,
                        _ => return None,
                    }
                }
                Some(width)
            }
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum Def {
    Input(RuntimeInput),
    Weight(u32),
    /// Multi-slot indexed bank (Tier-2 streamed MoE experts or dynamic
    /// Multi-LoRA/DoRA/Steering bundles, Poem v3.5 §3). Static model weights
    /// remain `Def::Weight`.
    Bank(u32),
    Cache(u32),
    Op(u32),
    Merge(Vec<(ValueId, Guard)>),
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ValueDecl {
    pub def: Def,
    pub ty: Ty,
}

#[cfg(test)]
mod tests {
    use super::{Guard, Selection};

    #[test]
    fn value_every_case() {
        a_selection_is_a_split_arms_guard_as_two_words();
    }

    fn a_selection_is_a_split_arms_guard_as_two_words() {
        let arm = Guard::and(Guard::Fact(3), !Guard::Fact(5));
        let select = Selection::of(&arm).expect("a conjunction of literals");
        assert_eq!(
            select,
            Selection {
                mask: 0b101000,
                value: 0b001000
            }
        );
        for word in 0..64u64 {
            assert_eq!(select.holds(word), arm.holds(word), "word {word:#b}");
        }
        assert_eq!(Selection::of(&Guard::Always), Some(Selection::ALL));
        assert!(Selection::ALL.holds(u64::MAX));
        assert_eq!(
            Selection::of(&Guard::or(Guard::Fact(0), Guard::Fact(1))),
            None
        );
        assert_eq!(
            Selection::of(&Guard::and(Guard::Fact(0), !Guard::Fact(0))),
            None,
            "a contradiction admits no lane and is not a selection"
        );
    }
}
