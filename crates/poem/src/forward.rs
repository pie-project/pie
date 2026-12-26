use poem_ir::{
    CacheRow, Dim, Dtype, GeomKind, Guard, InputAxis, Platform, RuntimeInput, Selection, Split,
    Trace, Ty, ValueId,
};

use crate::fact::Predicate;
use crate::record::{Recorder, Refine, Value};

pub use poem_ir::Request;

/// The rows a forward written in Rust keeps from one fire to the next: a
/// per-token (kv) row grows a row a token, a state row is a fixed slab a
/// sequence holds one of. Which list a kv row's slots lie in is the
/// compiler's to decide (`chunk::plan`), from the row's retention.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct StateRows {
    pub rows: Vec<CacheRow>,
}

impl StateRows {
    #[must_use]
    pub fn new() -> StateRows {
        StateRows::default()
    }

    pub fn kv(
        &mut self,
        name: impl Into<String>,
        dtype: Dtype,
        planes: impl IntoIterator<Item = u64>,
        head_dim: u32,
    ) -> DeclaredCache<'_> {
        self.rows.push(CacheRow::Kv {
            name: name.into(),
            planes: planes.into_iter().collect(),
            dtype,
            window: None,
            head_dim,
            live: None,
            shard: Split::Replicated,
            rows: None,
        });
        DeclaredCache(self.rows.last_mut().expect("a row was just pushed"))
    }

    pub fn state(
        &mut self,
        name: impl Into<String>,
        slab: impl IntoIterator<Item = u64>,
        dtype: Dtype,
    ) -> DeclaredCache<'_> {
        self.rows.push(CacheRow::State {
            name: name.into(),
            slab: slab.into_iter().collect(),
            dtype,
            shard: Split::Replicated,
        });
        DeclaredCache(self.rows.last_mut().expect("a row was just pushed"))
    }

    /// Whether any row grows a row a token.
    fn per_token(&self) -> bool {
        self.rows
            .iter()
            .any(|row| matches!(row, CacheRow::Kv { .. }))
    }
}

/// A cache row just declared, to state how tensor-parallel ranks split it.
pub struct DeclaredCache<'a>(&'a mut CacheRow);

impl DeclaredCache<'_> {
    /// The kv row is only ever read through a sliding window of `window`
    /// tokens, so an engine may keep just that tail of each sequence.
    pub fn window(&mut self, window: u32) -> &mut Self {
        let CacheRow::Kv { window: kept, .. } = &mut *self.0 else {
            panic!("only a kv row is read through a window");
        };
        *kept = Some(window);
        self
    }

    /// The kv row's heads are zero-padded past `key` and `value` values.
    pub fn live(&mut self, key: u32, value: u32) -> &mut Self {
        let CacheRow::Kv { live, .. } = &mut *self.0 else {
            panic!("only a kv row holds heads");
        };
        *live = Some([key, value]);
        self
    }

    /// The kv row's u8 planes hold `format`'s block-scaled rows.
    pub fn rows(&mut self, format: poem_ir::KvRows) -> &mut Self {
        let CacheRow::Kv { rows, .. } = &mut *self.0 else {
            panic!("only a kv row holds quantized rows");
        };
        *rows = Some(format);
        self
    }

    /// The kv row's planes hold heads, which the ranks split between them.
    pub fn heads(self) {
        let CacheRow::Kv { planes, shard, .. } = self.0 else {
            panic!("only a kv row holds heads");
        };
        *shard = Split::Cut {
            axis: 0,
            segments: planes.clone(),
            heads: Vec::new(),
        };
    }

    /// The state row's slab is split between the ranks along `axis`.
    pub fn split(self, axis: u32) {
        let CacheRow::State { slab, shard, .. } = self.0 else {
            panic!("only a state row has a slab to split");
        };
        let extent = *slab
            .get(axis as usize)
            .unwrap_or_else(|| panic!("a slab of {slab:?} has no axis {axis}"));
        *shard = Split::Cut {
            axis,
            segments: vec![extent],
            heads: Vec::new(),
        };
    }
}

pub trait ForwardHybrid {
    fn states(&self) -> StateRows;
    fn forward(&self, inputs: Input);
}

pub fn trace_hybrid<M: ForwardHybrid>(name: &str, m: &M, platform: Platform) -> Trace {
    let caches = m.states();
    let rec = Recorder::new(name, platform, caches.rows.clone());
    m.forward(Input {
        rec: rec.clone(),
        caches,
        over: Guard::Always,
    });
    rec.finish()
}

#[derive(Clone)]
pub struct Input {
    rec: Recorder,
    caches: StateRows,
    over: Guard,
}

impl Refine for Input {
    fn refined(&self, cond: Guard) -> Input {
        Input {
            rec: self.rec.clone(),
            caches: self.caches.clone(),
            over: Guard::narrow(self.over.clone(), cond),
        }
    }
}

impl Input {
    /// The rows `x` is on.
    pub(crate) fn of(x: &Value) -> Input {
        let rec = x.rec().clone();
        Input {
            caches: StateRows { rows: rec.caches() },
            rec,
            over: x.cond(),
        }
    }

    #[must_use]
    pub fn recorder(&self) -> &Recorder {
        &self.rec
    }

    /// The rows these are.
    pub(crate) fn rows(&self) -> &Guard {
        &self.over
    }

    /// Every lane's own mask, over every row: what a masked arm reads,
    /// whichever rows it runs on.
    #[must_use]
    pub fn whole_mask(&self) -> Value {
        Input {
            rec: self.rec.clone(),
            caches: self.caches.clone(),
            over: Guard::Always,
        }
        .mask()
    }

    /// The rows `predicate` holds for.
    #[must_use]
    pub fn on(&self, predicate: Predicate) -> Input {
        self.refined(self.rec.guard_of(&predicate))
    }

    /// The rows parted by `cases`, as [`Value::partition`] parts a value's.
    #[must_use]
    pub fn partition<const N: usize>(&self, cases: [Predicate; N]) -> ([Input; N], Input) {
        crate::record::partition(self, &self.rec, cases)
    }

    /// [`Self::tokens`], where one pass of these rows no fire may cut carries
    /// `lanes` lanes of them whole (a prompt a bidirectional encoder reads:
    /// 1; a guided pair read together: 2), each at most `most` rows where
    /// the program states the pass's length, stated where given.
    #[must_use]
    pub fn tokens_passed(&self, lanes: Option<u32>, most: Option<u32>) -> Value {
        if let Some(lanes) = lanes {
            assert!(lanes != 0, "a token pass that is never cut carries no lane");
            assert!(most != Some(0), "a token pass of no rows");
            self.rec.whole_tokens(self.over.clone(), lanes, most);
        } else {
            assert!(
                most.is_none(),
                "a token pass's length (`most`) states its lanes"
            );
        }
        self.tokens()
    }

    #[must_use]
    pub fn tokens(&self) -> Value {
        self.rec
            .input(
                RuntimeInput::Tokens,
                Ty::Tensor {
                    shape: vec![Dim::Tokens],
                    dtype: Dtype::I32,
                },
            )
            .refined(self.over.clone())
    }

    #[must_use]
    pub fn positions(&self) -> Value {
        self.rec
            .input(
                RuntimeInput::Positions,
                Ty::Tensor {
                    shape: vec![Dim::Tokens],
                    dtype: Dtype::I32,
                },
            )
            .refined(self.over.clone())
    }

    #[must_use]
    pub fn mrope_positions(&self) -> Value {
        self.rec
            .input(
                RuntimeInput::MropePositions,
                Ty::Tensor {
                    shape: vec![Dim::Tokens, Dim::Const(3)],
                    dtype: Dtype::I32,
                },
            )
            .refined(self.over.clone())
    }

    #[must_use]
    pub fn mask(&self) -> Value {
        self.per_token();
        self.rec
            .input(
                RuntimeInput::Mask,
                Ty::Tensor {
                    shape: vec![Dim::Tokens],
                    dtype: Dtype::U8,
                },
            )
            .refined(self.over.clone())
    }

    #[must_use]
    pub fn readout_rows(&self) -> Value {
        self.rec
            .input(
                RuntimeInput::ReadoutRows,
                Ty::Tensor {
                    shape: vec![Dim::Readouts],
                    dtype: Dtype::I32,
                },
            )
            .refined(self.over.clone())
    }

    /// Each patch's `width` raw RGB bytes, `3 · patch²`, pixel-major; with
    /// `rows` (`most(n)`, `made_for(n)`), the most patch rows one fire's
    /// pictures carry, as the release's code cuts them.
    #[must_use]
    pub fn pixels(&self, width: impl Into<u64>, rows: Option<poem_ir::RowCount>) -> Value {
        if let Some(rows) = rows {
            self.rec.patches(rows);
        }
        self.rec
            .input(
                RuntimeInput::Patches,
                Ty::Tensor {
                    shape: vec![Dim::Patches, Dim::Const(width.into())],
                    dtype: Dtype::U8,
                },
            )
            .refined(self.over.clone())
    }

    /// Each image's `(t, rows, cols)` patch grid.
    #[must_use]
    pub fn image_grids(&self) -> Value {
        self.rec
            .input(
                RuntimeInput::ImageGrids,
                Ty::Tensor {
                    shape: vec![Dim::Images, Dim::Const(3)],
                    dtype: Dtype::I32,
                },
            )
            .refined(self.over.clone())
    }

    #[must_use]
    pub fn patch_segments(&self) -> Value {
        self.rec
            .input(
                RuntimeInput::PatchSegments,
                Ty::Tensor {
                    shape: vec![Dim::ImagesPlus(1)],
                    dtype: Dtype::I32,
                },
            )
            .refined(self.over.clone())
    }

    #[must_use]
    pub fn patch_routes(&self) -> Value {
        self.rec
            .input(
                RuntimeInput::PatchRoutes,
                Ty::Tensor {
                    shape: vec![Dim::Patches],
                    dtype: Dtype::I32,
                },
            )
            .refined(self.over.clone())
    }

    /// Each token row's image mark: 1 where a row of a still's blocks ends
    /// (its `row_end` tokens), 2 where the still ends (its `end` tokens), 0
    /// elsewhere. The rows a model fills itself, not from its tower.
    #[must_use]
    pub fn image_marks(&self) -> Value {
        self.rec
            .input(
                RuntimeInput::ImageMarks,
                Ty::Tensor {
                    shape: vec![Dim::Tokens],
                    dtype: Dtype::I32,
                },
            )
            .refined(self.over.clone())
    }

    /// Each token row's last key, in its lane's keys: its picture's last
    /// row's for a row the tower lands on, its own elsewhere
    /// ([`RuntimeInput::PictureEnds`]).
    #[must_use]
    pub fn picture_ends(&self) -> Value {
        self.rec
            .input(
                RuntimeInput::PictureEnds,
                Ty::Tensor {
                    shape: vec![Dim::Tokens],
                    dtype: Dtype::I32,
                },
            )
            .refined(self.over.clone())
    }

    #[must_use]
    pub fn patch_positions(&self) -> Value {
        self.rec
            .input(
                RuntimeInput::PatchPositions,
                Ty::Tensor {
                    shape: vec![Dim::Patches, Dim::Const(3)],
                    dtype: Dtype::I32,
                },
            )
            .refined(self.over.clone())
    }

    /// Each patch row, where its still is placed in its run's mosaic:
    /// `(row, col, rows, cols)`, `-1` four times for a still laid at rows.
    #[must_use]
    pub fn patch_places(&self) -> Value {
        self.rec
            .input(
                RuntimeInput::PatchPlaces,
                Ty::Tensor {
                    shape: vec![Dim::Patches, Dim::Const(4)],
                    dtype: Dtype::I32,
                },
            )
            .refined(self.over.clone())
    }

    /// The patch rows' runs, as `patch_segments` bounds their stills: one
    /// segment a run, the rest empty.
    #[must_use]
    pub fn run_segments(&self) -> Value {
        self.rec
            .input(
                RuntimeInput::RunSegments,
                Ty::Tensor {
                    shape: vec![Dim::ImagesPlus(1)],
                    dtype: Dtype::I32,
                },
            )
            .refined(self.over.clone())
    }

    #[must_use]
    pub fn kv_indptr(&self) -> Value {
        self.read_geometry(GeomKind::Indptr)
    }

    #[must_use]
    pub fn kv_indices(&self) -> Value {
        self.read_geometry(GeomKind::Indices)
    }

    #[must_use]
    pub fn last_page_len(&self) -> Value {
        self.read_geometry(GeomKind::LastPageLen)
    }

    #[must_use]
    pub fn kv_len(&self) -> Value {
        self.read_geometry(GeomKind::KvLen)
    }

    #[must_use]
    pub fn row_valid(&self) -> Value {
        self.read_geometry(GeomKind::RowValid)
    }

    /// Whether the backend reads a router's hint of the experts the next
    /// layer will take (to stream their weights ahead). No backend consumes
    /// `MoeRoute.hint` today (`backend-cpu` rejects `hint: Some(_)`), so this
    /// stays `false` until Tier-2 `Def::Bank` prefetch synthesis lands (N5).
    #[must_use]
    pub fn route_hints(&self) -> bool {
        false
    }

    /// Whether a decode attention takes readout rows for its queries, each
    /// attending as the token it reads out. Metal seats each readout's
    /// position and lane beside the tokens', and XLA gathers them from the
    /// tokens' at the readout rows; the other backends attend only token
    /// rows, so a forward keeps every row for them.
    #[must_use]
    pub fn readout_attention(&self) -> bool {
        matches!(self.rec.platform(), Platform::Metal | Platform::Xla)
    }

    #[must_use]
    pub fn request_of_token(&self) -> Value {
        self.geometry(GeomKind::RequestOfToken)
    }

    #[must_use]
    pub fn group_of_lane(&self) -> Value {
        self.geometry(GeomKind::GroupOfLane)
    }

    #[must_use]
    pub fn group_indptr(&self) -> Value {
        self.geometry(GeomKind::GroupIndptr {
            select: self.selection(),
        })
    }

    /// This selection's group bounds over the voxel rows of `grid`, a grid
    /// the voxel grid's extents reach by exact division (a UNet's stage):
    /// each group's clips' rows there ([`GeomKind::GroupIndptrAt`]).
    ///
    /// # Panics
    ///
    /// Where `grid` is no such grid: one made by a rule that divides no
    /// extent exactly (an upsample, a conv that pads past its stride).
    #[must_use]
    pub fn group_indptr_at(&self, grid: &Value) -> Value {
        let down = self.rec.grid_divisor(grid.id()).unwrap_or_else(|why| {
            panic!("group bounds at a grid its clips reach by exact division, not {why}")
        });
        self.geometry(GeomKind::GroupIndptrAt {
            select: self.selection(),
            down,
        })
    }

    #[must_use]
    pub fn lane_indptr(&self) -> Value {
        self.geometry(GeomKind::LaneIndptr {
            select: self.selection(),
        })
    }

    #[must_use]
    pub fn row_permutation(&self) -> Value {
        self.rec
            .input(
                RuntimeInput::RowPermutation {
                    select: self.selection(),
                },
                Ty::Tensor {
                    shape: vec![Dim::Tokens],
                    dtype: Dtype::I32,
                },
            )
            .refined(self.over.clone())
    }

    #[must_use]
    pub fn grid(&self) -> Value {
        self.rec
            .input(
                RuntimeInput::Grid,
                Ty::Tensor {
                    shape: vec![Dim::Clips, Dim::Const(4)],
                    dtype: Dtype::I32,
                },
            )
            .refined(self.over.clone())
    }

    /// The guest input `name`, one input within any reading that reads it.
    #[must_use]
    pub fn input(
        &self,
        name: &str,
        dtype: Dtype,
        axis: InputAxis,
        width: u32,
        rows: Option<poem_ir::RowCount>,
    ) -> Value {
        let stated = poem_ir::GuestInput {
            name: name.to_string(),
            rows,
            lanes: None,
            default: None,
            grid: None,
            behind: false,
        };
        self.input_passed(stated, dtype, axis, width)
    }

    /// [`Self::input`] as `stated`: where one pass that is never cut
    /// carries `lanes` lanes of it (a guided pair), and every picture of it
    /// is `grid` (`[h, w]`), each stated where given. Its rows, where it
    /// states none and a grid, are at most that picture's voxels.
    #[must_use]
    pub fn input_passed(
        &self,
        stated: poem_ir::GuestInput,
        dtype: Dtype,
        axis: InputAxis,
        width: u32,
    ) -> Value {
        let poem_ir::GuestInput {
            ref name,
            rows,
            default,
            lanes,
            grid,
            behind,
        } = stated;
        assert!(
            matches!(dtype, Dtype::F32 | Dtype::Bf16 | Dtype::I32),
            "input `{name}` is f32, bf16 or i32, not {dtype:?}"
        );
        assert!(
            !behind || (dtype == Dtype::I32 && axis == InputAxis::Row && width == 1),
            "input `{name}` states a slot behind each row, and is no i32 a row"
        );
        assert!(lanes != Some(0), "input `{name}`'s pass carries no lane");
        assert!(width > 0, "input `{name}` is zero wide");
        assert!(
            axis == InputAxis::Voxel
                || !matches!(rows, Some(poem_ir::RowCount::PatchesPlus { .. })),
            "input `{name}` counts rows past its clips' patches, and reads no clip"
        );
        assert!(
            axis == InputAxis::Voxel || !matches!(rows, Some(poem_ir::RowCount::Unbounded)),
            "input `{name}` states no most a lane, and reads no clip"
        );
        assert!(
            axis == InputAxis::Voxel || !matches!(rows, Some(poem_ir::RowCount::Sized { .. })),
            "input `{name}` states its makers' largest clip, and reads no clip"
        );
        assert!(
            axis == InputAxis::Voxel
                || !matches!(rows, Some(poem_ir::RowCount::MultipleUpTo { .. })),
            "input `{name}` pads a clip's patches, and reads no clip"
        );
        assert!(
            axis == InputAxis::Voxel || !matches!(rows, Some(poem_ir::RowCount::Tiled { .. })),
            "input `{name}` reads a clip in tiles, and reads no clip"
        );
        assert!(
            axis != InputAxis::Lane || rows.and_then(poem_ir::RowCount::most).is_none(),
            "input `{name}` reads one row a lane, and states no most"
        );
        let rows = rows.or_else(|| {
            let [h, w] = grid?;
            h.checked_mul(w).map(poem_ir::RowCount::Most)
        });
        // (after the grid's rows: a grid states a lane's rows as `rows` does)
        assert!(
            lanes.is_none()
                || matches!(
                    rows,
                    Some(
                        poem_ir::RowCount::Most(_)
                            | poem_ir::RowCount::Sized { .. }
                            | poem_ir::RowCount::Exact(_)
                    )
                ),
            "input `{name}` states the lanes a pass carries of it, and not the rows a lane has"
        );
        // (a default is a voxel input's, a lane's at the default size: at
        // most what a lane is stated to read, a tile's whole picture
        // included)
        assert!(
            default.is_none() || axis == InputAxis::Voxel,
            "input `{name}` states the voxels a lane reads at the default size, and reads no clip"
        );
        assert!(
            default != Some(0),
            "input `{name}`'s default size reads no voxel"
        );
        if let (Some(default), Some(most)) = (default, rows.and_then(poem_ir::RowCount::most)) {
            assert!(
                default <= most,
                "input `{name}` reads {default} voxels at the default size, past the {most} a \
                 lane reads at most"
            );
        }
        self.rec
            .guest(poem_ir::GuestInput { rows, ..stated }, dtype, axis, width)
            .refined(self.over.clone())
    }

    #[must_use]
    pub fn token_grid(&self, p: [u32; 3]) -> Value {
        assert!(p.iter().all(|&n| n > 0), "a patch of {p:?} is empty");
        self.rec
            .input(
                RuntimeInput::TokenGrid { p },
                Ty::Tensor {
                    shape: vec![Dim::Clips, Dim::Const(4)],
                    dtype: Dtype::I32,
                },
            )
            .refined(self.over.clone())
    }

    fn selection(&self) -> Selection {
        Selection::of(&self.over).unwrap_or_else(|| {
            panic!(
                "an input arm guarded by {:?} is not a conjunction of facts and names no \
                 row selection",
                self.over
            )
        })
    }

    #[must_use]
    pub fn write_page(&self, row: &str) -> Value {
        self.geometry(GeomKind::WritePage {
            window: self.window_of(row),
        })
    }

    #[must_use]
    pub fn write_offset(&self, row: &str) -> Value {
        self.geometry(GeomKind::WriteOffset {
            window: self.window_of(row),
        })
    }

    #[must_use]
    pub fn kv(&self, name: &str) -> ValueId {
        assert!(
            self.caches
                .rows
                .iter()
                .any(|row| matches!(row, CacheRow::Kv { name: n, .. } if n == name)),
            "`{name}` is not a kv row the model declares",
        );
        self.rec.cache(name)
    }

    #[must_use]
    pub fn state(&self, name: &str) -> ValueId {
        assert!(
            self.caches
                .rows
                .iter()
                .any(|row| matches!(row, CacheRow::State { name: n, .. } if n == name)),
            "`{name}` is not a state row the model declares",
        );
        self.rec.cache(name)
    }

    /// A page geometry the attention plans read: the All axis's, which
    /// only a model keeping per-token rows has.
    fn read_geometry(&self, kind: GeomKind) -> Value {
        self.per_token();
        self.geometry(kind)
    }

    fn geometry(&self, kind: GeomKind) -> Value {
        let (rows, dtype) = match kind {
            GeomKind::Indptr
            | GeomKind::GroupIndptr { .. }
            | GeomKind::GroupIndptrAt { .. }
            | GeomKind::LaneIndptr { .. } => (Dim::LanesPlus(1), Dtype::I32),
            GeomKind::Indices
            | GeomKind::SeqLens
            | GeomKind::LastPageLen
            | GeomKind::KvLen
            | GeomKind::GroupOfLane => (Dim::Lanes, Dtype::I32),
            GeomKind::RowValid => (Dim::Tokens, Dtype::U8),
            GeomKind::RequestOfToken
            | GeomKind::WritePage { .. }
            | GeomKind::WriteOffset { .. } => (Dim::Tokens, Dtype::I32),
        };
        self.rec
            .input(
                RuntimeInput::Geometry { kind },
                Ty::Tensor {
                    shape: vec![rows],
                    dtype,
                },
            )
            .refined(self.over.clone())
    }

    fn per_token(&self) {
        assert!(
            self.caches.per_token(),
            "the model declares no per-token state",
        );
    }

    /// The window kv row `name` is retained through.
    fn window_of(&self, name: &str) -> Option<u32> {
        self.caches
            .rows
            .iter()
            .find_map(|row| match row {
                CacheRow::Kv {
                    name: n, window, ..
                } if n == name => Some(*window),
                _ => None,
            })
            .unwrap_or_else(|| panic!("`{name}` is not a kv row the model declares"))
    }
}
