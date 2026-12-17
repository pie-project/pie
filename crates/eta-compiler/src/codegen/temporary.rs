//! What an emitter's kernels take of a lane's temporary area. The launch
//! layout evaluates these needs against a fire's value descriptors.

/// A workspace sized by one value's shape.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ValueTemporary {
    Rows(u64),
    Last(u64),
    /// Two word planes with one cell a row per chunk of canonical reduction
    /// chunks: what a dispatch folding two levels of a row leaves.
    RowReduction,
    /// Equal-sized planes, each aligned to 16 bytes and large enough for
    /// one word per canonical reduction chunk of the flat input.
    SplitReduction(u64),
}

/// Bytes live together at any point of a region's execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct TemporaryNeed {
    /// Bytes whatever the values' shapes.
    pub fixed: u64,
    /// The workspace sized by the named value.
    pub value: Option<(u32, ValueTemporary)>,
    /// The region uses the whole-value workspace in addition to its other bytes.
    pub above_whole: bool,
}

impl TemporaryNeed {
    #[must_use]
    pub fn for_value(value: u32, need: ValueTemporary) -> Self {
        Self {
            value: Some((value, need)),
            ..Self::default()
        }
    }
}
