use crate::value::ValueId;

/// The rows of one input that a row of an op's output reads. Each op states
/// it for each of its inputs in its group's `reads`, where no variant is left
/// to a default; an input an op does not list there reads as [`Reads::Whole`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Reads {
    /// The operand has no rows of its own to cut: a weight, a table, a grid,
    /// a plan, a cache. (An elementwise operand of a lane's or a constant's
    /// extent is told by its type; what a cache holds of a clip, by its
    /// writers: `poem_compiler::reach`.)
    Unrowed,
    /// The row's own, and no other.
    Own,
    /// The `n` rows from `n` times the row's own: rows folded together.
    Fold(u32),
    /// A box about the row's cell in its clip, along time, height and width.
    Cells([Along; 3]),
    /// The row's own, and through a state or a cache those before it.
    Carried,
    /// Any row of the operand, or rows only its values tell.
    Whole,
}

/// The cells along one axis of a clip that an output cell `i` reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Along {
    /// `i * stride - behind ..= i * stride + ahead`.
    Around {
        behind: i32,
        ahead: i32,
        stride: u32,
    },
    /// `(i + skip) / factor`: one cell standing under several.
    Under { factor: u32, skip: u32 },
    /// `i * stride` on, and the cells before it from a state.
    Carried { stride: u32 },
    /// A block of `stride` cells, the blocks counted from the clip's end: a
    /// piece's fall as the clip's only where it holds whole ones.
    Blocks { stride: u32 },
    /// Any of them.
    All,
}

impl Along {
    pub const OWN: Along = Along::Around {
        behind: 0,
        ahead: 0,
        stride: 1,
    };
}

impl Reads {
    /// The read as a box, for rows that lie as a clip's cells; `None` for an
    /// operand without rows.
    #[must_use]
    pub const fn along(self) -> Option<[Along; 3]> {
        match self {
            Reads::Unrowed => None,
            Reads::Own => Some([Along::OWN; 3]),
            Reads::Cells(axes) => Some(axes),
            Reads::Carried => Some([Along::Carried { stride: 1 }, Along::All, Along::All]),
            Reads::Fold(_) | Reads::Whole => Some([Along::All; 3]),
        }
    }
}

/// Lists `values` as read alike.
pub(super) fn list(
    sink: &mut Vec<(ValueId, Reads)>,
    reads: Reads,
    values: impl IntoIterator<Item = ValueId>,
) {
    sink.extend(values.into_iter().map(|v| (v, reads)));
}
