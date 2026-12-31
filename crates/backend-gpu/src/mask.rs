use engine::fire::Masking;

use crate::error::{Fault, Result};

#[derive(Debug, Clone, Copy)]
pub struct LaneMask<'a> {
    pub mask: Option<&'a Masking>,

    pub have: u32,

    /// The lane's committed boundary (`KvDelta::folded`, at most `have`): its
    /// rows read every key below it with no mask bit, and its mask's column
    /// `c` is key `folded + c`.
    pub folded: u32,

    pub rows: u32,

    /// Its rows read their lane's keys to its last, not each to its own.
    pub wide: bool,

    /// Its rows that read past their own key: each, and the lane's row whose
    /// key is its last.
    pub ends: &'a [[i32; 2]],
}

impl LaneMask<'_> {
    /// Where the lane's own rows start among its columns: its buffer, the
    /// keys from its boundary to `have`.
    fn buffer(&self) -> u64 {
        u64::from(self.have - self.folded.min(self.have))
    }

    /// The most bytes its rows take of the plane: none where it states no
    /// mask.
    #[must_use]
    pub fn bytes(&self) -> u64 {
        self.mask
            .map_or(0, |_| self.extent() * u64::from(self.rows))
    }

    /// The columns the lane's rows read through the plane: its buffer, then
    /// its own rows.
    fn extent(&self) -> u64 {
        self.buffer() + u64::from(self.rows)
    }
}

/// A fire's masks, per-row data: each masked row's columns, a byte each from
/// its lane's committed boundary through its own key, or a wide lane's last
/// (the keys it may read past the boundary), packed row after row; and two words a row, the key
/// its column 0 is (the boundary, or [`NONE`] where its lane states no mask)
/// and the byte its columns start at. A row stating none reads no plane, and
/// a fire's kernels are the same whichever of its rows state one.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Staged {
    pub bytes: Vec<u8>,

    pub words: Vec<u32>,
}

/// The boundary of a row stating no mask: past every key.
pub const NONE: u32 = crate::kernels_slang::attn::sdpa::MASK_NONE;

/// The most a boundary can be in a row's word: one short of [`NONE`].
const ORIGIN_MAX: u32 = NONE - 1;

/// Every row's entry stating no mask.
#[must_use]
pub fn none(rows: usize) -> Vec<u32> {
    [NONE, 0].repeat(rows)
}

/// The rows' table attention binds, [`crate::kernels_slang::attn::sdpa::
/// ROW_WORDS`] a row: its position, the lane that owns it, then its mask's
/// entry, stating none where the fire `staged` no mask.
#[must_use]
pub fn row_table(positions: &[i32], owners: &[i32], staged: Option<&Staged>) -> Vec<i32> {
    let none = none(1);
    (positions.iter().zip(owners).enumerate())
        .flat_map(|(row, (&position, &owner))| {
            let entry = staged.map_or(&none[..], |staged| &staged.words[2 * row..][..2]);
            [position, owner, entry[0] as i32, entry[1] as i32]
        })
        .collect()
}

pub fn stage(lanes: &[LaneMask<'_>]) -> Result<Option<Staged>> {
    if lanes.iter().all(|lane| lane.mask.is_none()) {
        return Ok(None);
    }

    let rows: usize = lanes.iter().map(|lane| lane.rows as usize).sum();
    let mut out = Staged {
        bytes: Vec::new(),
        words: Vec::with_capacity(2 * rows),
    };
    for (at, lane) in lanes.iter().enumerate() {
        let Some(masking) = lane.mask else {
            out.words.extend(none(lane.rows as usize));
            continue;
        };
        let extent = lane.extent();
        let origin = lane.folded.min(lane.have);
        if origin > ORIGIN_MAX {
            return Err(Fault::Ceiling {
                what: "a masked lane's committed boundary in its row's mask word",
                need: u64::from(origin),
                have: u64::from(ORIGIN_MAX),
            });
        }

        for mask in masking.masks() {
            if mask.total < extent {
                return Err(Fault::Mask {
                    lane: at as u32,
                    stated: mask.total,
                    extent,
                });
            }
        }

        if let Some(stated) = masking.stated_rows()
            && stated != lane.rows as usize
        {
            return Err(Fault::MaskRows {
                lane: at as u32,
                stated: stated as u64,
                rows: lane.rows,
            });
        }

        let buffer = lane.buffer();
        let mut lasts: Vec<u64> = (0..u64::from(lane.rows)).collect();
        for &[row, end] in lane.ends {
            if let (Ok(row), Ok(end)) = (usize::try_from(row), u64::try_from(end))
                && let Some(last) = lasts.get_mut(row)
            {
                *last = end.max(*last);
            }
        }
        for q in 0..lane.rows as usize {
            // A row reads no own row after it, whatever its bits say: its
            // columns end at its own key, or the last it states; a wide
            // lane's at the lane's last.
            let columns = if lane.wide {
                extent
            } else {
                buffer + lasts[q] + 1
            };
            let offset = u32::try_from(out.bytes.len()).map_err(|_| Fault::Ceiling {
                what: "bytes of one fire's mask plane",
                need: out.bytes.len() as u64,
                have: u64::from(u32::MAX),
            })?;
            out.words.extend([origin, offset]);
            let base = out.bytes.len();
            out.bytes.resize(base + columns as usize, 0);
            let mask = match masking {
                Masking::Extent(mask) => mask,
                Masking::Rows(masks) => &masks[q],
            };
            for span in mask.admitted(0..columns) {
                for column in span {
                    out.bytes[base + column as usize] = 1;
                }
            }
        }
    }
    Ok(Some(out))
}

#[cfg(test)]
mod tests {
    use engine::fire::{Mask, Masking};

    use super::{LaneMask, NONE, Staged, row_table, stage};
    use crate::error::Fault;

    /// A row's words are its own position, owner and mask entry, and a fire
    /// that states no mask says so in each row.
    #[test]
    fn a_rows_table_holds_its_position_its_owner_and_its_masks_entry() {
        let none = NONE as i32;
        let unmasked = row_table(&[7, 0], &[0, 1], None);
        assert_eq!(unmasked, [7, 0, none, 0, 0, 1, none, 0]);
        let staged = Staged {
            bytes: vec![1; 8],
            words: vec![5, 4, NONE, 0],
        };
        let masked = row_table(&[7, 0], &[0, 1], Some(&staged));
        assert_eq!(masked, [7, 0, 5, 4, 0, 1, none, 0]);
    }

    /// A lane with ten keys committed and two buffered, writing two rows:
    /// each row's columns are the buffer through its own key (three, then
    /// four), its words carry the boundary and where its columns start, and
    /// a row reads no own row after it. No column of the plane is a
    /// committed key, so a long committed part grows no plane.
    #[test]
    fn a_mask_speaks_of_the_keys_past_the_boundary_alone() {
        // Hides the first buffered key, admits the rest.
        let mask = Masking::Extent(Mask::new(vec![1, 3], 4));
        let lane = |mask| LaneMask {
            mask: Some(mask),
            have: 12,
            folded: 10,
            rows: 2,
            wide: false,
            ends: &[],
        };
        let staged = stage(&[lane(&mask)]).unwrap().unwrap();
        assert_eq!(staged.words, vec![10, 0, 10, 3]);
        assert_eq!(staged.bytes, vec![0, 1, 1, 0, 1, 1, 1]);
        // The same per row, its bits above the diagonal not read.
        let rows = Masking::Rows(vec![Mask::new(vec![1, 3], 4), Mask::new(vec![1, 3], 4)]);
        let staged = stage(&[lane(&rows)]).unwrap().unwrap();
        assert_eq!(staged.bytes, vec![0, 1, 1, 0, 1, 1, 1]);
        // A wide lane's rows read each other: the lane's columns, each.
        let wide = LaneMask {
            wide: true,
            ..lane(&mask)
        };
        let staged = stage(&[wide]).unwrap().unwrap();
        assert_eq!(staged.words, vec![10, 0, 10, 4]);
        assert_eq!(staged.bytes, vec![0, 1, 1, 1, 0, 1, 1, 1]);
        // A row that reads to the lane's next one: its columns end there.
        let reads_on = LaneMask {
            ends: &[[0, 1]],
            ..lane(&mask)
        };
        let staged = stage(&[reads_on]).unwrap().unwrap();
        assert_eq!(staged.words, vec![10, 0, 10, 4]);
        assert_eq!(staged.bytes, vec![0, 1, 1, 1, 0, 1, 1, 1]);
        // Its extent is its buffer and its rows, not its keys.
        let short = Masking::Extent(Mask::new(vec![0, 3], 3));
        let refused = stage(&[lane(&short)]);
        assert!(
            matches!(
                refused,
                Err(Fault::Mask {
                    stated: 3,
                    extent: 4,
                    ..
                })
            ),
            "{refused:?}"
        );
    }
}
