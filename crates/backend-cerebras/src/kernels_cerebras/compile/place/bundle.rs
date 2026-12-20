//! The bundle router: wires that travel together (a row stream's gap, a unit's K / V links) laid
//! as one staircase. Every wire is a Z (leg, turn, leg), the turns ordered so no two wires of the
//! bundle cross or share a PE.

use crate::kernels_cerebras::compile::floor::Coord;
use crate::kernels_cerebras::compile::floorplan::stream::StreamUnit;

/// Where a Z turns: a column (the wire runs along its source's row, down or up that column,
/// along its sink's row) or a row (down or up its source's column, along that row, down or up
/// its sink's column).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Turn {
    Column(u32),
    Row(u32),
}

/// `from ..= to`, either way.
fn line(from: u32, to: u32) -> Box<dyn Iterator<Item = u32>> {
    if from <= to {
        Box::new(from..=to)
    } else {
        Box::new((to..=from).rev())
    }
}

/// The Z from `src` to `dst` turning at `turn`: every PE on its way, its ends included.
#[must_use]
pub fn z(src: Coord, dst: Coord, turn: Turn) -> Vec<Coord> {
    let mut pts = Vec::new();
    match turn {
        Turn::Column(t) => {
            pts.extend(line(src.x, t).map(|x| Coord::new(x, src.y)));
            pts.extend(line(src.y, dst.y).skip(1).map(|y| Coord::new(t, y)));
            pts.extend(line(t, dst.x).skip(1).map(|x| Coord::new(x, dst.y)));
        }
        Turn::Row(t) => {
            pts.extend(line(src.y, t).map(|y| Coord::new(src.x, y)));
            pts.extend(line(src.x, dst.x).skip(1).map(|x| Coord::new(x, t)));
            pts.extend(line(t, dst.y).skip(1).map(|y| Coord::new(dst.x, y)));
        }
    }
    pts
}

/// Row `j`'s turn in the row stream's gap from unit `a` to unit `b` (`py` rows): none on `b`'s
/// rows, else a column beside `b`, ordered so the staircase does not cross itself.
#[must_use]
pub fn gap_turn(a: &StreamUnit, b: &StreamUnit, py: u32, j: u32) -> Turn {
    if a.y == b.y {
        return Turn::Column(b.x);
    }
    let down = b.y > a.y;
    let west = b.x < a.x;
    Turn::Column(match (down, west) {
        (true, true) => b.x + 1 + j,
        (true, false) => b.x.saturating_sub(1 + j),
        (false, true) => b.x + py - j,
        (false, false) => b.x.saturating_sub(py - j),
    })
}

/// Row `j`'s wire in the gap from unit `a` to unit `b`: from `a`'s CX root `j` to `b`'s.
#[must_use]
pub fn gap(a: &StreamUnit, b: &StreamUnit, py: u32, j: u32) -> Vec<Coord> {
    z(a.cx(j), b.cx(j), gap_turn(a, b, py, j))
}

/// A head's link from its unit's head root `top` to its K / V column's root, turning on
/// `turn` (its head's own row, below the block's units), or straight down where the root is
/// below the head root.
#[must_use]
pub fn kv_link(top: Coord, root: Coord, turn: u32) -> Vec<Coord> {
    let t = if top.x == root.x {
        root.y
    } else {
        turn.min(root.y)
    };
    z(top, root, Turn::Row(t))
}
