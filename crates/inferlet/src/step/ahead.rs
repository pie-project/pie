//! A prompt whose pictures stand ahead of its text: of a model that reads
//! them in cross layers alone, a sequence holds every picture's rows first,
//! each picture a lane of its own, then the text's, on the stream `seeing`.
//! A text row's first key is past the pictures; the last picture row it
//! reads is that of the picture before it.

use super::{AHEAD, Kept, LaneInputs};
use crate::eta::prelude::*;
use crate::media;

/// Where each row of a prompt goes.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
struct Laid {
    /// The pictures' rows, all of them.
    pictures: u32,
    /// Each picture's rows' positions: its blocks', where the text before it
    /// ends (the host lays the grid from there), its last row's, past its
    /// longer side.
    places: Vec<Vec<u32>>,
    /// The prompt's tokens that are text, in order: where each stands in it.
    text: Vec<u32>,
    /// What takes each text row's slot to its position.
    shift: Vec<i32>,
    /// The last picture row each text row reads, 0 where it reads none.
    last: Vec<i32>,
}

impl Laid {
    /// Of a prompt of `tokens`, each of `runs` a picture's first row in it
    /// and its blocks' `(rows, columns)`, one row more after them.
    fn of(tokens: u32, runs: &[(u32, u32, u32)]) -> Result<Laid> {
        let rows = |&(_, h, w): &(u32, u32, u32)| h * w + 1;
        let pictures: u32 = runs.iter().map(rows).sum();
        let mut laid = Laid {
            pictures,
            ..Laid::default()
        };
        let (mut row, mut position, mut seen) = (0u32, 0u32, 0u32);
        let mut runs = runs.iter().peekable();
        while row < tokens {
            let Some(run) = runs.next_if(|run| run.0 == row) else {
                laid.shift
                    .push(position as i32 - (pictures as i32 + laid.text.len() as i32));
                laid.last.push(seen.saturating_sub(1) as i32);
                laid.text.push(row);
                (row, position) = (row + 1, position + 1);
                continue;
            };
            let end = position + run.1.max(run.2);
            let mut places = vec![position; rows(run) as usize];
            places[rows(run) as usize - 1] = end;
            laid.places.push(places);
            (row, position, seen) = (row + rows(run), end, seen + rows(run));
        }
        if runs.next().is_some() || row != tokens || laid.text.is_empty() {
            return Err("a picture does not lie within the prompt".into());
        }
        Ok(laid)
    }
}

/// A prompt laid so: its rows in the order its sequence holds them, the set
/// that holds the pictures' already, and what binds the text's inputs.
pub struct Ahead {
    pub tokens: Vec<u32>,
    pub kept: Kept,
    pub inputs: LaneInputs,
}

/// Reads `images`, each at its row `at` of `tokens`, on `pipe`, a fire each
/// and [`AHEAD`] of them on their way at most, and answers the prompt they
/// stand ahead of.
///
/// # Errors
///
/// A picture past the prompt, one of a model that lays no row after its
/// blocks, or a fire the host refuses.
pub async fn ahead(
    pipe: &Pipeline,
    tokens: &[u32],
    images: &[media::Picture],
    at: &[u32],
) -> Result<Ahead> {
    let mut runs = Vec::new();
    for (picture, &at) in images.iter().zip(at) {
        let media::Picture::Still(image) = picture else {
            return Err("this model reads each picture as one still".into());
        };
        let grid = image.grid();
        if grid.h * grid.w + 1 != image.token_count() {
            return Err("this model lays no row after a picture's blocks".into());
        }
        runs.push((at, grid.h, grid.w));
    }
    let mut laid = Laid::of(tokens.len() as u32, &runs)?;
    // Past a picture placed by its grid, a row's position runs behind its slot.
    let behind = |picture: &media::Picture| match picture {
        media::Picture::Still(image) => image.token_count().saturating_sub(image.position_span()),
        media::Picture::Stills(_) => 0,
    };
    let behind = images.iter().map(behind).sum::<u32>() as i32;
    laid.shift.iter_mut().for_each(|shift| *shift += behind);
    super::prompt_fits(tokens.len())?;

    // No token tells which picture was read: the set is this request's own.
    let ws = WorkingSet::new();
    let mut held: Vec<u32> = Vec::new();
    let mut flying = std::collections::VecDeque::with_capacity(AHEAD);
    for ((picture, places), &at) in images.iter().zip(&laid.places).zip(at) {
        let rows = places.len() as u32;
        let ids = &tokens[at as usize..(at + rows) as usize];
        held.extend_from_slice(ids);
        let ids: Vec<i32> = ids.iter().map(|&id| id as i32).collect();
        let fwd = ForwardPass::new();
        fwd.embed(&Channel::from(ids), &Channel::from([0u32, rows]))?;
        let span = picture.span();
        fwd.media(
            0,
            &[media::At {
                token_offset: 0,
                span,
            }],
        )?;
        let positions = Channel::from(places.clone());
        fwd.state(
            &[&ws],
            StateGeometry {
                positions: Some(&positions),
                ..StateGeometry::folding()
            },
        )?;
        // A fire with nothing to draw still runs a stage.
        let done = Channel::new([1], dtype::u32);
        fwd.epilogue(move || done.put(iota(1)));
        fwd.submit(pipe).context("a picture's rows")?;
        // The pass is let go of once it ran, and its rows with it.
        fwd.release_on_drop();
        flying.push_back((fwd, done));
        if flying.len() == AHEAD
            && let Some((_ran, done)) = flying.pop_front()
        {
            done.take_host::<Vec<u32>>().await?;
        }
    }
    held.extend(laid.text.iter().map(|&row| tokens[row as usize]));

    let pictures = laid.pictures;
    let bind = move |fwd: &ForwardPass, lane: u32, start: u32, rows: u32| -> Result<()> {
        fwd.switch(lane, "stream", "seeing")?;
        // A row past the prompt's reads on as its last does.
        let column = |of: &[i32]| -> Channel {
            let from = (start - pictures) as usize;
            let end = of.last().copied().unwrap_or(0);
            let row = |i: usize| of.get(i).copied().unwrap_or(end);
            let rows: Vec<i32> = (from..from + rows as usize).map(row).collect();
            Channel::from_shaped([rows.len() as u32, 1], rows)
        };
        fwd.input(
            lane,
            "memory_rows",
            &Channel::from_shaped([rows, 1], vec![pictures as i32; rows as usize]),
        )?;
        fwd.input(lane, "memory_last", &column(&laid.last))?;
        fwd.input(lane, "shift", &column(&laid.shift))
    };
    Ok(Ahead {
        tokens: held,
        kept: Kept {
            ws: std::rc::Rc::new(ws),
            rows: pictures,
        },
        inputs: std::rc::Rc::new(bind),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// As MOSS-VL's `compute_vision_position_ids` places them: `a`, a 1 x 2
    /// picture and its token, `b`, a 2 x 1 one and its token, `c`.
    #[test]
    fn a_picture_takes_as_many_positions_as_its_longer_side() {
        let laid = Laid::of(10, &[(1, 1, 2), (6, 2, 1)]).unwrap();
        assert_eq!(laid.pictures, 6);
        assert_eq!(laid.places, [[1, 1, 3], [5, 5, 7]]);
        assert_eq!(laid.text, [0, 4, 5, 9]);
        let at = |i: usize| laid.shift[i] + 6 + i as i32;
        assert_eq!((0..4).map(at).collect::<Vec<_>>(), [0, 3, 4, 7]);
        assert_eq!(laid.last, [0, 2, 2, 5]);
        assert!(Laid::of(3, &[(1, 1, 2)]).is_err());
    }
}
