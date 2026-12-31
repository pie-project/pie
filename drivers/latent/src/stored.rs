//! An edit's sequence read a pass at a time over one state: its prompt's
//! runs of text and its references where they stand between them, in their
//! own order, each read once; every step then draws the picture over them.
//!
//! A model states the reading it reads one so in (`reference.reading`),
//! beside `denoise`, whose lanes keep a state. A row reads what the passes
//! before its own stored, so what each row attends is the order alone: a text
//! row what stands before it, a picture's what stands before the picture and
//! the picture. A text row's position is its place, a picture's rows are all
//! at the place it stands at, and the text goes on past its longer side, in
//! latents. The steps write the picture's rows in the same slots, one after
//! another, and read none past them.

use compat::ApiError;
use inferlet::latent::prelude::*;
use serde_json::Value;

use crate::{Encoded, Failed, lane, on, once, reference};

/// The reading an edit's sequence is read in, where the model states one.
pub fn reading(meta: &Value) -> Option<&str> {
    meta.pointer("/reference/reading").and_then(Value::as_str)
}

/// A piece of the sequence before the picture drawn: rows `from..to` of what
/// the text encoder read out, or reference `k` of `height` x `width`
/// latents.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Piece {
    Text { from: u32, to: u32 },
    Picture { k: usize, height: u32, width: u32 },
}

/// Where a piece stands: its first slot, the slots it takes, and its first
/// row's position.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Stands {
    piece: Piece,
    slot: u32,
    rows: u32,
    position: u32,
}

/// The sequence of `rows` rows of text, the first `drop` not read, whose
/// pictures' runs (`runs`, each `from..to`) give way to references of
/// `sides` latents: each piece where it stands, and the slots and the
/// position the picture drawn begins at.
fn laid(
    rows: u32,
    drop: u32,
    runs: &[(u32, u32)],
    sides: &[(u32, u32)],
) -> (Vec<Stands>, u32, u32) {
    let (mut out, mut slot, mut position) = (Vec::new(), 0, 0);
    let mut from = drop;
    for (k, (&(start, end), &(height, width))) in runs.iter().zip(sides).enumerate() {
        for piece in [
            Piece::Text { from, to: start },
            Piece::Picture { k, height, width },
        ] {
            let (rows, span) = piece.extent();
            if rows > 0 {
                out.push(Stands {
                    piece,
                    slot,
                    rows,
                    position,
                });
            }
            (slot, position) = (slot + rows, position + span);
        }
        from = end;
    }
    let piece = Piece::Text { from, to: rows };
    let (rows, span) = piece.extent();
    if rows > 0 {
        out.push(Stands {
            piece,
            slot,
            rows,
            position,
        });
    }
    (out, slot + rows, position + span)
}

impl Piece {
    /// Its rows, and how far the text's positions go on past it.
    fn extent(self) -> (u32, u32) {
        match self {
            Piece::Text { from, to } => (to - from, to - from),
            Piece::Picture { height, width, .. } => (height * width, height.max(width)),
        }
    }
}

/// What the steps draw over: a prompt's sequence, read.
pub struct Stored {
    pub set: WorkingSet,
    /// The slots before the picture drawn's: those it holds, and a timestep's
    /// where each step writes one.
    pub slots: u32,
    /// The position of the picture drawn, every row's; none where a row's is
    /// its own slot.
    pub position: Option<u32>,
}

/// The slots a sequence takes before the picture drawn: its prompt's text
/// (`encoded`) and its references, of `sides` latents (`(height, width)`).
pub fn slots(encoded: &Encoded, drop: u32, sides: &[(u32, u32)]) -> u32 {
    laid(encoded.rows, drop, &encoded.runs, sides).1
}

/// Reads `encoded`'s sequence on `pipe` in `reading`, its references `latents` of `sides`.
pub fn read(
    pipe: &Pipeline,
    reading: &str,
    encoded: &Encoded,
    drop: u32,
    latents: &[Channel],
    sides: &[(u32, u32)],
) -> std::result::Result<Stored, Failed> {
    let text = lane(reading, "context")?;
    let width = (text.inputs.iter())
        .find(|i| i.name == "context")
        .map(|i| i.width)
        .ok_or("a stored sequence's `context` lane reads no `context`")?;
    let (pieces, slots, position) = laid(encoded.rows, drop, &encoded.runs, sides);
    let set = WorkingSet::new();
    let hidden = encoded.hidden;
    for stands in pieces {
        let rows = stands.rows;
        let pass = ForwardPass::new();
        let positions: Vec<u32> = match stands.piece {
            Piece::Text { from, .. } => {
                on(&pass, 0, reading, "context")?;
                let read = once([rows, width]);
                pass.input(0, "context", &read)?;
                pass.prologue(move || {
                    read.put(gather(hidden.read(), &iota(rows) + from));
                });
                pass.input(0, "timestep", &Channel::from([0f32]))?;
                pass.epilogue(move || {
                    read.take();
                });
                (stands.position..stands.position + rows).collect()
            }
            Piece::Picture { k, .. } => {
                on(&pass, 0, reading, reference::STREAM)?;
                pass.input(0, "latents", &latents[k])?;
                pass.input(0, "timestep", &Channel::from([0f32]))?;
                pass.epilogue(move || {});
                vec![stands.position; rows as usize]
            }
        };
        // (no row here is a word: a lane over a state lays its rows as ids)
        pass.embed(
            &Channel::from(vec![0i32; rows as usize]),
            &Channel::from([0u32, rows]),
        )?;
        pass.state(
            &[&set],
            StateGeometry {
                positions: Some(&Channel::from(positions)),
                ..StateGeometry::folding()
            },
        )?;
        pass.submit(pipe)?;
    }
    Ok(Stored {
        set,
        slots,
        position: Some(position),
    })
}

/// The refusal of an edit whose sequence, `stored` slots of its prompt and
/// its `pictures` references and `drawn` of the picture asked, passes the
/// `seat` tokens a sequence holds here (0: unbounded), `each` the slots its
/// widest reference takes.
pub fn refusal(
    stored: u32,
    drawn: u32,
    seat: u32,
    (pictures, each): (u32, u32),
) -> Option<ApiError> {
    let whole = stored + drawn;
    if seat == 0 || whole <= seat {
        return None;
    }
    let over = (whole - seat).div_ceil(each.max(1));
    let fewer = match pictures.checked_sub(over) {
        Some(most @ 1..) => format!("send at most {most} of the {pictures} pictures, "),
        _ => String::new(),
    };
    Some(ApiError::openai(
        format!(
            "this edit reads {stored} tokens of its prompt and pictures and draws {drawn}, \
             {whole} in all; a sequence holds at most {seat} here: {fewer}ask for a smaller \
             `size`, or serve it with `[engine] max_context` {whole}"
        ),
        Some("image"),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two references in a prompt of 30 rows, 14 of them its template's: each
    /// piece's slots follow the one before, a picture's place is one position
    /// and the text goes on past its longer side, as diffusers' QwenImage21Rope
    /// counts them.
    #[test]
    fn a_sequence_places_its_pictures_where_they_stand_in_its_text() {
        let (pieces, slots, position) = laid(30, 14, &[(18, 20), (23, 26)], &[(4, 6), (8, 2)]);
        let at: Vec<_> = pieces
            .iter()
            .map(|s| (s.slot, s.rows, s.position))
            .collect();
        assert_eq!(
            at,
            [
                (0, 4, 0),
                (4, 24, 4),
                (28, 3, 10),
                (31, 16, 13),
                (47, 4, 21)
            ]
        );
        assert_eq!((slots, position), (51, 25));
        assert_eq!(pieces[4].piece, Piece::Text { from: 26, to: 30 });
        // a picture last in its prompt leaves no empty pass
        assert_eq!(laid(20, 14, &[(18, 20)], &[(4, 6)]).0.len(), 2);
    }

    #[test]
    fn a_sequence_past_its_seat_names_the_pictures_that_fit() {
        assert!(refusal(4200, 4096, 9216, (1, 4096)).is_none());
        let said = refusal(12400, 4096, 9216, (3, 4096)).expect("refused");
        assert!(said.message().contains("at most 1 of the 3 pictures"));
        assert!(said.message().contains("`[engine] max_context` 16496"));
        let said = refusal(4200, 4096, 4096, (1, 4096)).expect("refused");
        assert!(!said.message().contains("send at most"));
    }
}
