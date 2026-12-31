//! The model's own side of a watched stream: a room of rows held ahead of
//! the text for frames, each frame read into it as it comes, the text read
//! on after it. The room is held by blank frames, which no token reads: a
//! sequence reads no row past one never written.

use super::draw::SOME;
use super::stream::{Rows, Stream};
use inferlet::Result;
use inferlet::eta::prelude::*;
use inferlet::media::{self, Picture};
use std::collections::VecDeque;

/// A blank's side in pixels: the first the load reads and the room holds
/// several of. A pass with a picture takes a step of its own, and other
/// requests' steps go between: the fewer blanks, the sooner the room is laid
/// beside them.
const BLANKS: [u32; 2] = [896, 448];
/// The rows held where none are stated, at most: a session is greeted once
/// its room is laid, and a long context's takes over a minute.
const ROOM: u32 = 24_576;
/// Fires on their way at most, and the text rows one takes.
const AHEAD: usize = 8;
const PREFILL: usize = 512;

/// The fires on their way, each beside what says it ran: a pass that is let go
/// of forgets its channels, so it is held until they are taken.
type Flying = VecDeque<(ForwardPass, Channel)>;

pub struct Net {
    ws: WorkingSet,
    pipe: Pipeline,
    /// The token of a frame's rows.
    pad: u32,
    /// What holds the room until frames do.
    blank: Picture,
    pub room: u32,
    /// The rows of text past the room.
    pub text: usize,
    /// The frames and the text rows of the stream read so far.
    frames: usize,
    rows: usize,
}

/// A white still, `side` pixels both ways.
fn blank(side: u32) -> Result<Picture> {
    let white = vec![255; (side * side * 3) as usize];
    let frames = media::Frames::from_rgb8(&white, side, side, 1, 0.0)?;
    Ok(Picture::from(media::Image::from_frames(&frames)?))
}

impl Net {
    /// `room` rows for frames of a sequence of `most` (or the whole blanks
    /// that fit in them), to be laid ([`Self::lay`]) before anything is read.
    ///
    /// # Errors
    /// They hold no blank.
    pub fn new(pad: u32, room: Option<u32>, most: u32) -> Result<Net> {
        let asked = room.unwrap_or((most / 4 * 3).min(ROOM)).min(most);
        let largest = match inferlet::model::max_picture_blocks() {
            0 => u32::MAX,
            blocks => blocks,
        };
        let [wide, small] = BLANKS;
        let blank = match blank(wide) {
            Ok(blank) if blank.rows() <= largest.min(asked / 4) => blank,
            _ => blank(small)?,
        };
        let rows = blank.rows();
        let blanks = asked / rows;
        let room = blanks * rows;
        if blanks == 0 || room == most {
            return Err(format!(
                "a room of {room} rows for frames, of a context of {most}, holds none or leaves \
                 no text: state `video.room`, or raise `[engine] max_context`"
            ));
        }
        Ok(Net {
            ws: WorkingSet::new(),
            pipe: Pipeline::new(),
            pad,
            blank,
            room,
            text: (most - room) as usize,
            frames: 0,
            rows: 0,
        })
    }

    /// Lays the room.
    ///
    /// # Errors
    /// A fire the host refuses.
    pub async fn lay(&self) -> Result<()> {
        let mut flying = Flying::new();
        for at in (0..self.room).step_by(self.blank.rows() as usize) {
            self.see(&self.blank, at, 0, &mut flying).await?;
        }
        self.land(flying).await
    }

    /// Forgets what was read: the next stream is read from its start, over it.
    pub fn afresh(&mut self) {
        (self.frames, self.rows) = (0, 0);
    }

    /// Reads what `stream` holds past what was read but its last row, which
    /// [`Self::read`] is left to score after.
    ///
    /// # Errors
    /// A fire the host refuses.
    pub async fn catch_up(&mut self, stream: &Stream, pictures: &VecDeque<Picture>) -> Result<()> {
        let mut flying = self.shown(stream, pictures).await?;
        let whole = stream.rows().tokens.len();
        while whole - self.rows > 1 {
            let n = (whole - self.rows - 1).min(PREFILL);
            let pass = self.text(stream.rows(), n)?;
            self.fly(pass, &mut flying).await?;
        }
        self.land(flying).await
    }

    /// Reads what `stream` holds past what was read, `pictures` its frames,
    /// and answers the scores after its last row: of the likeliest tokens, or
    /// (`all`) of every one.
    ///
    /// # Errors
    /// A fire the host refuses.
    pub async fn read(
        &mut self,
        stream: &Stream,
        pictures: &VecDeque<Picture>,
        all: bool,
    ) -> Result<Vec<(u32, f32)>> {
        if stream.rows().tokens.len() - self.rows > PREFILL {
            self.catch_up(stream, pictures).await?;
        }
        let flying = self.shown(stream, pictures).await?;
        let left = stream.rows().tokens.len() - self.rows;
        let pass = self.text(stream.rows(), left)?;
        pass.readout(&Channel::from([left as u32 - 1]))?;
        let vocab = inferlet::model::output_vocab_size();
        let scores = Channel::new([if all { vocab } else { SOME }], dtype::f32);
        let ids = (!all).then(|| Channel::new([SOME], dtype::i32));
        pass.epilogue(move || {
            let row = reshape(intrinsics::output(0, "logits"), [vocab]);
            let row = cast(row, dtype::f32);
            match ids {
                Some(ids) => {
                    let (top, at) = top_k(row, SOME);
                    scores.put(top);
                    ids.put(cast(at, dtype::i32));
                }
                None => scores.put(row),
            }
        });
        pass.submit(&self.pipe).context("the stream's text")?;
        self.land(flying).await?;
        // (`pass` holds both until here)
        let scores = scores.take_host::<Vec<f32>>().await?;
        Ok(match ids {
            Some(ids) => {
                let ids = ids.take_host::<Vec<i32>>().await?;
                ids.into_iter().map(|id| id as u32).zip(scores).collect()
            }
            None => (0..).zip(scores).collect(),
        })
    }

    /// The frames of `stream` not read yet, on their way into the room.
    async fn shown(&mut self, stream: &Stream, pictures: &VecDeque<Picture>) -> Result<Flying> {
        let mut flying = Flying::new();
        for (place, picture) in stream.frames().iter().zip(pictures).skip(self.frames) {
            self.see(picture, place.first, place.position, &mut flying)
                .await?;
        }
        self.frames = stream.frames().len();
        Ok(flying)
    }

    /// `picture`'s rows at slots `at..`, its grid from `position`.
    async fn see(
        &self,
        picture: &Picture,
        at: u32,
        position: u32,
        flying: &mut Flying,
    ) -> Result<()> {
        let Picture::Still(image) = picture else {
            return Err("this model reads each frame as one still".into());
        };
        let (rows, grid) = (image.token_count(), image.grid());
        let mut places = vec![position; rows as usize];
        if let Some(last) = places.last_mut() {
            *last = position + grid.h.max(grid.w);
        }
        let pass = ForwardPass::new();
        pass.release_on_drop();
        pass.retractable()?;
        let tokens = Channel::from(vec![self.pad as i32; rows as usize]);
        pass.embed(&tokens, &Channel::from([0u32, rows]))?;
        let span = picture.span();
        pass.media(
            0,
            &[media::At {
                token_offset: 0,
                span,
            }],
        )?;
        self.seat(&pass, places, at)?;
        self.fly(pass, flying).await
    }

    /// Sends `pass`, which draws nothing, and takes the oldest fire back where
    /// [`AHEAD`] are on their way.
    async fn fly(&self, pass: ForwardPass, flying: &mut Flying) -> Result<()> {
        // A fire with nothing to draw still runs a stage.
        let done = Channel::new([1], dtype::u32);
        pass.epilogue(move || done.put(iota(1)));
        pass.submit(&self.pipe).context("the stream's rows")?;
        flying.push_back((pass, done));
        if flying.len() == AHEAD
            && let Some((_ran, done)) = flying.pop_front()
        {
            done.take_host::<Vec<u32>>().await?;
        }
        Ok(())
    }

    async fn land(&self, flying: Flying) -> Result<()> {
        for (_ran, done) in flying {
            done.take_host::<Vec<u32>>().await?;
        }
        Ok(())
    }

    fn seat(&self, pass: &ForwardPass, places: Vec<u32>, at: u32) -> Result<()> {
        let end = at + places.len() as u32;
        let (positions, slots) = (Channel::from(places), Channel::from_iter(at..end));
        let geometry = StateGeometry {
            positions: Some(&positions),
            slots: Some(&slots),
            ..StateGeometry::default()
        };
        pass.state(&[&self.ws], geometry)
    }

    /// A pass over the next `n` rows of `rows`, for its caller to end and send.
    fn text(&mut self, rows: &Rows, n: usize) -> Result<ForwardPass> {
        let of = self.rows..self.rows + n;
        let lane = n as u32;
        let pass = ForwardPass::new();
        pass.release_on_drop();
        pass.retractable()?;
        let tokens = Channel::from_iter(rows.tokens[of.clone()].iter().map(|&t| t as i32));
        pass.embed(&tokens, &Channel::from([0u32, lane]))?;
        pass.switch(0, "stream", "seeing")?;
        let column = |of: Vec<i32>| Channel::from_shaped([lane, 1], of);
        pass.input(0, "memory_rows", &column(vec![self.room as i32; n]))?;
        pass.input(0, "memory_last", &column(rows.last[of.clone()].to_vec()))?;
        // (each row's position is stated as it is)
        pass.input(0, "shift", &column(vec![0; n]))?;
        let at = self.room + self.rows as u32;
        self.seat(&pass, rows.positions[of].to_vec(), at)?;
        self.rows += n;
        Ok(pass)
    }
}
