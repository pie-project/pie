//! What the client is sent of a reply, and when: its audio as it falls due,
//! and each event with the audio it belongs to, so a client is told nothing
//! it could not have heard. The clock is the audio the client has sent.

use std::collections::VecDeque;

/// The seconds a piece of audio lasts, and those it goes out ahead of its
/// time.
const PIECE: f64 = 0.32;
const LEAD: f64 = 0.1;

pub struct Playout<T> {
    pub rate: u32,
    /// The conversation's seconds.
    pub now: f64,
    /// The sample the audio scheduled ends at.
    end: u64,
    queue: VecDeque<(Option<f64>, Out<T>)>,
}

/// An event, or samples of `T`'s.
#[derive(Debug, PartialEq)]
pub enum Out<T> {
    Tell(T),
    Audio(Vec<f32>),
}

impl<T> Playout<T> {
    #[must_use]
    pub fn new(rate: u32) -> Playout<T> {
        Playout {
            rate,
            now: 0.0,
            end: 0,
            queue: VecDeque::new(),
        }
    }

    /// When the audio scheduled ends.
    #[must_use]
    pub fn end(&self) -> f64 {
        self.end as f64 / f64::from(self.rate)
    }

    #[must_use]
    pub fn playing(&self) -> bool {
        self.end() > self.now
    }

    /// Nothing is left to send or to hear.
    #[must_use]
    pub fn done(&self) -> bool {
        self.queue.is_empty() && !self.playing()
    }

    /// Nothing has been scheduled yet.
    #[must_use]
    pub fn unused(&self) -> bool {
        self.queue.is_empty() && self.end == 0
    }

    /// `samples` behind what is scheduled; answers when they start.
    pub fn audio(&mut self, samples: &[f32]) -> f64 {
        let rate = f64::from(self.rate);
        let start = self.end.max((self.now * rate) as u64);
        let piece = (PIECE * rate) as usize;
        for (i, part) in samples.chunks(piece.max(1)).enumerate() {
            let due = (start + (i * piece) as u64) as f64 / rate;
            self.queue.push_back((Some(due), Out::Audio(part.to_vec())));
        }
        self.end = start + samples.len() as u64;
        start as f64 / rate
    }

    /// `event`, once all before it has gone out.
    pub fn tell(&mut self, event: T) {
        self.queue.push_back((None, Out::Tell(event)));
    }

    /// The next to go out now.
    pub fn pop(&mut self) -> Option<Out<T>> {
        let due = self.queue.front()?.0;
        if due.is_some_and(|due| due - LEAD > self.now) {
            return None;
        }
        self.queue.pop_front().map(|(_, out)| out)
    }

    /// Nothing more of what is queued goes out.
    pub fn stop(&mut self) {
        self.queue.clear();
        self.end = self.end.min((self.now * f64::from(self.rate)) as u64);
    }
}
