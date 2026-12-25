//! From the detector's labels to a conversation's turns: when the turn that
//! begins began, and what a label means by whether the assistant speaks.

use compat::detect::Label;

/// What a chunk makes of the user's turn.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Turn {
    /// The user takes the floor, speaking since chunk `from`.
    Start {
        from: u64,
    },
    /// They seem to be done.
    Eager,
    /// They went on.
    Resumed,
    End,
}

/// The turns of one conversation, a chunk's label at a time.
pub struct Turns {
    /// The chunks without speech that end a turn the labels do not end.
    timeout: u32,
    open: bool,
    /// The turn's end is announced and not confirmed.
    eager: bool,
    silent: u32,
    /// The first chunk of the speech going on, and of the latest since the
    /// last turn's end.
    speech: Option<u64>,
    latest: Option<u64>,
    /// The first chunk after the last turn.
    after: u64,
}

impl Turns {
    #[must_use]
    pub fn new(timeout: u32) -> Turns {
        Turns {
            timeout,
            open: false,
            eager: false,
            silent: 0,
            speech: None,
            latest: None,
            after: 0,
        }
    }

    /// The first chunk a turn may still begin at, once chunk `k` is read.
    #[must_use]
    pub fn oldest(&self, k: u64) -> u64 {
        self.latest.unwrap_or(k + 1).max(self.after)
    }

    /// Chunk `k` is labelled `label`, the assistant `playing` or not.
    pub fn step(&mut self, k: u64, label: Label, playing: bool) -> Vec<Turn> {
        let mut turns = Vec::new();
        if label.is_voice() {
            self.speech = self.speech.or(Some(k));
            (self.latest, self.silent) = (self.speech, 0);
        } else {
            (self.speech, self.silent) = (None, self.silent + 1);
        }
        if !self.open {
            let starts = match label {
                Label::Taken => true,
                // "Mm-hm" to one who is not speaking takes the turn.
                Label::Backchannel => !playing,
                // Its beginning was missed: it began with the latest speech.
                Label::EndEager | Label::Resumed | Label::End => self.latest.is_some(),
                _ => false,
            };
            if starts {
                self.open = true;
                let from = self.latest.unwrap_or(k).max(self.after);
                turns.push(Turn::Start { from });
            }
        }
        if self.open {
            match label {
                Label::EndEager if !self.eager => {
                    self.eager = true;
                    turns.push(Turn::Eager);
                }
                Label::Resumed if self.eager => {
                    self.eager = false;
                    turns.push(Turn::Resumed);
                }
                Label::End => turns.push(self.end(k)),
                _ if !self.eager && self.timeout > 0 && self.silent >= self.timeout => {
                    turns.push(self.end(k));
                }
                _ => {}
            }
        }
        turns
    }

    fn end(&mut self, k: u64) -> Turn {
        *self = Turns {
            after: k + 1,
            ..Turns::new(self.timeout)
        };
        Turn::End
    }

    /// The detector's context started over: an open turn goes on.
    pub fn restarted(&mut self) {
        if !self.open {
            self.latest = None;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use Label::*;

    fn turns(labels: &[(Label, bool)]) -> Vec<(usize, Turn)> {
        let mut turns = Turns::new(3);
        (labels.iter().enumerate())
            .flat_map(|(k, &(label, playing))| {
                let step = turns.step(k as u64, label, playing);
                step.into_iter().map(move |turn| (k, turn))
            })
            .collect()
    }

    #[test]
    fn a_turn_begins_with_its_speech_and_ends_once() {
        let said = [Speak, Taken, EndEager, Resumed, EndEager, End, Silent].map(|l| (l, false));
        let start = Turn::Start { from: 0 };
        let all = [
            (1, start),
            (2, Turn::Eager),
            (3, Turn::Resumed),
            (4, Turn::Eager),
            (5, Turn::End),
        ];
        assert_eq!(turns(&said), all);
        // A backchannel takes the turn of one who is silent alone, and ends
        // by the silence after it; a missed beginning is found again.
        assert_eq!(turns(&[(Backchannel, true)]), []);
        let quiet = [
            (Backchannel, false),
            (Silent, false),
            (Silent, false),
            (Silent, false),
        ];
        assert_eq!(turns(&quiet), [(0, start), (3, Turn::End)]);
        let missed = [(Silent, false), (Speak, false), (End, false)];
        let start = Turn::Start { from: 1 };
        assert_eq!(turns(&missed), [(2, start), (2, Turn::End)]);
    }
}
