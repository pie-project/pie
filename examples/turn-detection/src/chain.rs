//! From the model's probabilities, chunk by chunk, to the decision a
//! duplex agent acts on, by the thresholds its meta's `turns.decode`
//! states: an event is said once two chunks together hold it, the turn's
//! grammar is kept (an eager end is confirmed, resumed or timed out), and a
//! long context is started over at a quiet moment.

use serde::{Deserialize, Serialize};

/// What a chunk is labelled, in the order the model's logits are read.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Label {
    Silent,
    Speak,
    ThirdParty,
    Taken,
    Backchannel,
    EndEager,
    Resumed,
    End,
}

use Label::{Backchannel, End, EndEager, Resumed, Silent, Speak, Taken, ThirdParty};

impl Label {
    pub const ALL: [Label; 8] = [
        Silent,
        Speak,
        ThirdParty,
        Taken,
        Backchannel,
        EndEager,
        Resumed,
        End,
    ];
    const EVENTS: std::ops::Range<usize> = 3..8;

    fn is_background(self) -> bool {
        matches!(self, Silent | Speak | ThirdParty)
    }

    fn is_voice(self) -> bool {
        matches!(self, Speak | Taken | Resumed | Backchannel)
    }

    /// What a chunk of this label is where its event is not said.
    fn background(self) -> Label {
        match self {
            End | EndEager => Silent,
            Taken | Resumed | Backchannel => Speak,
            same => same,
        }
    }
}

#[derive(Clone, Debug, Deserialize)]
pub struct Rules {
    theta: f64,
    theta_ev: f64,
    tol: usize,
    voice_rearm: Vec<Label>,
    k_confirm: u32,
    max_silent_chunks: u32,
    confirm_extra_chunks: u32,
    pub soft_reset_chunks: u32,
    pub hard_reset_chunks: u32,
    reset_quiet_chunks: u32,
}

/// Where an event was last said, and since when it has been held.
#[derive(Clone, Copy, Default)]
struct Said {
    anchor: Option<usize>,
    held: usize,
    voice_since: bool,
}

#[derive(Default)]
struct Aggregator {
    k: usize,
    prev: [f64; 8],
    said: [Said; 8],
}

impl Aggregator {
    fn step(&mut self, rules: &Rules, raw: Label, probs: &[f64; 8]) -> Label {
        let k = self.k;
        let mut best: Option<(f64, usize)> = None;
        for e in Label::EVENTS {
            let score = probs[e] + self.prev[e];
            let said = &mut self.said[e];
            let rearmed = said.voice_since && rules.voice_rearm.contains(&Label::ALL[e]);
            let open = said.anchor.is_some() && k - said.held <= rules.tol && !rearmed;
            if open {
                if probs[e] >= rules.theta_ev {
                    said.held = k;
                }
            } else if score >= rules.theta && best.is_none_or(|(b, _)| score > b) {
                best = Some((score, e));
            }
        }
        let out = match best {
            Some((_, e)) => {
                self.said[e] = Said {
                    anchor: Some(k),
                    held: k,
                    voice_since: false,
                };
                Label::ALL[e]
            }
            None => raw.background(),
        };
        if out.is_voice() {
            for said in &mut self.said {
                said.voice_since |= said.anchor.is_some_and(|a| k > a);
            }
        }
        self.prev = *probs;
        self.k += 1;
        out
    }
}

#[derive(Default)]
struct Turn {
    open: bool,
    /// An eager end awaits its confirmation.
    pending: bool,
    no_onset: u32,
    since_eager: u32,
    voice_since_commit: bool,
}

impl Turn {
    fn arm(&mut self) {
        self.pending = true;
        self.since_eager = 0;
    }

    fn commit(&mut self) -> Label {
        *self = Turn::default();
        End
    }

    fn step(&mut self, rules: &Rules, label: Label) -> Label {
        self.voice_since_commit |= label.is_voice();
        if !self.open {
            return match label {
                EndEager | End if !self.voice_since_commit => Silent,
                Taken | Resumed => {
                    (self.open, self.no_onset) = (true, 0);
                    if label == Taken { Taken } else { Speak }
                }
                EndEager => {
                    self.open = true;
                    self.arm();
                    EndEager
                }
                End => self.commit(),
                other => other,
            };
        }
        if self.pending {
            if label.is_voice() {
                (self.pending, self.no_onset) = (false, 0);
                return Resumed;
            }
            if label == End {
                return self.commit();
            }
            self.since_eager += 1;
            self.no_onset += 1;
            if self.since_eager >= rules.k_confirm + rules.confirm_extra_chunks {
                return self.commit();
            }
            return if label == EndEager { Silent } else { label };
        }
        match label {
            EndEager => self.arm(),
            End => return self.commit(),
            _ if label.is_voice() => {
                self.no_onset = 0;
                return Speak;
            }
            _ => {
                self.no_onset += 1;
                if rules.max_silent_chunks > 0 && self.no_onset >= rules.max_silent_chunks {
                    return self.commit();
                }
            }
        }
        label
    }
}

/// The chain over a session, its context's length counted with it.
pub struct Chain {
    rules: Rules,
    aggregator: Aggregator,
    turn: Turn,
    no_onset: u32,
    /// The chunks the model's context holds.
    pub context: u32,
    background: Label,
}

impl Chain {
    pub fn new(rules: Rules) -> Chain {
        Chain {
            rules,
            aggregator: Aggregator::default(),
            turn: Turn::default(),
            no_onset: 0,
            context: 0,
            background: Silent,
        }
    }

    /// The decision for a chunk labelled `raw` of `probs`, and the
    /// background label a new context starts by, where one is due after it.
    pub fn step(&mut self, raw: Label, probs: &[f64; 8]) -> (Label, Option<Label>) {
        let said = self.aggregator.step(&self.rules, raw, probs);
        let event = self.turn.step(&self.rules, said);
        self.no_onset = match event {
            End => 0,
            voiced if voiced.is_voice() => 0,
            _ => self.no_onset + 1,
        };
        if raw.is_background() {
            self.background = raw;
        }
        self.context += 1;
        let quiet = self.context > self.rules.soft_reset_chunks
            && !self.turn.open
            && self.no_onset >= self.rules.reset_quiet_chunks;
        if !quiet && self.context < self.rules.hard_reset_chunks {
            return (event, None);
        }
        self.context = 0;
        if !self.turn.open {
            self.aggregator = Aggregator::default();
            self.turn = Turn::default();
        }
        (event, Some(self.background))
    }
}
