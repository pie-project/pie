//! Frames out to the gateway, and what lets it continue a turn whose worker
//! was lost.
//!
//! On a continuable input (an HTTP route's) each frame carries, under
//! `continuation`, the tokens it covers since the frame before, and the
//! first frame the response id; the gateway keeps them and takes them off
//! before the client sees the frame. A run that continues a turn appends
//! those tokens to its prompt and drops the frames the client already has.

use inferlet_wire::{Continuation, Frame};
use serde_json::json;

/// Plain state: what the frames so far have covered and named.
pub struct Relay {
    continuable: bool,
    opened: bool,
    /// The frames a continued run still drops: those the client has.
    muted: usize,
    pending: Vec<u32>,
    short_id: String,
}

impl Relay {
    /// `continuable` as the input says it (and only for a request of one
    /// choice: several generate side by side, and their tokens would
    /// interleave in what the frames name).
    pub fn new(continuable: bool, continues: Option<&Continuation>, short_id: String) -> Self {
        Self {
            continuable,
            opened: continues.is_some(),
            muted: continues.map_or(0, |c| c.frames),
            pending: Vec::new(),
            short_id,
        }
    }

    /// A token generated here, to be named by the next frame.
    pub fn note(&mut self, token: u32) {
        self.pending.push(token);
    }

    /// The frames, each with the tokens generated since the frame before.
    pub fn send(&mut self, frames: Vec<Frame>) {
        for frame in frames {
            if self.muted > 0 {
                self.muted -= 1;
                continue;
            }
            let tokens = std::mem::take(&mut self.pending);
            let mut value = frame.to_value();
            if self.continuable {
                let mut covers = json!({ "tokens": tokens });
                if !self.opened {
                    self.opened = true;
                    covers["id"] = json!(self.short_id);
                }
                value["continuation"] = covers;
            }
            inferlet::session::send(&value.to_string());
        }
    }
}
