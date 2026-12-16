//! Frames out to the gateway, and what lets it continue a turn whose worker
//! was lost.
//!
//! On a continuable input (an HTTP route's) each frame carries, under
//! `continuation`, the tokens it covers since the frame before, and the
//! first frame the response id; the gateway keeps them and takes them off
//! before the client sees the frame. A run that continues a turn appends
//! those tokens to its prompt and drops the frames the client already has.

use inferlet_wire::{Continuation, Frame};
use serde_json::{Value, json};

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

    /// The frames out, each with the tokens generated since the frame before.
    pub fn send(&mut self, frames: Vec<Frame>) {
        for frame in self.cover(frames) {
            inferlet::session::send(&frame.to_string());
        }
    }

    /// `frames` as the gateway reads them, without those the client has.
    fn cover(&mut self, frames: Vec<Frame>) -> Vec<Value> {
        let mut covered = Vec::with_capacity(frames.len());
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
            covered.push(value);
        }
        covered
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn frames(texts: &[&str]) -> Vec<Frame> {
        texts.iter().map(|text| Frame::data(json!(text))).collect()
    }

    fn marks(covered: &[Value]) -> Vec<Value> {
        covered.iter().map(|f| f["continuation"].clone()).collect()
    }

    #[test]
    fn a_frame_names_the_tokens_since_the_one_before_and_the_first_the_id() {
        let mut relay = Relay::new(true, None, "abc".into());
        relay.note(1);
        relay.note(2);
        assert_eq!(
            marks(&relay.cover(frames(&["a", "b"]))),
            [
                json!({"tokens": [1, 2], "id": "abc"}),
                json!({"tokens": []})
            ]
        );
        relay.note(3);
        assert_eq!(
            marks(&relay.cover(frames(&["c"]))),
            [json!({"tokens": [3]})]
        );
    }

    #[test]
    fn a_continued_turn_drops_the_frames_the_client_has_and_names_no_id() {
        let continued = Continuation {
            id: "abc".into(),
            tokens: vec![1],
            frames: 2,
        };
        let mut relay = Relay::new(true, Some(&continued), "abc".into());
        assert!(relay.cover(frames(&["a"])).is_empty());
        relay.note(7);
        assert_eq!(
            marks(&relay.cover(frames(&["b", "c"]))),
            [json!({"tokens": [7]})]
        );
    }

    #[test]
    fn a_frame_goes_out_plain_where_the_input_is_not_continuable() {
        let mut relay = Relay::new(false, None, "abc".into());
        relay.note(1);
        let sent = relay.cover(frames(&["a"]));
        assert_eq!(sent, [frames(&["a"])[0].to_value()]);
    }
}
