//! The user's audio heard as it comes, and whose turn it is, a chunk at a
//! time.

use super::turns::{Turn, Turns};
use compat::detect::{Chain, Detector, Label, softmax};
use futures::StreamExt;
use futures::channel::mpsc;
use inferlet::Result;
use std::collections::VecDeque;

/// What the detector is told.
pub enum Ear {
    /// The user's samples, at the detector's rate.
    Audio(Vec<f32>),
    /// Whether the assistant holds the floor, from here on in the audio.
    Playing(bool),
}

/// A chunk read.
pub struct Chunk {
    pub k: u64,
    pub turns: Vec<Turn>,
    /// The first chunk a turn may still begin at.
    pub oldest: u64,
}

/// Reads what `hears` until it ends, telling each chunk.
///
/// # Errors
/// A fire of the detector's failed.
pub async fn listen(
    mut detector: Detector,
    mut hears: mpsc::UnboundedReceiver<Ear>,
    tell: impl Fn(Chunk),
) -> Result<()> {
    let rules = detector.turns.decode.clone();
    let preroll = detector.turns.preroll as u64;
    let (step, reads) = detector.chunk();
    let mut turns = Turns::new(rules.max_silent_chunks);
    let mut chain = Chain::new(rules);
    chain.context = preroll as u32;
    // Silence ahead of the conversation settles the model: nothing is
    // decided on it.
    let mut samples = vec![0.0f32; preroll as usize * step];
    let (mut came, mut read) = (0usize, 0u64);
    let (mut playing, mut changes) = (false, VecDeque::new());
    while let Some(told) = hears.next().await {
        match told {
            Ear::Audio(more) => {
                came += more.len();
                samples.extend(more);
            }
            // It counts from the chunk whose own audio is still coming.
            Ear::Playing(on) => {
                let k = came.saturating_sub(reads - step) / step;
                changes.push_back((k as u64, on));
            }
        }
        while samples.len() >= reads {
            let k = read.checked_sub(preroll);
            while let Some(&(from, on)) = changes.front()
                && k.is_some_and(|k| from <= k)
            {
                playing = on;
                changes.pop_front();
            }
            let logits = detector.hear(&samples[..reads], playing).await?;
            samples.drain(..step);
            read += 1;
            let Some(k) = k else { continue };
            let raw = (0..8).fold(0, |best, i| if logits[i] > logits[best] { i } else { best });
            let (label, restart) = chain.step(Label::ALL[raw], &softmax(&logits));
            let said = turns.step(k, label, playing);
            if let Some(label) = restart {
                detector.restart(label);
                turns.restarted();
            }
            tell(Chunk {
                k,
                turns: said,
                oldest: turns.oldest(k),
            });
        }
    }
    Ok(())
}
