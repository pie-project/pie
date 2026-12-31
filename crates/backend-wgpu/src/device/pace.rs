//! How much work the queue holds: a fire is submitted only while the fires
//! out, it among them, are due within [`DUE`], or none is out. More on the
//! queue than that wins nothing, delays a stop, and in WebKit costs the
//! device: it gives up one with a submission unfinished some three seconds
//! after it was made, however short the submission itself.
//!
//! A fire is due by what the last of its kind took, from its submit or the
//! landing before it, whichever came later; until one of its kind has landed
//! a fire waits for an empty queue.

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use backend_gpu::error::Result;

use super::host::{Instant, Signal};

/// Half of what WebKit allows, so a fire may take twice what is expected.
const DUE: Duration = Duration::from_millis(1500);

/// What a row of a prompt asks of the device, in the matmul flops that take
/// as long.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct Work {
    pub(crate) row: f64,
    /// For each key it attends.
    pub(crate) key: f64,
}

impl Work {
    /// A model's of `row` matmul flops a row and `key` attention flops a row
    /// a key. Quantized planes multiply at half the matmul's rate or better,
    /// and paged attention at an eighth (an M5 in a browser: a seventh).
    pub(crate) fn of(row: u64, key: u64) -> Work {
        Work {
            row: 2.0 * row as f64,
            key: 8.0 * key as f64,
        }
    }

    fn rows(self, rows: u32, keys: u32) -> f64 {
        f64::from(rows) * (self.row + self.key * f64::from(keys))
    }

    /// The widest power of two of rows, to `top`, a prompt's fire takes
    /// [`PROMPT_FIRE`] for at `peak` matmul flops a ns, attending `keys`:
    /// `None` where `top` itself does.
    pub(crate) fn prompt_rows(self, peak: f64, keys: u32, top: u32) -> Option<u32> {
        let rows = PROMPT_FIRE.as_nanos() as f64 * peak / self.rows(1, keys).max(1.0);
        (rows < f64::from(top)).then(|| 1 << (rows as u32).max(1).ilog2())
    }
}

/// What a prompt's fire at the end of the context is planned to take.
const PROMPT_FIRE: Duration = Duration::from_millis(1500);

/// What a fire is timed as.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Kind {
    /// A token a lane.
    Decode,
    /// Rows of prompts, by their [`Work`].
    Prompt(f64),
    /// One of media, as long as the last.
    Media,
}

impl Kind {
    pub(crate) fn of(step: &engine::fire::Step, work: Work) -> Kind {
        if !step.media.is_empty() || !step.voxels.is_empty() {
            Kind::Media
        } else if step.lanes.iter().any(|lane| lane.rows() > 1) {
            let lane = |lane: &engine::fire::Lane| {
                work.rows(lane.rows(), lane.kv.held.saturating_add(lane.rows()))
            };
            Kind::Prompt(step.lanes.iter().map(lane).sum::<f64>().max(1.0))
        } else {
            Kind::Decode
        }
    }

    fn work(self) -> f64 {
        match self {
            Kind::Prompt(work) => work,
            Kind::Decode | Kind::Media => 1.0,
        }
    }
}

#[derive(Debug, Default)]
struct Paces {
    decode: Option<f64>,
    prompt: Option<f64>,
    media: Option<f64>,
}

impl Paces {
    fn of(&mut self, kind: Kind) -> &mut Option<f64> {
        match kind {
            Kind::Decode => &mut self.decode,
            Kind::Prompt(_) => &mut self.prompt,
            Kind::Media => &mut self.media,
        }
    }

    /// The seconds a fire is expected to take.
    fn expected(&mut self, kind: Kind) -> f64 {
        self.of(kind)
            .map_or(f64::INFINITY, |pace| pace * kind.work())
    }
}

#[derive(Default)]
struct Queue {
    out: VecDeque<(Kind, Instant)>,
    paces: Paces,
    landed: Option<Instant>,
    waiter: Option<Signal<()>>,
}

impl Queue {
    fn admits(&mut self, kind: Kind) -> bool {
        let out: Vec<Kind> = self.out.iter().map(|&(kind, _)| kind).collect();
        let due: f64 = (out.into_iter().chain([kind]))
            .map(|kind| self.paces.expected(kind))
            .sum();
        self.out.is_empty() || due <= DUE.as_secs_f64()
    }

    /// The oldest fire out landed at `now`.
    fn land(&mut self, now: Instant) {
        let Some((kind, submitted)) = self.out.pop_front() else {
            return;
        };
        let since = self.landed.map_or(submitted, |last| last.max(submitted));
        self.landed = Some(now);
        let took = now.saturating_duration_since(since).as_secs_f64() / kind.work();
        *self.paces.of(kind) = Some(took);
    }
}

#[derive(Clone, Default)]
pub(crate) struct Pace(Arc<Mutex<Queue>>);

impl Pace {
    fn queue(&self) -> std::sync::MutexGuard<'_, Queue> {
        self.0.lock().expect("pace lock poisoned")
    }

    /// Waits until the queue takes a fire of `kind`.
    pub(crate) fn wait(&self, kind: Kind) -> Result<()> {
        loop {
            let landing = {
                let mut queue = self.queue();
                if queue.admits(kind) {
                    return Ok(());
                }
                let landing = Signal::new();
                queue.waiter = Some(landing.clone());
                landing
            };
            landing.park("the queue's work")?;
        }
    }

    pub(crate) fn submitted(&self, kind: Kind) {
        self.queue().out.push_back((kind, Instant::now()));
    }

    pub(crate) fn landed(&self) {
        let waiter = {
            let mut queue = self.queue();
            queue.land(Instant::now());
            queue.waiter.take()
        };
        if let Some(waiter) = waiter {
            waiter.notify(());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A prompt's fire is cut to what the device reads in time with a whole
    /// context behind it; one its top already bounds is left.
    #[test]
    fn a_prompts_fire_is_cut_to_what_the_device_reads_in_time() {
        let work = Work { row: 2e9, key: 0.0 };
        assert_eq!(work.prompt_rows(1e3, 4096, 10240), Some(512));
        assert_eq!(work.prompt_rows(1e3, 4096, 256), None);
        let attends = Work { key: 1e6, ..work };
        assert_eq!(attends.prompt_rows(1e3, 4096, 10240), Some(128));
        assert_eq!(attends.prompt_rows(1e-3, 4096, 512), Some(1));
        // The same rows over more keys are more work.
        assert!(attends.rows(64, 4096) > 2.0 * attends.rows(64, 512));
    }

    /// Fires whose pace nobody knows go out one at a time; once one landed,
    /// as many as are due in time, and one longer than that alone.
    #[test]
    fn a_fire_goes_out_while_those_out_are_due_in_time() {
        let prompt = Kind::Prompt(256.0);
        let start = Instant::now();
        let at = |ms: u64| start + Duration::from_millis(ms);
        let mut queue = Queue::default();
        assert!(queue.admits(prompt));
        queue.out.push_back((prompt, at(0)));
        assert!(!queue.admits(prompt), "its pace is not known");
        queue.land(at(400));
        for _ in 0..3 {
            assert!(queue.admits(prompt));
            queue.out.push_back((prompt, at(400)));
        }
        assert!(!queue.admits(prompt), "a fourth is due in 1.6 s");
        // The second waited for the first: it took what followed its landing.
        queue.land(at(900));
        queue.land(at(1300));
        assert_eq!(queue.paces.expected(prompt).to_bits(), 0.4f64.to_bits());
        queue.land(at(1700));
        assert!(queue.admits(Kind::Prompt(4096.0)), "none is out");
    }
}
