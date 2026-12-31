//! How long a device that says nothing is waited for: one rule for every
//! engine, its clock and its words here, the device's side a `Watched`.
//!
//! A device lost says so itself, and its engine ends its waits by that. This
//! is for one that hangs without a word. `Watch` keeps a thread, asleep
//! between looks, that asks two things: how long nothing has landed, and
//! what the device says of its queue. The second may go to the driver and
//! never come back from it, so it is asked on a thread of its own and the
//! watch reads the last answer: it never blocks itself.
//!
//! The tab has no thread to keep: there the page polls the device and ends
//! what a lost one owed, and no `Watch` is built.

use std::fmt;
use std::time::Duration;

#[cfg(not(target_arch = "wasm32"))]
mod watch;

#[cfg(not(target_arch = "wasm32"))]
pub use watch::{Watch, Watched, Work};

/// The rule. Every span counts from the last landing, not over a request.
#[derive(Clone, Copy, Debug)]
pub struct Rule {
    /// A silence is said in the log from here, and again each time it has
    /// doubled.
    pub says: Duration,
    /// A device that landed nothing for so long is waited for no longer,
    /// at work by its word or without one. Past any submission's honest
    /// time: a software renderer on a busy host runs one for a quarter hour.
    pub ends: Duration,
    /// A queue empty for so long with a landing owed is no slow device: the
    /// landing is lost. An answer older than this is none.
    pub empty: Duration,
}

/// The rule every engine keeps.
pub const RULE: Rule = Rule {
    says: Duration::from_secs(60),
    ends: Duration::from_secs(60 * 60),
    empty: Duration::from_secs(60),
};

/// Why a device is waited for no longer: the fault's name and words, the
/// same on every engine.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GivenUp {
    /// It landed nothing of what it was given for so long.
    DeviceSilent(Duration),
    /// Its queue stood empty for so long with a landing owed: a fault of the
    /// engine's or its graphics library's.
    LandingLost(Duration),
}

impl fmt::Display for GivenUp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DeviceSilent(quiet) => write!(
                f,
                "DeviceSilent: the device was silent for {}, landing nothing of what it was \
                 given; every call on it fails from here",
                spell(*quiet)
            ),
            Self::LandingLost(empty) => write!(
                f,
                "LandingLost: the device's queue stood empty for {} with a landing still owed, a \
                 fault of the engine's and not of the device; every call on it fails from here",
                spell(*empty)
            ),
        }
    }
}

/// `span` in seconds under a minute, in minutes from there.
fn spell(span: Duration) -> String {
    match span.as_secs_f32() {
        s if s < 60.0 => format!("{s} s"),
        60.0 => "1 minute".to_string(),
        s => format!("{} minutes", s / 60.0),
    }
}
