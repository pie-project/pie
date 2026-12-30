//! The thread that watches a device by [`Rule`].

use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use super::{GivenUp, Rule};

/// What a device says of its queue.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Work {
    /// It is at work.
    Working,
    /// Its queue is empty, though a landing given to it before `asked`, when
    /// it was last asked, is still owed.
    Empty { asked: Instant },
    /// It was not asked, has no word for it, or did not answer.
    Unsaid,
}

/// A device's side of the rule: the two questions, and what to do where it
/// is given up.
pub trait Watched: Send + Sync + 'static {
    /// How long since something last landed, or since the first landing now
    /// owed was asked for, if that is later. `None` where none is owed.
    /// Known to the engine: it calls nothing of the driver's, as the watch
    /// may never block.
    fn quiet(&self) -> Option<Duration>;

    /// What the device says of its queue now. Asked on a thread of its own,
    /// which may ask the driver and never return: that thread is then left
    /// behind.
    fn work(&self) -> Work;

    /// The device is given up for `why`: ends every wait on it and refuses
    /// what comes after, by `why`'s words. Called again at each later look,
    /// for a wait begun meanwhile. It calls nothing of the driver's that may
    /// block, as [`Watched::quiet`].
    fn give_up(&self, why: GivenUp);
}

/// What a look at the device keeps for the next.
struct Looks {
    rule: Rule,
    /// The silence to be said next.
    next: Duration,
    /// When the queue was first said empty, nothing landed since.
    empty: Option<Instant>,
}

impl Looks {
    fn new(rule: Rule) -> Looks {
        Looks {
            rule,
            next: rule.says,
            empty: None,
        }
    }

    /// Whether `quiet` is to be said now.
    fn says(&mut self, quiet: Duration) -> bool {
        if quiet < self.rule.says {
            self.next = self.rule.says;
        }
        let now = quiet >= self.next;
        if now {
            self.next *= 2;
        }
        now
    }

    /// Whether the device, silent for `quiet` at `now`, is given up.
    fn ends(&mut self, now: Instant, quiet: Duration, work: Work) -> Option<GivenUp> {
        if let Work::Empty { asked } = work {
            // (anew where something landed since it was first said)
            let first = (self.empty).filter(|&first| now.saturating_duration_since(first) <= quiet);
            let first = *self.empty.insert(first.unwrap_or(asked));
            // Said only on a word asked for once the time was up.
            if asked.saturating_duration_since(first) >= self.rule.empty {
                return Some(GivenUp::LandingLost(self.rule.empty));
            }
        } else {
            self.empty = None;
        }
        (quiet >= self.rule.ends).then_some(GivenUp::DeviceSilent(self.rule.ends))
    }
}

/// The device asked for its word on a thread of its own, and its last
/// answer with when that was asked for.
struct Asked {
    asks: mpsc::SyncSender<()>,
    answer: Arc<Mutex<Option<(Instant, Work)>>>,
}

impl Asked {
    fn start(name: &str, device: Arc<impl Watched>) -> std::io::Result<Asked> {
        let (asks, asked) = mpsc::sync_channel(1);
        let answer: Arc<Mutex<Option<(Instant, Work)>>> = Arc::default();
        let told = Arc::clone(&answer);
        std::thread::Builder::new()
            .name(format!("{name} ask"))
            .spawn(move || {
                while asked.recv() == Ok(()) {
                    let at = Instant::now();
                    let work = device.work();
                    *told.lock().expect("answer lock poisoned") = Some((at, work));
                }
            })?;
        Ok(Asked { asks, answer })
    }

    /// Asks anew, unless an ask is still out, and says the last answer: none
    /// where it is older than `within`.
    fn work(&self, now: Instant, within: Duration) -> Work {
        let _ = self.asks.try_send(());
        match *self.answer.lock().expect("answer lock poisoned") {
            Some((at, work)) if now.saturating_duration_since(at) <= within => work,
            _ => Work::Unsaid,
        }
    }
}

/// The thread that watches one device. Dropped, it ends at its next look,
/// not waited for.
#[derive(Debug)]
pub struct Watch {
    _ends: mpsc::Sender<()>,
}

impl Watch {
    /// Watches `device`, called `name` in the log, by `rule` ([`super::RULE`]; a
    /// test's own is shorter).
    pub fn start(name: &'static str, device: impl Watched, rule: Rule) -> std::io::Result<Watch> {
        let (_ends, ended) = mpsc::channel();
        let device = Arc::new(device);
        let asked = Asked::start(name, Arc::clone(&device))?;
        std::thread::Builder::new()
            .name(format!("{name} watch"))
            .spawn(move || watch(name, &*device, &asked, rule, &ended))?;
        Ok(Watch { _ends })
    }
}

fn watch(name: &str, device: &impl Watched, asked: &Asked, rule: Rule, ended: &mpsc::Receiver<()>) {
    let look = rule.says.min(rule.ends).min(rule.empty) / 10;
    let mut looks = Looks::new(rule);
    let mut gone = None;
    while ended.recv_timeout(look) == Err(mpsc::RecvTimeoutError::Timeout) {
        if let Some(why) = gone {
            device.give_up(why);
            continue;
        }
        let quiet = device.quiet();
        if looks.says(quiet.unwrap_or_default()) {
            tracing::warn!(
                "{name}: the device has landed nothing for {} s; still waiting",
                quiet.unwrap_or_default().as_secs()
            );
        }
        let Some(quiet) = quiet else {
            looks.empty = None;
            continue;
        };
        let now = Instant::now();
        gone = looks.ends(now, quiet, asked.work(now, rule.empty));
        if let Some(why) = gone {
            tracing::error!("{name}: {why}");
            device.give_up(why);
        }
    }
}

/// `device`, as an engine that shares its state across threads hands it.
impl<T: Watched> Watched for Arc<T> {
    fn quiet(&self) -> Option<Duration> {
        T::quiet(self)
    }

    fn work(&self) -> Work {
        T::work(self)
    }

    fn give_up(&self, why: GivenUp) {
        T::give_up(self, why);
    }
}

#[cfg(test)]
mod tests {
    use super::super::RULE;
    use super::*;

    const fn s(s: u64) -> Duration {
        Duration::from_secs(s)
    }

    /// A silence is said after a minute and at each doubling, and anew once
    /// something landed.
    #[test]
    fn a_silence_is_said_after_a_minute_and_at_each_doubling() {
        let mut looks = Looks::new(RULE);
        let said: Vec<u64> = (0..3600)
            .chain(0..130)
            .filter(|&at| looks.says(s(at)))
            .collect();
        assert_eq!(said, [60, 120, 240, 480, 960, 1920, 60, 120]);
    }

    /// A device is given up at the hour and not before, at work by its word
    /// or without one.
    #[test]
    fn a_silent_device_is_given_up_at_the_hour() {
        let now = Instant::now();
        for work in [Work::Working, Work::Unsaid] {
            let mut looks = Looks::new(RULE);
            assert_eq!(looks.ends(now, s(3599), work), None);
            let why = looks.ends(now, s(3600), work).expect("given up");
            assert!(why.to_string().contains("silent for 60 minutes"), "{why}");
        }
    }

    /// The question that goes to the driver never returns: the waits end at
    /// the hour all the same, its last word no longer heard.
    #[test]
    fn a_device_that_never_answers_is_given_up_all_the_same() {
        struct Stuck(Instant, Mutex<mpsc::Sender<GivenUp>>);
        impl Watched for Stuck {
            fn quiet(&self) -> Option<Duration> {
                Some(self.0.elapsed())
            }
            fn work(&self) -> Work {
                loop {
                    std::thread::park();
                }
            }
            fn give_up(&self, why: GivenUp) {
                let _ = self.1.lock().unwrap().send(why);
            }
        }
        let rule = Rule {
            ends: Duration::from_millis(200),
            ..RULE
        };
        let (told, heard) = mpsc::channel();
        let began = Instant::now();
        let stuck = Stuck(began, Mutex::new(told));
        let _watch = Watch::start("test", stuck, rule).unwrap();
        let why = heard.recv_timeout(s(5)).expect("given up");
        assert_eq!(why, GivenUp::DeviceSilent(rule.ends));
        assert!(began.elapsed() >= rule.ends, "before its time");
    }

    /// An answer is heard while it is young; grown old, the device has said
    /// nothing.
    #[test]
    fn an_old_answer_is_none() {
        let (asks, _asked) = mpsc::sync_channel(1);
        let at = Instant::now();
        let answer = Arc::new(Mutex::new(Some((at, Work::Working))));
        let asked = Asked { asks, answer };
        assert_eq!(asked.work(at + RULE.empty, RULE.empty), Work::Working);
        assert_eq!(asked.work(at + s(61), RULE.empty), Work::Unsaid);
    }

    /// A queue empty with a landing owed: a minute from when it was first
    /// said empty, on a word asked for after it. A landing meanwhile, or
    /// work, begins the minute anew.
    #[test]
    fn an_empty_queue_with_a_landing_owed_is_a_lost_landing() {
        let t = Instant::now();
        let mut looks = Looks::new(RULE);
        // (looked at `at`, silent for `quiet`, asked at `asked`)
        let mut look = |at: u64, quiet: u64, asked: u64| {
            looks.ends(
                t + s(at),
                s(quiet),
                Work::Empty {
                    asked: t + s(asked),
                },
            )
        };
        assert_eq!(look(100, 100, 100), None, "first said empty");
        assert_eq!(look(165, 165, 159), None, "asked before the time was up");
        assert_eq!(look(170, 5, 170), None, "something landed meanwhile");
        assert_eq!(look(229, 64, 229), None);
        assert_eq!(
            look(231, 66, 230),
            Some(GivenUp::LandingLost(RULE.empty)),
            "a minute from 170"
        );
        let mut looks = Looks::new(RULE);
        let empty = |asked| Work::Empty {
            asked: t + s(asked),
        };
        assert_eq!(looks.ends(t + s(100), s(100), empty(100)), None);
        assert_eq!(looks.ends(t + s(130), s(130), Work::Working), None);
        assert_eq!(looks.ends(t + s(170), s(170), empty(170)), None);
    }

    /// The thread ends a silent device's waits, again at each look, and
    /// itself once dropped.
    #[test]
    fn the_watch_gives_up_a_silent_device_and_ends_when_dropped() {
        struct Mute(Instant, Mutex<mpsc::Sender<GivenUp>>);
        impl Watched for Mute {
            fn quiet(&self) -> Option<Duration> {
                Some(self.0.elapsed())
            }
            fn work(&self) -> Work {
                Work::Working
            }
            fn give_up(&self, why: GivenUp) {
                let _ = self.1.lock().unwrap().send(why);
            }
        }
        let rule = Rule {
            says: Duration::from_millis(40),
            ends: Duration::from_millis(100),
            ..RULE
        };
        let (told, heard) = mpsc::channel();
        let watch = Watch::start("test", Mute(Instant::now(), Mutex::new(told)), rule).unwrap();
        for _ in 0..2 {
            let why = heard.recv_timeout(s(5)).expect("given up");
            assert_eq!(why, GivenUp::DeviceSilent(rule.ends));
        }
        drop(watch);
        while let Ok(_again) = heard.recv_timeout(s(5)) {}
        assert_eq!(heard.try_recv(), Err(mpsc::TryRecvError::Disconnected));
    }
}
