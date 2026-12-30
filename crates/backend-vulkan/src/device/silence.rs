//! The waits on a device's fences, as its watch asks of them
//! ([`engine::silence`]): a fence given to the queue and not signaled is a
//! device at work, so its queue is never said empty here.

use std::sync::Mutex;
use std::time::{Duration, Instant};

use engine::silence::{GivenUp, Watched, Work};

/// How long one fence wait lasts before it looks whether the device was
/// given up.
pub(crate) const LOOK: Duration = Duration::from_millis(500);

/// The threads waiting on a fence, and when one last landed.
#[derive(Debug, Default)]
pub(crate) struct Waits {
    waited: Mutex<Waited>,
    /// Where the device's end is told.
    pub(crate) ended: backend_gpu::ended::Ended,
}

#[derive(Debug, Default)]
struct Waited {
    waiting: usize,
    /// When a fence last landed, or the first of the waits now on began.
    since: Option<Instant>,
    given_up: Option<GivenUp>,
}

/// A wait on the device, ended as it drops.
pub(crate) struct Waiting<'a>(&'a Waits);

impl Waits {
    fn waited(&self) -> std::sync::MutexGuard<'_, Waited> {
        self.waited.lock().expect("waits lock poisoned")
    }

    pub(crate) fn begin(&self) -> Waiting<'_> {
        let mut waited = self.waited();
        if waited.waiting == 0 {
            waited.since = Some(Instant::now());
        }
        waited.waiting += 1;
        Waiting(self)
    }

    /// A fence was seen signaled.
    pub(crate) fn landed(&self) {
        self.waited().since = Some(Instant::now());
    }

    /// Why the device is waited for no longer, where it was given up.
    pub(crate) fn given_up(&self) -> Option<GivenUp> {
        self.waited().given_up
    }
}

impl Drop for Waiting<'_> {
    fn drop(&mut self) {
        self.0.waited().waiting -= 1;
    }
}

impl Watched for Waits {
    fn quiet(&self) -> Option<Duration> {
        let waited = self.waited();
        (waited.since.filter(|_| waited.waiting > 0)).map(|since| since.elapsed())
    }

    fn work(&self) -> Work {
        Work::Working
    }

    fn give_up(&self, why: GivenUp) {
        self.waited().given_up.get_or_insert(why);
        engine::note_device_ended();
        self.ended.tell(&why.to_string());
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use engine::silence::{RULE, Rule, Watch};

    use super::*;

    /// A device whose waits land nothing is given up past the rule's end;
    /// one whose waits land, or that has none, is not.
    #[test]
    fn waits_that_land_nothing_give_the_device_up() {
        let rule = Rule {
            says: Duration::from_millis(40),
            ends: Duration::from_millis(400),
            ..RULE
        };
        let waits = Arc::new(Waits::default());
        let _watch = Watch::start("test", Arc::clone(&waits), rule).unwrap();
        std::thread::sleep(2 * rule.ends);
        assert_eq!(waits.given_up(), None, "nothing is waited for");
        let waiting = waits.begin();
        for _ in 0..40 {
            std::thread::sleep(rule.ends / 20);
            waits.landed();
        }
        assert_eq!(waits.given_up(), None, "its waits land");
        let began = Instant::now();
        while waits.given_up().is_none() {
            assert!(began.elapsed() < Duration::from_secs(5), "not given up");
            std::thread::sleep(Duration::from_millis(5));
        }
        assert_eq!(waits.given_up(), Some(GivenUp::DeviceSilent(rule.ends)));
        drop(waiting);
    }
}
