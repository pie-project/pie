//! What this process is writing to disk that a stop finishes before it tears
//! down: a teardown may be left where it takes too long (a device that no
//! longer answers), and nothing written is left with it.

use std::collections::BTreeMap;
use std::sync::{Arc, Condvar, Mutex};

type Finish = Arc<dyn Fn() -> bool + Send + Sync>;

#[derive(Default)]
struct Owed {
    next: u64,
    /// The writes under way, by what each writes.
    writing: BTreeMap<u64, &'static str>,
    /// What writes late unless asked to now.
    late: BTreeMap<u64, Finish>,
}

static OWED: Mutex<Owed> = Mutex::new(Owed {
    next: 0,
    writing: BTreeMap::new(),
    late: BTreeMap::new(),
});
static DONE: Condvar = Condvar::new();

fn owed() -> std::sync::MutexGuard<'static, Owed> {
    OWED.lock().expect("owed writes poisoned")
}

/// A write under way, over as it drops.
#[must_use]
pub struct Writing(u64);

/// `what` is being written.
pub fn writing(what: &'static str) -> Writing {
    let mut owed = owed();
    owed.next += 1;
    let at = owed.next;
    owed.writing.insert(at, what);
    Writing(at)
}

impl Drop for Writing {
    fn drop(&mut self) {
        owed().writing.remove(&self.0);
        DONE.notify_all();
    }
}

/// Something that writes later than it changed, kept as long as it lives.
#[must_use]
pub struct Late(u64);

/// `finish` writes what changed and returns once that is over: whether it
/// is written.
pub fn late(finish: impl Fn() -> bool + Send + Sync + 'static) -> Late {
    let mut owed = owed();
    owed.next += 1;
    let at = owed.next;
    owed.late.insert(at, Arc::new(finish));
    Late(at)
}

impl Drop for Late {
    fn drop(&mut self) {
        owed().late.remove(&self.0);
    }
}

/// Writes what is owed and waits for what is under way, `says` told what it
/// waits for: whether all that was owed is written.
#[cfg_attr(
    target_arch = "wasm32",
    allow(
        clippy::disallowed_methods,
        reason = "a write ends within its call on the tab's one thread: none is under way \
                  here, so the wait never waits"
    )
)]
pub fn finish(says: impl Fn(&str)) -> bool {
    let late: Vec<Finish> = owed().late.values().cloned().collect();
    let mut written = true;
    for finish in late {
        written &= finish();
    }
    let mut owed = owed();
    while let Some(what) = owed.writing.values().next().copied() {
        says(what);
        owed = DONE.wait(owed).expect("owed writes poisoned");
    }
    written
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::{AtomicU32, Ordering};

    use super::*;

    /// A stop has the late ones write, and waits for a write under way.
    #[test]
    fn a_stop_waits_for_every_write() {
        let wrote = Arc::new(AtomicU32::new(0));
        let by = Arc::clone(&wrote);
        let kept = late(move || {
            by.fetch_add(1, Ordering::AcqRel);
            true
        });
        let (under_way, by) = (writing("a snapshot"), Arc::clone(&wrote));
        let writer = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(100));
            by.fetch_add(10, Ordering::AcqRel);
            drop(under_way);
        });
        let waited = Mutex::new(Vec::new());
        assert!(finish(|what| waited.lock().unwrap().push(what.to_string())));
        assert_eq!(wrote.load(Ordering::Acquire), 11);
        assert_eq!(*waited.lock().unwrap(), ["a snapshot"]);
        writer.join().unwrap();
        drop(kept);
        let refused = late(|| false);
        assert!(!finish(|_| {}), "a write that failed is told");
        drop(refused);
        assert!(finish(|_| {}));
        assert_eq!(wrote.load(Ordering::Acquire), 11, "it is gone");
    }
}
