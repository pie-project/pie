//! The threads that wait on the disk for a table's rows, many at a time: they
//! start at the first pass that waits, and live as long as the open file.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc::{Sender, channel};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

use super::serve::Artifact;

pub(super) const PAGE: u64 = 4096;
/// As many as a disk answers side by side.
const LANES: usize = 32;
/// The pages a thread takes at a time.
const TAKEN: usize = 16;
/// What reading [`TAKEN`] pages takes longer than where one was not in
/// memory.
const WAITED: Duration = Duration::from_micros(40);

pub(super) struct Lanes {
    artifact: Arc<Artifact>,
    started: OnceLock<Vec<Lane>>,
}

struct Lane {
    asked: Option<Sender<(Arc<Pass>, Sender<()>)>>,
    thread: Option<JoinHandle<()>>,
}

/// The pages of a pass, and the first that did not read.
struct Pass {
    pages: Vec<u64>,
    next: AtomicUsize,
    unread: Mutex<Option<(u64, String)>>,
}

impl std::fmt::Debug for Lanes {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Lanes")
            .field("started", &self.started())
            .finish_non_exhaustive()
    }
}

impl Lanes {
    pub(super) fn of(artifact: Arc<Artifact>) -> Lanes {
        Lanes {
            artifact,
            started: OnceLock::new(),
        }
    }

    pub(super) fn started(&self) -> usize {
        self.started.get().map_or(0, Vec::len)
    }

    /// Brings `pages` of the file into memory: by the caller alone where they
    /// are few or there already, else by every lane.
    ///
    /// # Errors
    ///
    /// Where a page that does not read lies in the file, and why.
    #[allow(
        clippy::disallowed_methods,
        reason = "a tab, which is no unix, asks no clock here"
    )]
    pub(super) fn read(&self, pages: Vec<u64>) -> Result<(), (u64, String)> {
        let pass = Arc::new(Pass {
            pages,
            next: AtomicUsize::new(0),
            unread: Mutex::new(None),
        });
        loop {
            // (only unix reads a file at two places at once)
            let began = cfg!(unix).then(Instant::now);
            if !pass.take(&self.artifact) {
                break;
            }
            let left = (pass.pages.len()).saturating_sub(pass.next.load(Ordering::Relaxed));
            if left > TAKEN && began.is_some_and(|began| began.elapsed() > WAITED) {
                self.beside(&pass, left.div_ceil(TAKEN));
                break;
            }
        }
        let unread = pass
            .unread
            .lock()
            .expect("no lane panics holding it")
            .take();
        unread.map_or(Ok(()), Err)
    }

    /// Reads what is left of `pass` by the caller and up to `most` lanes.
    #[allow(
        clippy::disallowed_methods,
        reason = "a tab, whose reads are timed by no clock, never comes here"
    )]
    fn beside(&self, pass: &Arc<Pass>, most: usize) {
        let lanes = self.started.get_or_init(|| self.start());
        let (done, ends) = channel();
        for lane in lanes.iter().take(most) {
            if let Some(asked) = &lane.asked {
                // (a lane that is gone leaves its share to the others)
                let _ = asked.send((Arc::clone(pass), done.clone()));
            }
        }
        drop(done);
        while pass.take(&self.artifact) {}
        // Ends once every lane has let go of its sender.
        while ends.recv().is_ok() {}
    }

    #[allow(
        clippy::disallowed_methods,
        reason = "a tab's artifact is a memory mount, whose pages no lane reads"
    )]
    fn start(&self) -> Vec<Lane> {
        // (a system that gives no more threads leaves the pass to the caller)
        (0..LANES)
            .map_while(|_| {
                let (asked, passes) = channel::<(Arc<Pass>, Sender<()>)>();
                let artifact = Arc::clone(&self.artifact);
                let thread = std::thread::Builder::new().spawn(move || {
                    for (pass, _done) in passes {
                        while pass.take(&artifact) {}
                    }
                });
                Some(Lane {
                    asked: Some(asked),
                    thread: Some(thread.ok()?),
                })
            })
            .collect()
    }
}

impl Drop for Lanes {
    fn drop(&mut self) {
        let mut lanes = self.started.take().unwrap_or_default();
        for lane in &mut lanes {
            lane.asked = None;
        }
        for thread in lanes.into_iter().filter_map(|lane| lane.thread) {
            let _ = thread.join();
        }
    }
}

impl Pass {
    /// Reads the next [`TAKEN`] pages; whether there may be more.
    fn take(&self, artifact: &Artifact) -> bool {
        let from = self.next.fetch_add(TAKEN, Ordering::Relaxed);
        let store = artifact.source().store(ztensor::StoreId(0));
        for &page in self.pages.iter().skip(from).take(TAKEN) {
            if let Err(why) = store.touch(page * PAGE) {
                let mut unread = self.unread.lock().expect("no lane panics holding it");
                unread.get_or_insert((page * PAGE, why.to_string()));
                self.next.store(self.pages.len(), Ordering::Relaxed);
                return false;
            }
        }
        from + TAKEN < self.pages.len()
    }
}
