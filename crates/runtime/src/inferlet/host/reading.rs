//! Reading a client's files (pictures, clips, sounds): off the threads that
//! serve, so many at once, and only while the request that sent one is
//! there. A guest reads one at a time, so a request of many pictures waits
//! for a turn again after each; the tenants take turns, and a tenant's
//! requests are served in the order they came.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, LazyLock, Mutex};

use tokio::sync::oneshot;

use crate::inferlet::ProcessCtx;
use crate::inferlet::process::Keying;

/// Whose turn a reading takes: its tenant's.
pub(crate) type Who = String;

pub(crate) fn who(keying: Option<&Keying>) -> Who {
    match keying {
        Some(Keying::Asker(asker)) => asker.tenant.0.clone(),
        _ => Who::new(),
    }
}

impl ProcessCtx {
    pub(crate) fn reads_as(&self) -> Who {
        who(self.keying())
    }
}

/// Files read at once: half the processors, the rest left to the serving.
static FILES: LazyLock<Turns> = LazyLock::new(|| Turns::new((processors() / 2).max(1)));

/// Clips read at once, each by two threads at most: a quarter of them. They
/// wait apart, as one takes as long as many pictures.
static CLIPS: LazyLock<Turns> = LazyLock::new(|| Turns::new((processors() / 4).max(1)));

fn processors() -> usize {
    std::thread::available_parallelism().map_or(1, usize::from)
}

/// Set as whoever waits for a reading goes.
struct Leaves(Arc<AtomicBool>);

impl Drop for Leaves {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}

/// What `read` makes of a client's file. It is handed what says its request
/// is gone, and is asked to stop there. The request is answered however the
/// reading ends.
pub(crate) async fn reading<T: Send + 'static>(
    who: Who,
    read: impl FnOnce(&AtomicBool) -> Result<T, String> + Send + 'static,
) -> Result<T, String> {
    read_in(&FILES, who, read).await
}

/// [`reading`] a clip.
pub(crate) async fn reading_clip<T: Send + 'static>(
    who: Who,
    read: impl FnOnce(&AtomicBool) -> Result<T, String> + Send + 'static,
) -> Result<T, String> {
    read_in(&CLIPS, who, read).await
}

async fn read_in<T: Send + 'static>(
    turns: &Turns,
    who: Who,
    read: impl FnOnce(&AtomicBool) -> Result<T, String> + Send + 'static,
) -> Result<T, String> {
    let turn = turns.take(who).await;
    let gone = Arc::new(AtomicBool::new(false));
    let _leaves = Leaves(Arc::clone(&gone));
    let read = crate::rt::spawn_blocking(move || {
        // (kept until the reading ends, not only its request)
        let _turn = turn;
        read(&gone)
    });
    let read = read.await;
    read.unwrap_or_else(|_| Err("the file is malformed: its decoder broke off".into()))
}

/// So many turns at once, those waiting for one queued by tenant.
struct Turns(Arc<Mutex<Queue>>);

struct Queue {
    free: usize,
    /// The tenants with any waiting, the next to be served first.
    waiting: VecDeque<(Who, VecDeque<oneshot::Sender<Turn>>)>,
}

/// A turn, the next one's as it is dropped.
struct Turn(Arc<Mutex<Queue>>);

impl Turns {
    fn new(most: usize) -> Turns {
        Turns(Arc::new(Mutex::new(Queue {
            free: most,
            waiting: VecDeque::new(),
        })))
    }

    async fn take(&self, who: Who) -> Turn {
        let wait = {
            let mut queue = self.0.lock().unwrap();
            if queue.free > 0 {
                queue.free -= 1;
                return Turn(Arc::clone(&self.0));
            }
            let (give, wait) = oneshot::channel();
            match queue.waiting.iter_mut().find(|(of, _)| *of == who) {
                Some((_, places)) => places.push_back(give),
                None => queue.waiting.push_back((who, VecDeque::from([give]))),
            }
            wait
        };
        wait.await.expect("a queued place is given a turn")
    }
}

impl Queue {
    /// The place served next: the first of the tenant whose turn it is,
    /// which then goes behind the others.
    fn next(&mut self) -> Option<oneshot::Sender<Turn>> {
        let (who, mut places) = self.waiting.pop_front()?;
        let next = places.pop_front();
        if !places.is_empty() {
            self.waiting.push_back((who, places));
        }
        next
    }
}

impl Drop for Turn {
    fn drop(&mut self) {
        loop {
            let next = {
                let mut queue = self.0.lock().unwrap();
                let next = queue.next();
                if next.is_none() {
                    queue.free += 1;
                }
                next
            };
            let Some(next) = next else { return };
            match next.send(Turn(Arc::clone(&self.0))) {
                Ok(()) => return,
                // It left as it waited: the turn is the one's behind it.
                Err(turn) => std::mem::forget(turn),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// One turn: a tenant's three requests and another's one wait, the
    /// second of the three leaves, and the other tenant is served between.
    #[tokio::test]
    async fn tenants_take_turns_and_one_who_left_takes_none() {
        let turns = Arc::new(Turns::new(1));
        let served = Arc::new(Mutex::new(Vec::new()));
        let held = turns.take("a".into()).await;
        let mut waits = Vec::new();
        for (who, name) in [("a", 1), ("a", 2), ("a", 3), ("b", 4)] {
            let (turns, served) = (Arc::clone(&turns), Arc::clone(&served));
            waits.push(tokio::spawn(async move {
                let _turn = turns.take(who.into()).await;
                served.lock().unwrap().push(name);
            }));
            tokio::task::yield_now().await;
        }
        waits[1].abort();
        tokio::task::yield_now().await;
        drop(held);
        for (i, wait) in waits.into_iter().enumerate() {
            assert_eq!(wait.await.is_err(), i == 1);
        }
        assert_eq!(*served.lock().unwrap(), [1, 4, 3]);
        assert_eq!(turns.0.lock().unwrap().free, 1);
    }

    #[tokio::test]
    async fn a_reading_is_told_its_request_is_gone() {
        let (told, tells) = std::sync::mpsc::channel();
        let read = tokio::spawn(reading(Who::new(), move |gone: &AtomicBool| {
            told.send(()).unwrap();
            while !gone.load(Ordering::Relaxed) {
                std::thread::yield_now();
            }
            told.send(()).unwrap();
            Ok(())
        }));
        let tells = tokio::task::spawn_blocking(move || {
            tells.recv().unwrap();
            tells
        });
        let tells = tells.await.unwrap();
        read.abort();
        let stopped = tokio::task::spawn_blocking(move || tells.recv());
        assert!(stopped.await.unwrap().is_ok());
        assert!(
            reading(Who::new(), |_| -> Result<(), String> {
                panic!("malformed")
            })
            .await
            .is_err()
        );
    }
}
