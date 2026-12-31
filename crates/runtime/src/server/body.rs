//! A served request's body on its way to its driver: what the request's
//! link feeds ([`BodyIn`]) and the driver reads ([`BodyOut`]). What waits
//! unread is bounded in bytes: a part goes in once there is room.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, Mutex};
use std::time::Duration;

use bytes::Bytes;
use client::message::BodyPart;
use tokio::sync::{OwnedSemaphorePermit, Semaphore, mpsc};

/// The bytes of a body held unread. A larger part goes in alone.
const HELD: usize = 4 << 20;
/// How long a part waits for room before the driver is taken to read no more.
const STALLED: Duration = Duration::from_secs(120);

/// The bodies of requests not yet launched, by [`BodyIn::id`].
static WAITING: LazyLock<Mutex<HashMap<u64, BodyOut>>> = LazyLock::new(Default::default);

struct Held {
    part: BodyPart,
    _room: OwnedSemaphorePermit,
}

/// The way in for one request's body. Dropped, the body ends.
pub struct BodyIn {
    id: u64,
    parts: mpsc::UnboundedSender<Held>,
    room: Arc<Semaphore>,
}

/// One request's body, read in order.
pub(crate) struct BodyOut {
    parts: mpsc::UnboundedReceiver<Held>,
    ended: bool,
}

impl BodyIn {
    /// A body to come, waiting for the request that names it.
    #[must_use]
    pub fn open() -> BodyIn {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        let id = NEXT.fetch_add(1, Ordering::Relaxed);
        let (parts, out) = mpsc::unbounded_channel();
        let out = BodyOut {
            parts: out,
            ended: false,
        };
        WAITING.lock().unwrap().insert(id, out);
        BodyIn {
            id,
            parts,
            room: Arc::new(Semaphore::new(HELD)),
        }
    }

    /// What the request's [`client::ServeBody::Open`] names it by.
    #[must_use]
    pub fn id(&self) -> u64 {
        self.id
    }

    /// Hands the driver `part` once there is room for it.
    ///
    /// # Errors
    /// The driver takes no more of the body.
    pub async fn feed(&self, part: BodyPart) -> Result<(), String> {
        let bytes = u32::try_from(part.len().clamp(1, HELD)).unwrap_or(u32::MAX);
        let room = self.room.clone().acquire_many_owned(bytes);
        let Ok(room) = crate::rt::time::timeout(STALLED, room).await else {
            return Err(format!(
                "backlog: the driver took none of what it was sent for {} s",
                STALLED.as_secs()
            ));
        };
        let _room = room.map_err(|why| why.to_string())?;
        self.parts
            .send(Held { part, _room })
            .map_err(|_| "the driver takes no more of the body".to_string())
    }
}

impl Drop for BodyIn {
    fn drop(&mut self) {
        WAITING.lock().unwrap().remove(&self.id);
    }
}

impl BodyOut {
    /// The body [`BodyIn::open`] named `id`, taken once.
    pub(crate) fn take(id: u64) -> Option<BodyOut> {
        WAITING.lock().unwrap().remove(&id)
    }

    /// The next of it; none at its end.
    pub(crate) async fn next(&mut self) -> Option<BodyPart> {
        if self.ended {
            return None;
        }
        match self.parts.recv().await.map(|held| held.part) {
            Some(BodyPart::End) | None => {
                self.ended = true;
                None
            }
            part => part,
        }
    }

    /// All of it left, at most `most` bytes.
    pub(crate) async fn whole(&mut self, most: usize) -> Result<Bytes, String> {
        let mut all = Vec::new();
        while let Some(part) = self.next().await {
            match part {
                BodyPart::Text(text) => all.extend_from_slice(text.as_bytes()),
                BodyPart::Binary(bytes) => all.extend_from_slice(&bytes),
                BodyPart::End => break,
            }
            if all.len() > most {
                return Err(format!(
                    "the request's body is past the {most} bytes this server takes \
                     (`[server] max_upload`)"
                ));
            }
        }
        Ok(all.into())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A part past what is held waits until the driver reads, and the order
    /// and the end are kept.
    #[tokio::test]
    async fn a_body_ahead_of_its_driver_waits_for_room() {
        let into = BodyIn::open();
        let mut out = BodyOut::take(into.id()).unwrap();
        let part = |b: u8| BodyPart::Binary(vec![b; HELD].into());
        into.feed(part(1)).await.unwrap();
        let mut second = Box::pin(into.feed(part(2)));
        assert!(futures::poll!(second.as_mut()).is_pending());
        assert_eq!(out.next().await, Some(part(1)));
        second.await.unwrap();
        let end = into.feed(BodyPart::End);
        let (end, whole) = tokio::join!(end, out.whole(HELD));
        end.unwrap();
        assert_eq!(whole.unwrap(), vec![2; HELD]);
        assert_eq!(out.next().await, None);
        drop(out);
        assert!(into.feed(part(3)).await.is_err());
    }
}
