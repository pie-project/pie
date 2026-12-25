//! The bytes of each served response its session holds unsent, bounded: a
//! chunk goes out once there is room, which its consumer gives back
//! ([`took`]) as it hands chunks on.

use std::sync::{Arc, LazyLock};

use dashmap::DashMap;
use tokio::sync::Semaphore;

use super::ClientId;

/// The bytes of a response held unsent.
const HELD: usize = 4 << 20;

static ROOM: LazyLock<DashMap<(ClientId, u32), Arc<Semaphore>>> = LazyLock::new(DashMap::new);

/// One response's room, for as long as it is sent.
pub(super) struct Room {
    of: (ClientId, u32),
    room: Arc<Semaphore>,
}

impl Room {
    pub(super) fn open(client: ClientId, corr: u32) -> Room {
        let room = Arc::new(Semaphore::new(HELD));
        ROOM.insert((client, corr), room.clone());
        Room {
            of: (client, corr),
            room,
        }
    }

    /// Takes room for `bytes`, waiting for it; false once the response's
    /// request is gone.
    pub(super) async fn take(&self, bytes: usize) -> bool {
        match self.room.acquire_many(permits(bytes)).await {
            Ok(taken) => {
                taken.forget();
                true
            }
            Err(_) => false,
        }
    }
}

impl Drop for Room {
    fn drop(&mut self) {
        ROOM.remove_if(&self.of, |_, room| Arc::ptr_eq(room, &self.room));
    }
}

fn permits(bytes: usize) -> u32 {
    u32::try_from(bytes.min(HELD)).unwrap_or(u32::MAX)
}

/// A chunk of `bytes` of the response went on: its room is free again.
pub fn took(client: ClientId, corr: u32, bytes: usize) {
    if let Some(room) = ROOM.get(&(client, corr)) {
        room.add_permits(permits(bytes) as usize);
    }
}

/// The request is gone: its response waits for no room.
pub(super) fn forget(client: ClientId, corr: u32) {
    if let Some((_, room)) = ROOM.remove(&(client, corr)) {
        room.close();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn a_response_waits_for_its_reader_and_not_once_it_is_forgotten() {
        let room = Room::open(ClientId::MAX, 1);
        assert!(room.take(HELD).await);
        let mut next = Box::pin(room.take(1));
        assert!(futures::poll!(next.as_mut()).is_pending());
        took(ClientId::MAX, 1, HELD);
        assert!(next.await);
        assert!(room.take(HELD - 1).await);
        let mut last = Box::pin(room.take(1));
        assert!(futures::poll!(last.as_mut()).is_pending());
        forget(ClientId::MAX, 1);
        assert!(!last.await);
    }
}
