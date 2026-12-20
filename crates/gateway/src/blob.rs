//! Request bodies on their way to a worker. A body of at most
//! [`INLINE_MAX`] bytes travels inside the request itself; a larger one is
//! held here, on the gateway replica the client reached, and served at
//! `/_pie/blobs/{hash}` for the worker to fetch as a [`BlobRef`].
//!
//! Nothing here is storage. A body is held by the [`BlobLease`] its request
//! took, and is evicted when the last lease on it drops: the response's head
//! came back (the worker read the body as it admitted the request), or the
//! exchange ended without one. Two requests carrying the same bytes share one entry.

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use axum::Router;
use axum::extract::{Path, State};
use axum::http::{HeaderValue, StatusCode, header};
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use bytes::Bytes;
use fabric::gateway::BlobRef;

use client::ServeBody;
use client::route::BLOBS_PATH;

/// The largest body sent inline in the request; anything longer goes by
/// [`BlobRef`].
const INLINE_MAX: usize = ServeBody::INLINE_MAX;

#[derive(Clone, Debug)]
pub struct Blob {
    pub kind: String,
    pub bytes: Bytes,
}

struct Held {
    blob: Blob,
    leases: usize,
}

/// This replica's in-flight bodies, by hash.
pub struct GatewayOriginStore {
    origin: String,
    held: Mutex<HashMap<String, Held>>,
}

impl GatewayOriginStore {
    pub fn new(origin: impl Into<String>) -> Arc<Self> {
        Arc::new(Self {
            origin: origin.into(),
            held: Mutex::new(HashMap::new()),
        })
    }

    /// Hold `bytes` for as long as the returned lease lives.
    pub fn hold(self: &Arc<Self>, kind: impl Into<String>, bytes: Bytes) -> BlobLease {
        let kind = kind.into();
        let hash = blake3::hash(&bytes).to_hex().to_string();
        let reference = BlobRef {
            hash: hash.clone(),
            size: bytes.len() as u64,
            kind: kind.clone(),
            origin: self.origin.clone(),
        };
        self.lock()
            .entry(hash)
            .or_insert_with(|| Held {
                blob: Blob { kind, bytes },
                leases: 0,
            })
            .leases += 1;
        BlobLease {
            store: self.clone(),
            reference,
        }
    }

    /// `bytes` as a request carries them: inline when small, else held
    /// here under a lease.
    pub fn stage(self: &Arc<Self>, kind: impl Into<String>, bytes: Bytes) -> Staged {
        if bytes.len() <= INLINE_MAX {
            Staged::Inline(bytes)
        } else {
            Staged::Held(self.hold(kind, bytes))
        }
    }

    pub fn get(&self, hash: &str) -> Option<Blob> {
        self.lock().get(hash).map(|held| held.blob.clone())
    }

    pub fn len(&self) -> usize {
        self.lock().len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    fn release(&self, hash: &str) {
        let mut held = self.lock();
        if let Some(entry) = held.get_mut(hash) {
            entry.leases -= 1;
            if entry.leases == 0 {
                held.remove(hash);
            }
        }
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, HashMap<String, Held>> {
        self.held.lock().expect("blob store lock poisoned")
    }
}

/// A body held for one exchange. Dropping it releases the body; the last
/// release evicts it.
pub struct BlobLease {
    store: Arc<GatewayOriginStore>,
    reference: BlobRef,
}

impl BlobLease {
    /// What the worker fetches the body by.
    pub fn reference(&self) -> &BlobRef {
        &self.reference
    }
}

impl std::fmt::Debug for BlobLease {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("BlobLease").field(&self.reference).finish()
    }
}

impl Drop for BlobLease {
    fn drop(&mut self) {
        self.store.release(&self.reference.hash);
    }
}

/// A body as a request carries it.
#[derive(Debug)]
pub enum Staged {
    Inline(Bytes),
    Held(BlobLease),
}

pub fn router(store: Arc<GatewayOriginStore>) -> Router {
    Router::new()
        .route(&format!("{BLOBS_PATH}/{{hash}}"), get(serve_blob))
        .with_state(store)
}

async fn serve_blob(
    State(store): State<Arc<GatewayOriginStore>>,
    Path(hash): Path<String>,
) -> Response {
    match store.get(&hash) {
        Some(blob) => {
            let content_type = HeaderValue::from_str(&blob.kind)
                .unwrap_or_else(|_| HeaderValue::from_static("application/octet-stream"));
            ([(header::CONTENT_TYPE, content_type)], blob.bytes).into_response()
        }
        None => StatusCode::NOT_FOUND.into_response(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn store() -> Arc<GatewayOriginStore> {
        GatewayOriginStore::new("http://127.0.0.1:1")
    }

    #[test]
    fn a_body_is_evicted_when_its_exchange_ends() {
        let store = store();
        let lease = store.hold("image/png", Bytes::from(vec![7u8; 100]));
        let hash = lease.reference().hash.clone();
        assert_eq!(lease.reference().size, 100);
        assert_eq!(&store.get(&hash).unwrap().bytes[..], &[7u8; 100][..]);
        drop(lease);
        assert!(store.get(&hash).is_none());
        assert!(store.is_empty());
    }

    #[test]
    fn the_same_bytes_stay_while_any_exchange_holds_them() {
        let store = store();
        let first = store.hold("a", Bytes::from_static(b"same"));
        let second = store.hold("a", Bytes::from_static(b"same"));
        assert_eq!(first.reference(), second.reference());
        assert_eq!(store.len(), 1);
        drop(first);
        assert!(store.get(&second.reference().hash).is_some());
        drop(second);
        assert!(store.is_empty());
    }

    #[test]
    fn a_small_body_goes_inline_and_a_large_one_is_held() {
        let store = store();
        let small = store.stage("a", Bytes::from(vec![0u8; INLINE_MAX]));
        assert!(matches!(small, Staged::Inline(ref b) if b.len() == INLINE_MAX));
        assert!(store.is_empty());
        let large = store.stage("a", Bytes::from(vec![0u8; INLINE_MAX + 1]));
        let Staged::Held(lease) = large else {
            panic!("a body past {INLINE_MAX} bytes is held")
        };
        assert_eq!(lease.reference().size, INLINE_MAX as u64 + 1);
        assert_eq!(store.len(), 1);
        drop(lease);
        assert!(store.is_empty());
    }
}
