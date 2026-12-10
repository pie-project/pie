//! First-class compute-less KV page Pool (Rev 7 §4.1): pinned host-DRAM LRU
//! page store (`Pool`) backed by local directory (`Dir`) or NIXL object store
//! (`store::Objects`), served over `transport::tcp`.

pub mod pool;
pub mod runner;
pub mod store;

pub use pool::Pool;
pub use runner::{PoolHandle, PoolStore, run};
pub use store::{Dir, Store};
