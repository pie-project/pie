//! What the engine's integration tests share: the device gate
//! ([`require_device`]), a load's boot with the defaults a test states
//! nothing of ([`boot`]), a miniature's seeded checkpoint
//! ([`write_planes`]), a seeded plane drawn on every core ([`drawn`]), and
//! the hashes and roundings their fixtures are seeded by.

mod alone;
mod boot;
#[cfg(feature = "device")]
pub mod card;
#[cfg(feature = "device")]
pub mod clips;
/// Only the joined projection (a `cuda` test) draws its planes so here.
#[cfg(feature = "cuda")]
mod drawn;
#[cfg(feature = "device")]
pub mod micro;
#[cfg(feature = "device")]
pub mod miniature;
#[path = "../../../../backend-gpu/suite/norm_plane.rs"]
mod norm_plane;
#[cfg(feature = "device")]
mod numbers;
mod planes;
#[cfg(feature = "device")]
mod program;
mod require_device;
#[cfg(feature = "device")]
mod weights;
pub use alone::card_alone;
pub use boot::{POOL, boot};
#[cfg(feature = "cuda")]
pub use drawn::{drawn, laid};
pub use norm_plane::is_norm_plane;
/// Only the joined projection (a `cuda` test) scales its heads' norms.
#[cfg(feature = "cuda")]
pub use norm_plane::is_qk_norm_plane;
#[cfg(feature = "device")]
pub use numbers::*;
pub use planes::{contract_of, counts, imported, write_planes};
#[cfg(feature = "device")]
pub use program::{recorded, stored, written};
pub use require_device::require_device;
#[cfg(feature = "device")]
pub use weights::{Weights, assert_close, contract_for, matmul_bf16};

/// The turn a load under a stated budget takes, from measuring what this
/// process holds of its card ([`past_held`]) until the load is up: a budget
/// counts all the process holds there, and the tests run as its threads,
/// so another budgeted load beside it would take its room.
#[cfg(feature = "device")]
#[allow(
    clippy::disallowed_methods,
    reason = "the lock guards no data, so a test that panicked holding it left nothing half-made"
)]
pub fn budgeted_load() -> std::sync::MutexGuard<'static, ()> {
    static TURN: std::sync::Mutex<()> = std::sync::Mutex::new(());
    TURN.lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// A budget of `room` past what this process holds of device `ordinal`
/// now: what the tests running beside this one hold there is theirs, not
/// this load's room. Taken under [`budgeted_load`]'s turn.
pub fn past_held(ordinal: i32, room: u64) -> engine::Allowance {
    backend_cuda::device::ctx::bind_thread(ordinal).expect("the device binds");
    let held = backend_cuda::device::own::used_now().expect("the card reports what it holds");
    engine::Allowance {
        budget: Some(held + room),
    }
}

/// FNV-1a of a plane's name: the seed its fixture's values are drawn by.
pub fn fnv(name: &str) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for byte in name.as_bytes() {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

/// A plane of `count` values seeded by its `name`, as little-endian bf16
/// (or f32 where `wide`): near one for a norm's, small otherwise. Drawn in
/// runs of a million, each its own stream seeded by the name and the run,
/// on threads of their own: an unoptimized test draws a full-width model's
/// gigabytes in seconds, not the better part of an hour.
pub fn seeded_plane(name: &str, count: usize, norm: bool, wide: bool) -> Vec<u8> {
    const RUN: usize = 1 << 20;
    let size = if wide { 4 } else { 2 };
    let mut bytes = vec![0u8; count * size];
    let base = fnv(name);
    std::thread::scope(|scope| {
        for (run, out) in bytes.chunks_mut(RUN * size).enumerate() {
            scope.spawn(move || {
                let mut seed = base ^ (run as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15);
                for value in out.chunks_exact_mut(size) {
                    seed = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
                    let unit = ((seed >> 33) as f32 / (1u64 << 31) as f32) - 0.5;
                    let drawn = if norm { 1.0 + 0.05 * unit } else { 0.08 * unit };
                    if wide {
                        value.copy_from_slice(&drawn.to_le_bytes());
                    } else {
                        value.copy_from_slice(&((drawn.to_bits() >> 16) as u16).to_le_bytes());
                    }
                }
            });
        }
    });
    bytes
}
