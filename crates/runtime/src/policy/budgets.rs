//! Tier-1 cluster PLEX `memory-budgets` enactment with fail-closed lease
//! semantics (Rev 7 §4.2, Phase 3).
//!
//! Cluster policies write `pie:policy/memory-budgets` directives pushed via
//! `WorkerControl::memory_budgets`. Each installed table carries per-row
//! fail-closed TTL leases (`lease_ms`). Whenever:
//! - no cluster budget table is installed,
//! - the matching directive's lease has expired (`now >= expires_at`),
//! - the policy unloads / withdraws rows (`reap_worker` / `withdraw`), or
//! - all gateway links drop (`withdraw()`),
//!
//! [`effective_at`] reverts deterministically to the worker's static CLI floor
//! (`--budget-device` / `--yield`, default yield `0.5`) and NEVER returns zero
//! device capacity (`Some(0)`).

use std::collections::HashMap;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

use crate::rt::Instant;

use parking_lot::RwLock;

/// Default shared-node static floor yield ratio when not specified via CLI.
pub const DEFAULT_STATIC_YIELD_RATIO: f32 = 0.5;

/// Default lease duration if a directive specifies `lease_ms == 0`.
pub const DEFAULT_LEASE_MS: u64 = 15_000;

/// One cluster `memory-budgets` directive installed from the controller.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BudgetDirective {
    pub device_bytes: Option<u64>,
    pub yield_ratio: f32,
    pub lease_ms: u64,
}

/// Static CLI floor (`--budget-device`, `--yield`) that enactment falls back
/// to fail-closed whenever a lease expires or is withdrawn.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StaticFloor {
    pub device_bytes: Option<u64>,
    pub yield_ratio: f32,
}

impl Default for StaticFloor {
    fn default() -> Self {
        Self {
            device_bytes: None,
            yield_ratio: DEFAULT_STATIC_YIELD_RATIO,
        }
    }
}

/// Resolved effective memory budget at a given instant.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EffectiveBudget {
    pub device_bytes: Option<u64>,
    pub yield_ratio: f32,
    /// `true` when governed by a live, unexpired cluster policy lease;
    /// `false` when reverted fail-closed to the static CLI floor.
    pub leased: bool,
}

struct LeasedRow {
    directive: BudgetDirective,
    expires_at: Instant,
}

struct Table {
    version: u64,
    rows: HashMap<String, LeasedRow>,
    default: Option<LeasedRow>,
}

static STATIC_FLOOR: RwLock<StaticFloor> = RwLock::new(StaticFloor {
    device_bytes: None,
    yield_ratio: DEFAULT_STATIC_YIELD_RATIO,
});

static CURRENT: RwLock<Option<Table>> = RwLock::new(None);
static WORKER_TAG: RwLock<Option<String>> = RwLock::new(None);
static GENERATION: AtomicU64 = AtomicU64::new(0);
/// Monotonic nanosecond deadline (relative to `BASE_INSTANT`) of the earliest
/// unexpired lease in `CURRENT`, or `0` when no lease is active.
/// Avoids acquiring locks or cloning strings on every decode fire while a lease
/// is still valid!
static NEXT_EXPIRY_NS: AtomicU64 = AtomicU64::new(0);
static BASE_INSTANT: OnceLock<Instant> = OnceLock::new();

/// Woken at each [`moved`].
static MOVED: tokio::sync::Notify = tokio::sync::Notify::const_new();

/// What [`effective`] answers may have changed.
fn moved() {
    GENERATION.fetch_add(1, Ordering::Release);
    MOVED.notify_waiters();
}

/// Waits until a tracker that last polled at `last_gen` has a budget to poll
/// ([`needs_poll`]): a directive or a floor came or went, or a lease lapsed.
pub async fn until_poll(last_gen: u64) {
    loop {
        let mut woken = std::pin::pin!(MOVED.notified());
        // Enrolled before it looks, so a move between the two wakes it.
        woken.as_mut().enable();
        if needs_poll(last_gen) {
            return;
        }
        match NEXT_EXPIRY_NS.load(Ordering::Acquire) {
            0 => woken.await,
            at => {
                let left = at.saturating_sub(instant_to_ns(Instant::now()));
                let _ = crate::rt::time::timeout(Duration::from_nanos(left), woken).await;
            }
        }
    }
}

#[inline]
fn base_instant() -> Instant {
    *BASE_INSTANT.get_or_init(Instant::now)
}

#[inline]
fn instant_to_ns(t: Instant) -> u64 {
    let base = base_instant();
    u64::try_from(t.saturating_duration_since(base).as_nanos())
        .unwrap_or(u64::MAX)
        .max(1)
}

/// Records this worker's typed PLEX worker tag (`"rt:<id>"` or `"pool:<id>"`).
pub fn set_worker_tag(tag: String) {
    *WORKER_TAG.write() = Some(tag);
    moved();
}

/// Returns this worker's typed PLEX worker tag (defaults to `"rt:0"` in standalone mode).
pub fn worker_tag() -> String {
    WORKER_TAG
        .read()
        .clone()
        .unwrap_or_else(|| "rt:0".to_string())
}

/// Fast-path lock-free check used by `VmTracker::flush_before_fire`:
/// returns `true` only when a floor/lease update occurred or an active lease TTL
/// has reached its expiry deadline (`now >= NEXT_EXPIRY_NS`).
#[inline]
pub fn needs_poll(last_gen: u64) -> bool {
    if GENERATION.load(Ordering::Acquire) != last_gen {
        return true;
    }
    let next_exp = NEXT_EXPIRY_NS.load(Ordering::Acquire);
    next_exp != 0 && instant_to_ns(Instant::now()) >= next_exp
}

fn recompute_next_expiry(table: Option<&Table>, now: Instant) -> u64 {
    let Some(table) = table else {
        return 0;
    };
    table
        .rows
        .values()
        .chain(table.default.iter())
        .filter(|r| r.expires_at > now)
        .map(|r| instant_to_ns(r.expires_at))
        .min()
        .unwrap_or(0)
}

/// Evaluates whether the effective budget for `worker_tag` changed
/// since `(last_gen, last_applied)` — including fail-closed reversion upon TTL expiry.
pub fn poll_change_at(
    last_gen: &mut u64,
    last_applied: &mut Option<(Option<u64>, f32)>,
    now: Instant,
) -> Option<EffectiveBudget> {
    let cur_gen = GENERATION.load(Ordering::Acquire);
    let next_exp = NEXT_EXPIRY_NS.load(Ordering::Acquire);
    if cur_gen == *last_gen && (next_exp == 0 || instant_to_ns(now) < next_exp) {
        return None;
    }
    *last_gen = cur_gen;
    let tag = worker_tag();
    let eff = effective_at(&tag, now);
    if next_exp != 0 && instant_to_ns(now) >= next_exp {
        let next = recompute_next_expiry(CURRENT.read().as_ref(), now);
        NEXT_EXPIRY_NS.store(next, Ordering::Release);
        // The other engines' trackers have the lapsed lease still to see.
        moved();
    }
    let next = (eff.device_bytes, eff.yield_ratio);
    if *last_applied == Some(next) {
        return None;
    }
    *last_applied = Some(next);
    Some(eff)
}

/// Convenience wrapper for [`poll_change_at`] using `Instant::now()`.
pub fn poll_change(
    last_gen: &mut u64,
    last_applied: &mut Option<(Option<u64>, f32)>,
) -> Option<EffectiveBudget> {
    poll_change_at(last_gen, last_applied, Instant::now())
}

/// Configures this worker's static CLI floor (`--budget-device` / `--yield`).
pub fn set_static_floor(device_bytes: Option<u64>, yield_ratio: f32) {
    let device_bytes = device_bytes.filter(|&b| b > 0);
    let yield_ratio = if yield_ratio.is_finite() {
        yield_ratio.clamp(0.0, 1.0)
    } else {
        DEFAULT_STATIC_YIELD_RATIO
    };
    *STATIC_FLOOR.write() = StaticFloor {
        device_bytes,
        yield_ratio,
    };
    moved();
}

fn make_leased_row(directive: BudgetDirective, now: Instant) -> LeasedRow {
    let ttl_ms = if directive.lease_ms == 0 {
        DEFAULT_LEASE_MS
    } else {
        directive.lease_ms
    };
    LeasedRow {
        directive,
        expires_at: now + Duration::from_millis(ttl_ms),
    }
}

/// Installs a versioned snapshot of cluster `memory-budgets` directives at `now`.
pub fn install_at(
    version: u64,
    rows: Vec<(String, BudgetDirective)>,
    default: Option<BudgetDirective>,
    now: Instant,
) {
    let mut current = CURRENT.write();
    if version == 0 || current.as_ref().is_some_and(|t| t.version >= version) {
        return;
    }
    let rows = rows
        .into_iter()
        .map(|(target, directive)| (target, make_leased_row(directive, now)))
        .collect();
    let default = default.map(|d| make_leased_row(d, now));
    let table = Table {
        version,
        rows,
        default,
    };
    let next_exp = recompute_next_expiry(Some(&table), now);
    *current = Some(table);
    NEXT_EXPIRY_NS.store(next_exp, Ordering::Release);
    moved();
    tracing::debug!(version, "memory-budgets directives installed");
}

/// Installs a versioned snapshot of cluster `memory-budgets` directives at `Instant::now()`.
pub fn install(
    version: u64,
    rows: Vec<(String, BudgetDirective)>,
    default: Option<BudgetDirective>,
) {
    install_at(version, rows, default, Instant::now());
}

/// Withdraws all active leases (e.g., gateway link lost / policy unloaded),
/// failing closed to [`static_floor`].
pub fn withdraw() {
    NEXT_EXPIRY_NS.store(0, Ordering::Release);
    if CURRENT.write().take().is_some() {
        moved();
        tracing::info!("memory-budgets withdrawn: failing closed to static CLI floor");
    }
}

/// Resolves the effective budget for `worker` at `now`.
///
/// Precedence: its row > `default` > `StaticFloor`.
/// Fails closed to `StaticFloor` when no table is installed, when the matched
/// lease has expired (`now >= expires_at`), or if a directive attempts to set
/// `device_bytes == Some(0)`.
pub fn effective_at(worker: &str, now: Instant) -> EffectiveBudget {
    let floor = *STATIC_FLOOR.read();
    let fallback = EffectiveBudget {
        device_bytes: floor.device_bytes,
        yield_ratio: floor.yield_ratio,
        leased: false,
    };

    let current = CURRENT.read();
    let Some(table) = current.as_ref() else {
        return fallback;
    };

    let matched = table.rows.get(worker).or(table.default.as_ref());

    let Some(row) = matched else {
        return fallback;
    };
    if now >= row.expires_at {
        return fallback;
    }

    // Fail-closed safety invariant: never allow a policy lease to collapse capacity to 0.
    let device_bytes = match row.directive.device_bytes {
        Some(0) => floor.device_bytes,
        other => other.or(floor.device_bytes),
    };
    let yield_ratio = if row.directive.yield_ratio.is_finite() {
        row.directive.yield_ratio.clamp(0.0, 1.0)
    } else {
        floor.yield_ratio
    };

    EffectiveBudget {
        device_bytes,
        yield_ratio,
        leased: true,
    }
}

/// Resolves the effective budget at `Instant::now()`.
pub fn effective(worker: &str) -> EffectiveBudget {
    effective_at(worker, Instant::now())
}

#[cfg(test)]
pub(crate) static TEST_LOCK: parking_lot::Mutex<()> = parking_lot::Mutex::new(());

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn memory_budgets_lease_precedence_expiry_withdrawal_and_zero_guard() {
        let _lock = TEST_LOCK.lock();
        withdraw();
        let floor_bytes = 8u64 << 30;
        set_static_floor(Some(floor_bytes), 0.5);

        let t0 = Instant::now();
        // No lease installed -> reverts fail-closed to static CLI floor.
        let eff = effective_at("rt:1", t0);
        assert_eq!(eff.device_bytes, Some(floor_bytes));
        assert!((eff.yield_ratio - 0.5).abs() < 1e-6);
        assert!(!eff.leased);

        // Two workers' rows and a default, with leases of their own.
        let directive = |gib: u64, yield_ratio, lease_ms| BudgetDirective {
            device_bytes: Some(gib << 30),
            yield_ratio,
            lease_ms,
        };
        install_at(
            1,
            vec![
                ("rt:1".into(), directive(12, 0.25, 2_000)),
                ("rt:2".into(), directive(0, 0.8, 5_000)),
            ],
            Some(directive(6, 0.6, 5_000)),
            t0,
        );
        let soon = t0 + Duration::from_millis(500);

        // A worker's own row comes before the default.
        let own = effective_at("rt:1", soon);
        assert!(own.leased);
        assert_eq!(own.device_bytes, Some(12 << 30));
        assert!((own.yield_ratio - 0.25).abs() < 1e-6);

        // One without a row uses the default.
        let other = effective_at("rt:99", soon);
        assert!(other.leased);
        assert_eq!(other.device_bytes, Some(6 << 30));

        // A directive of no bytes never collapses capacity to 0.
        let guarded = effective_at("rt:2", soon);
        assert_eq!(guarded.device_bytes, Some(floor_bytes));

        // Its lease over, the worker's row fails closed to the static CLI floor.
        let expired = effective_at("rt:1", t0 + Duration::from_millis(2_001));
        assert!(!expired.leased);
        assert_eq!(expired.device_bytes, Some(floor_bytes));
        assert!((expired.yield_ratio - 0.5).abs() < 1e-6);

        // Gateway link drop / policy unload -> withdraw() fails closed immediately.
        withdraw();
        let after_withdraw = effective_at("rt:1", t0 + Duration::from_millis(500));
        assert!(!after_withdraw.leased);
        assert_eq!(after_withdraw.device_bytes, Some(floor_bytes));

        // Restore default floor for test hygiene.
        set_static_floor(None, DEFAULT_STATIC_YIELD_RATIO);
    }
}
