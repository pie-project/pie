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

/// Scope matching a cluster `memory-budgets` directive.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum BudgetScope {
    All,
    Shard(u32),
    Node(String),
}

/// Target `(worker, scope)` of one directive row.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct BudgetTarget {
    pub worker: String,
    pub scope: BudgetScope,
}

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
    rows: HashMap<BudgetTarget, LeasedRow>,
    default: Option<LeasedRow>,
}

static STATIC_FLOOR: RwLock<StaticFloor> = RwLock::new(StaticFloor {
    device_bytes: None,
    yield_ratio: DEFAULT_STATIC_YIELD_RATIO,
});

static CURRENT: RwLock<Option<Table>> = RwLock::new(None);
static WORKER_TAG: RwLock<Option<String>> = RwLock::new(None);
static NODE_TAG: RwLock<Option<String>> = RwLock::new(None);
static GENERATION: AtomicU64 = AtomicU64::new(0);
/// Monotonic nanosecond deadline (relative to `BASE_INSTANT`) of the earliest
/// unexpired lease in `CURRENT`, or `0` when no lease is active.
/// Avoids acquiring locks or cloning strings on every decode fire while a lease
/// is still valid!
static NEXT_EXPIRY_NS: AtomicU64 = AtomicU64::new(0);
static BASE_INSTANT: OnceLock<Instant> = OnceLock::new();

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
    GENERATION.fetch_add(1, Ordering::Release);
}

/// Records this worker's node identifier so `BudgetScope::Node` directives match.
pub fn set_node_tag(node: String) {
    *NODE_TAG.write() = Some(node);
    GENERATION.fetch_add(1, Ordering::Release);
}

/// Returns this worker's typed PLEX worker tag (defaults to `"rt:0"` in standalone mode).
pub fn worker_tag() -> String {
    WORKER_TAG
        .read()
        .clone()
        .unwrap_or_else(|| "rt:0".to_string())
}

/// Returns this worker's node identifier, if configured.
pub fn node_tag() -> Option<String> {
    NODE_TAG.read().clone()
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

/// Evaluates whether the effective budget for `(worker_tag, shard, node)` changed
/// since `(last_gen, last_applied)` — including fail-closed reversion upon TTL expiry.
pub fn poll_change_at(
    last_gen: &mut u64,
    last_applied: &mut Option<(Option<u64>, f32)>,
    shard: Option<u32>,
    node: Option<&str>,
    now: Instant,
) -> Option<EffectiveBudget> {
    let cur_gen = GENERATION.load(Ordering::Acquire);
    let next_exp = NEXT_EXPIRY_NS.load(Ordering::Acquire);
    if cur_gen == *last_gen && (next_exp == 0 || instant_to_ns(now) < next_exp) {
        return None;
    }
    *last_gen = cur_gen;
    let tag = worker_tag();
    let owned_node;
    let node_ref = match node {
        Some(n) => Some(n),
        None => {
            owned_node = node_tag();
            owned_node.as_deref()
        }
    };
    let eff = effective_at(&tag, shard, node_ref, now);
    if next_exp != 0 && instant_to_ns(now) >= next_exp {
        let next = recompute_next_expiry(CURRENT.read().as_ref(), now);
        NEXT_EXPIRY_NS.store(next, Ordering::Release);
    }
    let next = (eff.device_bytes, eff.yield_ratio);
    if *last_applied == Some(next) {
        return None;
    }
    *last_applied = Some(next);
    Some(eff)
}

/// Convenience wrapper for [`poll_change_at`] using `Instant::now()` and configured `node_tag`.
pub fn poll_change(
    last_gen: &mut u64,
    last_applied: &mut Option<(Option<u64>, f32)>,
) -> Option<EffectiveBudget> {
    poll_change_at(last_gen, last_applied, None, None, Instant::now())
}

/// Convenience wrapper for [`poll_change_at`] scoped to an explicit shard id.
pub fn poll_change_for_shard(
    shard: Option<u32>,
    last_gen: &mut u64,
    last_applied: &mut Option<(Option<u64>, f32)>,
) -> Option<EffectiveBudget> {
    poll_change_at(last_gen, last_applied, shard, None, Instant::now())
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
    GENERATION.fetch_add(1, Ordering::Release);
}

/// Returns the worker's configured static CLI floor.
pub fn static_floor() -> StaticFloor {
    *STATIC_FLOOR.read()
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
    rows: Vec<(BudgetTarget, BudgetDirective)>,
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
    GENERATION.fetch_add(1, Ordering::Release);
    tracing::debug!(version, "memory-budgets directives installed");
}

/// Installs a versioned snapshot of cluster `memory-budgets` directives at `Instant::now()`.
pub fn install(
    version: u64,
    rows: Vec<(BudgetTarget, BudgetDirective)>,
    default: Option<BudgetDirective>,
) {
    install_at(version, rows, default, Instant::now());
}

/// Withdraws all active leases (e.g., gateway link lost / policy unloaded),
/// failing closed to [`static_floor`].
pub fn withdraw() {
    NEXT_EXPIRY_NS.store(0, Ordering::Release);
    if CURRENT.write().take().is_some() {
        GENERATION.fetch_add(1, Ordering::Release);
        tracing::info!("memory-budgets withdrawn: failing closed to static CLI floor");
    }
}

/// Resolves the effective budget for `(worker, shard, node)` at `now`.
///
/// Precedence: `Shard(shard)` > `Node(node)` > `All` > `default` > `StaticFloor`.
/// Fails closed to `StaticFloor` when no table is installed, when the matched
/// lease has expired (`now >= expires_at`), or if a directive attempts to set
/// `device_bytes == Some(0)`.
pub fn effective_at(
    worker: &str,
    shard: Option<u32>,
    node: Option<&str>,
    now: Instant,
) -> EffectiveBudget {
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

    let matched = shard
        .and_then(|s| {
            table.rows.get(&BudgetTarget {
                worker: worker.to_string(),
                scope: BudgetScope::Shard(s),
            })
        })
        .or_else(|| {
            node.and_then(|n| {
                table.rows.get(&BudgetTarget {
                    worker: worker.to_string(),
                    scope: BudgetScope::Node(n.to_string()),
                })
            })
        })
        .or_else(|| {
            table.rows.get(&BudgetTarget {
                worker: worker.to_string(),
                scope: BudgetScope::All,
            })
        })
        .or(table.default.as_ref());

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
pub fn effective(worker: &str, shard: Option<u32>, node: Option<&str>) -> EffectiveBudget {
    effective_at(worker, shard, node, Instant::now())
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
        let eff = effective_at("rt:1", Some(0), Some("node-a"), t0);
        assert_eq!(eff.device_bytes, Some(floor_bytes));
        assert!((eff.yield_ratio - 0.5).abs() < 1e-6);
        assert!(!eff.leased);

        // Install Shard(0), All, and Default rows with distinct leases.
        install_at(
            1,
            vec![
                (
                    BudgetTarget {
                        worker: "rt:1".into(),
                        scope: BudgetScope::All,
                    },
                    BudgetDirective {
                        device_bytes: Some(12 << 30),
                        yield_ratio: 0.25,
                        lease_ms: 5_000,
                    },
                ),
                (
                    BudgetTarget {
                        worker: "rt:1".into(),
                        scope: BudgetScope::Shard(0),
                    },
                    BudgetDirective {
                        device_bytes: Some(16 << 30),
                        yield_ratio: 0.10,
                        lease_ms: 2_000,
                    },
                ),
                (
                    BudgetTarget {
                        worker: "rt:2".into(),
                        scope: BudgetScope::All,
                    },
                    BudgetDirective {
                        device_bytes: Some(0), // zero-capacity attack guarded!
                        yield_ratio: 0.8,
                        lease_ms: 5_000,
                    },
                ),
            ],
            Some(BudgetDirective {
                device_bytes: Some(6 << 30),
                yield_ratio: 0.6,
                lease_ms: 5_000,
            }),
            t0,
        );

        // Shard(0) takes precedence over All.
        let s0 = effective_at("rt:1", Some(0), None, t0 + Duration::from_millis(500));
        assert!(s0.leased);
        assert_eq!(s0.device_bytes, Some(16 << 30));
        assert!((s0.yield_ratio - 0.10).abs() < 1e-6);

        // Shard(1) falls back to All row for rt:1.
        let s1 = effective_at("rt:1", Some(1), None, t0 + Duration::from_millis(500));
        assert!(s1.leased);
        assert_eq!(s1.device_bytes, Some(12 << 30));

        // Unknown worker uses default row.
        let other = effective_at("rt:99", None, None, t0 + Duration::from_millis(500));
        assert!(other.leased);
        assert_eq!(other.device_bytes, Some(6 << 30));

        // Zero-capacity directive never collapses capacity to 0 (falls back to static floor bytes).
        let guarded = effective_at("rt:2", None, None, t0 + Duration::from_millis(500));
        assert_eq!(guarded.device_bytes, Some(floor_bytes));

        // After Shard(0)'s 2000ms lease expires, fails closed cleanly to static CLI floor.
        let expired = effective_at("rt:1", Some(0), None, t0 + Duration::from_millis(2_001));
        assert!(!expired.leased);
        assert_eq!(expired.device_bytes, Some(floor_bytes));
        assert!((expired.yield_ratio - 0.5).abs() < 1e-6);

        // Gateway link drop / policy unload -> withdraw() fails closed immediately.
        withdraw();
        let after_withdraw = effective_at("rt:1", Some(1), None, t0 + Duration::from_millis(500));
        assert!(!after_withdraw.leased);
        assert_eq!(after_withdraw.device_bytes, Some(floor_bytes));

        // Restore default floor for test hygiene.
        set_static_floor(None, DEFAULT_STATIC_YIELD_RATIO);
    }

    #[test]
    fn poll_change_enacts_shard_and_node_scopes_and_skips_fast_path_before_expiry() {
        let _lock = TEST_LOCK.lock();
        withdraw();
        set_worker_tag("rt:scope-test".into());
        set_node_tag("node-x".into());
        set_static_floor(Some(4 << 30), 0.5);

        let t0 = Instant::now();
        install_at(
            10,
            vec![
                (
                    BudgetTarget {
                        worker: "rt:scope-test".into(),
                        scope: BudgetScope::Node("node-x".into()),
                    },
                    BudgetDirective {
                        device_bytes: Some(10 << 30),
                        yield_ratio: 0.3,
                        lease_ms: 5_000,
                    },
                ),
                (
                    BudgetTarget {
                        worker: "rt:scope-test".into(),
                        scope: BudgetScope::Shard(2),
                    },
                    BudgetDirective {
                        device_bytes: Some(14 << 30),
                        yield_ratio: 0.2,
                        lease_ms: 5_000,
                    },
                ),
            ],
            None,
            t0,
        );

        let mut bgen = 0;
        let mut applied = None;
        let node_eff = poll_change_at(&mut bgen, &mut applied, None, None, t0)
            .expect("Node scope must enact via stored node_tag");
        assert_eq!(node_eff.device_bytes, Some(10 << 30));

        // Fast-path lock-free check MUST return false while the 5s lease is still valid!
        assert!(
            !needs_poll(bgen),
            "needs_poll must stay false while active lease has not expired"
        );

        let mut shard_gen = 0;
        let mut shard_applied = None;
        let shard_eff = poll_change_at(&mut shard_gen, &mut shard_applied, Some(2), None, t0)
            .expect("Shard(2) scope must enact over Node scope");
        assert_eq!(shard_eff.device_bytes, Some(14 << 30));

        withdraw();
        set_static_floor(None, DEFAULT_STATIC_YIELD_RATIO);
    }
}
