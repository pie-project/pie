//! The worker policy pie runs when `[runtime] worker_policy` names none. It
//! writes only what differs from the columns' own defaults:
//!
//! - The cache a process leaves when it exits is kept on the device and
//!   nowhere else: `retention/tiers {ws, all} = [device]`. When the device
//!   wants its room it is dropped, not moved down, unless another policy
//!   keys it there. Live processes and resting handles keep the column's
//!   default (every tier), so a suspended or parked set still moves down.
//! - Among that cache, its decoded tail goes before its prompt:
//!   `retention/priority {ws, all} = -1` and `{ws, prompt} = 0`. Equal
//!   priorities fall to the engine's own order, least recently used.
//! - Seat-to-end: while the device room cannot hold the running processes
//!   to their ends (more want to run than the worker's attr
//!   `pie/lanes-to-end`, the full-context lanes its pools hold at once), a
//!   process waits to start: `schedule/hold` defaults to true, every
//!   started process has a `false` row, and the waiting ones are let go
//!   first come, first served as lanes free. Where the attr
//!   `pie/starts-spread` says starting together runs short (a pool with no
//!   host tier, where a lane run short restarts its process), they are let
//!   go one a step apart. Below the bound no hold is written: arrivals
//!   start at once.
//!
//! It writes no schedule priority rows: processes run in the engine's own
//! order (first come, first served). `noop` is the policy that writes no
//! rows.

use policy::prelude::*;
use std::collections::HashSet;
use worker_defaults::{Defaults, wake};

#[derive(Default)]
struct Default {
    defaults: Defaults,
    completed: HashSet<WorkingSetId>,
    pressure_since: Option<Mark>,
    dropping: bool,
}

impl Policy for Default {
    fn on_exited(&mut self, exit: &Exit, _now: Mark) {
        self.defaults.cache.on_exited(exit);
    }

    fn on_retained(&mut self, retention: &Retention, _now: Mark) {
        if self.defaults.cache.awaits(&retention.working_set) {
            self.completed.insert(retention.working_set.clone());
        }
        self.defaults.cache.on_retained(retention);
    }

    fn on_evicted(&mut self, eviction: &Eviction, _now: Mark) {
        self.completed.remove(&eviction.working_set);
    }

    fn plan(&mut self, now: Mark) {
        let pressured = snapshot::get_workers()
            .into_iter()
            .find(|worker| worker.running == 0 && worker.waiting == 0)
            .and_then(|worker| {
                snapshot::get_attr(&Subject::Worker(worker.id), "pie/outside-pressure").float()
            })
            .is_some_and(|pressure| pressure > 0.0);
        let since = self.pressure_since.unwrap_or(now);
        self.pressure_since = pressured.then_some(since);
        let confirm = self.pressure_since.map(|since| since + 500 * MILLISECOND);
        let dropping = confirm.is_some_and(|at| at <= now);
        if dropping || self.dropping {
            let tiers: &[Tier] = if dropping { &[] } else { &[Tier::Device] };
            for owner in &self.completed {
                retention::tiers::set(&Prefix::all(owner), tiers).ok();
            }
        }
        self.dropping = dropping;
        let scheduling = self.defaults.plan(now, |_| 0);
        wake([scheduling, confirm.filter(|&at| at > now)]);
    }
}

policy::export!(Default);
