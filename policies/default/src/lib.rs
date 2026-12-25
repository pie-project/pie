//! The worker policy pie runs when `[runtime] worker_policy` names none. It
//! writes only what differs from the columns' own defaults:
//!
//! - The cache a process leaves when it exits keeps its prompt on the
//!   device and the host: `retention/tiers {ws, prompt} = [device, host]`,
//!   and its decoded tail on the device alone, `{ws, all} = [device]`. As
//!   the device fills, the prompts used longest ago move to the host, where
//!   it has room past what is suspended there. A conversation's next turn
//!   then pays a copy where it paid a prefill of all that went before. No
//!   request waits for a prompt to leave: where room is wanted sooner than
//!   that, or the host has none, prompts are dropped, as tails always are.
//!   Nothing moves while the device has room for the fires to come, nor to
//!   the disk. Live processes and resting handles keep the column's default
//!   (every tier), so a suspended or parked set still moves down.
//! - While the worker is idle and reads outside demand on the machine
//!   (`pie/outside-pressure` above 0) for 500 ms, that cache may sit on no
//!   tier, prompt included, so its memory goes back; its rows are written
//!   again once the demand ends.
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
use worker_defaults::{Defaults, wake};

#[derive(Default)]
struct Default {
    defaults: Defaults,
    pressure_since: Option<Mark>,
    dropping: bool,
}

impl Policy for Default {
    fn on_exited(&mut self, exit: &Exit, _now: Mark) {
        self.defaults.cache.on_exited(exit);
    }

    fn on_retained(&mut self, retention: &Retention, _now: Mark) {
        self.defaults.cache.on_retained(retention);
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
        let scheduling = self.defaults.plan(now, |_| 0);
        if dropping || self.dropping {
            self.defaults.cache.rewrite(dropping);
        }
        self.dropping = dropping;
        wake([scheduling, confirm.filter(|&at| at > now)]);
    }
}

policy::export!(Default);
