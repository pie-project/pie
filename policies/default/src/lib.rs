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
//! - While the worker is idle and reports outside demand lasting 500 ms
//!   (`pie/outside-pressure-ms`), that cache may sit on no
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

use std::collections::HashMap;

use policy::prelude::*;
use worker_defaults::{Defaults, IdleCache, wake};

#[derive(Default)]
struct Default {
    defaults: Defaults,
    kept: HashMap<WorkingSetId, Option<u32>>,
    dropping: bool,
}

fn write_rows(set: &WorkingSetId, prompt: Option<u32>, dropping: bool) {
    if !dropping {
        IdleCache::write(set, prompt);
        return;
    }
    retention::tiers::set(&Prefix::all(set.as_str()), &[]).ok();
    if let Some(prompt) = prompt.filter(|&p| p > 0) {
        retention::tiers::set(&Prefix::upto(set.as_str(), prompt), &[]).ok();
    }
}

impl Policy for Default {
    fn on_exited(&mut self, exit: &Exit, _now: Mark) {
        self.defaults.cache.on_exited(exit);
    }

    fn on_retained(&mut self, retention: &Retention, _now: Mark) {
        if let Some(prompt) = self.defaults.cache.left(retention) {
            let set = &retention.working_set;
            write_rows(set, prompt, self.dropping);
            self.kept.insert(set.clone(), prompt);
        }
    }

    fn plan(&mut self, now: Mark) {
        let dropping = snapshot::get_workers()
            .into_iter()
            .find(|worker| worker.running == 0 && worker.waiting == 0)
            .and_then(|worker| {
                snapshot::get_attr(&Subject::Worker(worker.id), "pie/outside-pressure-ms").int()
            })
            .is_some_and(|ms| ms >= 500);
        self.kept
            .retain(|set, _| snapshot::get_working_set(set).is_some());
        if dropping != self.dropping {
            for (set, &prompt) in &self.kept {
                write_rows(set, prompt, dropping);
            }
        }
        self.dropping = dropping;
        wake([self.defaults.plan(now, |_| 0)]);
    }
}

policy::export!(Default);
