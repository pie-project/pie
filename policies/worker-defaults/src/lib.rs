//! What every built-in worker policy does beside its own rows, where
//! nothing else says so: the rows of idle cache ([`IdleCache`]) and the
//! holds of seat-to-end ([`SeatToEnd`]). Neither sets the alarm: each says
//! when it wants the next look, and a policy sets the earliest ([`wake`]).

use std::cmp::Reverse;
use std::collections::HashMap;

use policy::prelude::*;

/// Sets the alarm at the earliest of `marks`, if any.
pub fn wake(marks: impl IntoIterator<Item = Option<Mark>>) {
    if let Some(at) = marks.into_iter().flatten().min() {
        alarm::set(at);
    }
}

/// The rows of the cache a process leaves when it exits: its prompt on the
/// device or, once that wants the room, on the host; its decoded tail on the
/// device and nowhere else, and out of it before the prompt. A prompt that
/// comes back from the host (a conversation's next turn, a shared preamble)
/// costs a copy where it would cost a prefill, and the host's room is
/// otherwise idle; a tail is seldom read again.
#[derive(Default)]
pub struct IdleCache {
    /// Processes that exited and may yet be retained: their prompt tokens,
    /// where the host counted them. A working set retained without an exit
    /// (a resting handle) is not cache a process left, and keeps every tier.
    exited: HashMap<ProcessId, Option<u32>>,
    /// The sets whose rows [`Self::write`] wrote here, with their prompt
    /// tokens ([`Self::rewrite`]).
    written: HashMap<WorkingSetId, Option<u32>>,
}

impl IdleCache {
    pub fn on_exited(&mut self, exit: &Exit) {
        let prompt = snapshot::get_process(&exit.process).and_then(|p| p.prompt_tokens);
        self.exited.insert(exit.process.clone(), prompt);
    }

    /// The exited process `retention`'s cache is, with its prompt tokens,
    /// once: `None` for a set no process left.
    pub fn left(&mut self, retention: &Retention) -> Option<Option<u32>> {
        // A process's working set has the process's id.
        self.exited.remove(&retention.working_set)
    }

    pub fn on_retained(&mut self, retention: &Retention) {
        if let Some(prompt) = self.left(retention) {
            Self::write(&retention.working_set, prompt);
            self.written.insert(retention.working_set.clone(), prompt);
        }
    }

    /// Writes the rows of each set still kept again or, with `drop`, lets
    /// its cache sit on no tier, prompt included.
    pub fn rewrite(&mut self, drop: bool) {
        let kept: Vec<WorkingSetId> = snapshot::get_working_sets()
            .into_iter()
            .map(|set| set.id)
            .collect();
        self.written.retain(|set, _| kept.contains(set));
        for (set, &prompt) in &self.written {
            if !drop {
                Self::write(set, prompt);
                continue;
            }
            retention::tiers::set(&Prefix::all(set.as_str()), &[]).ok();
            if let Some(prompt) = prompt.filter(|&p| p > 0) {
                retention::tiers::set(&Prefix::upto(set.as_str(), prompt), &[]).ok();
            }
        }
    }

    /// The rows of `set`, whose first `prompt` tokens were its prompt.
    pub fn write(set: &WorkingSetId, prompt: Option<u32>) {
        let all = Prefix::all(set.as_str());
        let mut keys = vec![(all.clone(), -1)];
        retention::tiers::set(&all, &[Tier::Device]).ok();
        if let Some(prompt) = prompt.filter(|&p| p > 0) {
            let prompt = Prefix::upto(set.as_str(), prompt);
            retention::tiers::set(&prompt, &[Tier::Device, Tier::Host]).ok();
            keys.push((prompt, 0));
        }
        retention::priority::set_list(&keys).ok();
    }

    /// Whether `process` exited and may yet be retained.
    pub fn awaits(&self, process: &ProcessId) -> bool {
        self.exited.contains_key(process)
    }

    /// Forgets the exited that left nothing cached: a process is in the
    /// snapshot through the call that delivers its exit, and its retention
    /// comes no later than the next call's.
    pub fn plan(&mut self) {
        self.exited
            .retain(|process, _| snapshot::get_process(process).is_some());
    }
}

/// How soon a policy holding starts looks again with no event to wake it.
const RECHECK_NS: Mark = 500_000_000;

/// The holds seat-to-end keeps.
#[derive(Default)]
pub struct SeatToEnd {
    /// The hold rows as last written, sorted; `None` while no hold is in
    /// force (the column's own default, false).
    written: Option<Vec<(ProcessId, bool)>>,
    /// Waiting processes let go past the bound, still waiting to start.
    released: Vec<ProcessId>,
    /// When the last one was let go: the spread's stagger runs from it.
    last_release: Option<Mark>,
}

impl SeatToEnd {
    /// Holds nothing: the column's own default again.
    fn lift(&mut self) {
        if self.written.take().is_some() {
            schedule::hold::clear();
        }
        self.released.clear();
        self.last_release = None;
    }

    /// Writes the holds. `key` orders who is let go, larger first; equal
    /// keys go first come, first served. When to look again, if a start is
    /// due later.
    pub fn plan(&mut self, now: Mark, key: impl Fn(&snapshot::Process) -> i64) -> Option<Mark> {
        let Some(worker) = snapshot::get_workers()
            .into_iter()
            .find(|worker| worker.device().is_some())
        else {
            self.lift();
            return None;
        };
        let subject = Subject::Worker(worker.id.clone());
        // Unknown until a process has finished: each request's own demand
        // is held against the device's room instead.
        let Some(lanes) = snapshot::get_attr(&subject, "pie/lanes-to-end")
            .and_then(|lanes| lanes.int())
            .map(|lanes| usize::try_from(lanes).unwrap_or(0))
        else {
            return self.plan_by_demand(now, &worker, &subject, key);
        };
        let spread = snapshot::get_attr(&subject, "pie/starts-spread")
            .and_then(|spread| spread.boolean())
            .unwrap_or(false);
        let processes = snapshot::get_processes();
        let here = |process: &&snapshot::Process| {
            process.worker.as_ref().is_none_or(|on| *on == worker.id)
        };
        let running = processes
            .iter()
            .filter(here)
            .filter(|process| process.running())
            .count();
        let mut waiting: Vec<&snapshot::Process> = processes
            .iter()
            .filter(here)
            .filter(|process| process.state == ProcessState::Waiting)
            .collect();
        waiting.sort_by_cached_key(|process| {
            (Reverse(key(process)), process.arrival, process.id.clone())
        });
        // At least one runs, however large a lane is.
        let lanes = lanes.max(1);
        if running + waiting.len() <= lanes {
            self.lift();
            return None;
        }
        self.released
            .retain(|id| waiting.iter().any(|process| process.id == *id));
        let mut room = lanes
            .saturating_sub(running)
            .saturating_sub(self.released.len());
        // An idle worker lets one go whatever the count says: a bound or a
        // release that went stale (a lane never handed back) holds no start
        // for good.
        if running == 0 && self.released.is_empty() {
            room = room.max(1);
        }
        let step = worker.step.unwrap_or(0);
        let mut next_due = None;
        if spread && room > 0 {
            // One start a step: lanes started together run short together.
            match self.last_release {
                Some(at) if now < at.saturating_add(step) => {
                    next_due = Some(at.saturating_add(step));
                    room = 0;
                }
                _ => room = 1,
            }
        }
        for process in &waiting {
            if room == 0 {
                break;
            }
            if !self.released.contains(&process.id) {
                self.released.push(process.id.clone());
                self.last_release = Some(now);
                room -= 1;
            }
        }
        let more = waiting
            .iter()
            .any(|process| !self.released.contains(&process.id));
        // While any start is held, look again soon: a lift that waits on an
        // event that never comes (no exit, no attr change) would hold it for
        // good.
        let again = more.then(|| {
            let recheck = now.saturating_add(RECHECK_NS);
            match next_due {
                Some(due) => due.min(recheck),
                None if spread && step > 0 => now.saturating_add(step).min(recheck),
                None => recheck,
            }
        });
        self.write(&processes);
        again
    }

    /// Holds every start but the started and the released.
    fn write(&mut self, processes: &[snapshot::Process]) {
        let mut rows: Vec<(ProcessId, bool)> = processes
            .iter()
            .filter(|process| process.started())
            .map(|process| (process.id.clone(), false))
            .chain(self.released.iter().map(|id| (id.clone(), false)))
            .collect();
        rows.sort();
        rows.dedup();
        if self.written.as_ref() == Some(&rows) {
            return;
        }
        schedule::hold::clear();
        if schedule::hold::set_default(true).is_err() || schedule::hold::set_list(&rows).is_err() {
            schedule::hold::clear();
            self.written = None;
            return;
        }
        self.written = Some(rows);
    }

    /// Before any lane has finished: a request's own demand, its prompt
    /// and output limit and a lane's state (`pie/lane-state-tokens`), is
    /// what it holds at its end. Starts are let go first come, first served
    /// while the started and the released, at their demands, fit the
    /// device's room; one always runs. A request stating neither length is
    /// not held. Below the room no hold is written.
    fn plan_by_demand(
        &mut self,
        now: Mark,
        worker: &snapshot::Worker,
        subject: &Subject,
        key: impl Fn(&snapshot::Process) -> i64,
    ) -> Option<Mark> {
        let Some(room) = worker.device().and_then(|room| room.capacity_tokens) else {
            self.lift();
            return None;
        };
        let state = snapshot::get_attr(subject, "pie/lane-state-tokens")
            .and_then(|state| state.int())
            .map_or(0, |state| u64::try_from(state).unwrap_or(0));
        let demand = |process: &snapshot::Process| -> u64 {
            match (process.prompt_tokens, process.max_tokens) {
                (None, None) => 0,
                (prompt, max) => {
                    u64::from(prompt.unwrap_or(0)) + u64::from(max.unwrap_or(0)) + state
                }
            }
        };
        let processes = snapshot::get_processes();
        let here = |process: &&snapshot::Process| {
            process.worker.as_ref().is_none_or(|on| *on == worker.id)
        };
        let started: Vec<&snapshot::Process> = processes
            .iter()
            .filter(here)
            .filter(|process| process.started())
            .collect();
        let mut waiting: Vec<&snapshot::Process> = processes
            .iter()
            .filter(here)
            .filter(|process| process.state == ProcessState::Waiting)
            .collect();
        waiting.sort_by_cached_key(|process| {
            (Reverse(key(process)), process.arrival, process.id.clone())
        });
        let all: u64 = started
            .iter()
            .chain(waiting.iter())
            .map(|process| demand(process))
            .sum();
        if all <= room {
            self.lift();
            return None;
        }
        self.released
            .retain(|id| waiting.iter().any(|process| process.id == *id));
        let mut used: u64 = started.iter().map(|process| demand(process)).sum::<u64>()
            + waiting
                .iter()
                .filter(|process| self.released.contains(&process.id))
                .map(|process| demand(process))
                .sum::<u64>();
        let mut none_yet = started.is_empty() && self.released.is_empty();
        for process in &waiting {
            if self.released.contains(&process.id) {
                continue;
            }
            let wants = demand(process);
            if !none_yet && used.saturating_add(wants) > room {
                break;
            }
            self.released.push(process.id.clone());
            used = used.saturating_add(wants);
            none_yet = false;
        }
        let more = waiting
            .iter()
            .any(|process| !self.released.contains(&process.id));
        self.write(&processes);
        more.then(|| now.saturating_add(RECHECK_NS))
    }
}

/// Both, for a policy whose own rows are the schedule's.
#[derive(Default)]
pub struct Defaults {
    pub cache: IdleCache,
    pub seats: SeatToEnd,
}

impl Defaults {
    /// After the call's events: [`SeatToEnd::plan`].
    pub fn plan(&mut self, now: Mark, key: impl Fn(&snapshot::Process) -> i64) -> Option<Mark> {
        self.cache.plan();
        self.seats.plan(now, key)
    }
}
