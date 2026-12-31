use std::sync::Arc;
use std::sync::atomic::Ordering;

use crate::store::kv::page_table::ReclaimQuote;

use super::error::{PlannerError, StarveCause};
use super::holdings::{held_page_count, held_rs_units};
use super::proc::Residency;
use super::wait::{EntryKey, WaitKind};
use super::{ProcessId, ResidencyPlanner};

impl ResidencyPlanner {
    /// Every tier full, the stall's head with no move left (its victims'
    /// moves found no room below, nothing in flight): the would-be victim,
    /// the lowest of the residents but the head in the policy's order
    /// (priority, then first come), fails by name with every tier's room
    /// ([`PlannerError::TiersFull`]), its room freed for the others; with
    /// none resident, the lowest of the parked (their room below frees for
    /// the moves). Over-demand with room below waits and moves; only no
    /// room anywhere ends a process (the simulation's Metal seed 74 and
    /// field seed 401: the disk full of the evicted, every candidate's move
    /// refused below, all processes stalled for good). `chosen`: the victim
    /// already named (an eviction whose copy below found the tier full).
    /// First every resident's move is read against the room below
    /// ([`Self::victim_room`]): one that fits is suspended for the head,
    /// and no one fails. Each failure logs its census (each tier's room,
    /// the victim's need there, the checks that kept it from the picks).
    /// Whether one was failed or suspended.
    pub(super) fn fail_tiers_full(self: &Arc<Self>, chosen: Option<ProcessId>) -> bool {
        // Who holds room a failure frees: device kv or guest state. A
        // process holding none (one not admitted yet, at a gate before its
        // first ask) frees nothing failed, and its wait is no planner wait
        // a failure reaches (the simulation's Metal seed 42: one failed at
        // admission never departed, its kill in flight for good).
        let (model, engine) = self.port.locus();
        let pids: Vec<ProcessId> = self.with_inner(|inner| inner.procs.keys().copied().collect());
        let holding: std::collections::HashSet<ProcessId> = pids
            .into_iter()
            .filter(|&pid| {
                held_page_count(pid, model, engine)
                    > super::holdings::swapped_page_count(pid, model, engine)
                    || self.port.guest_pages_of(pid) > 0
                    || self.port.guest_fixed_pages_of(pid).is_some()
            })
            .collect();
        if self.fail_a_hopeless_head() {
            return true;
        }
        // Before anyone fails, every resident's move is read against the
        // room below, lowest in the policy's order first: one whose
        // eviction the tiers below take (its kv pages and its guest state
        // on the device within the swap room, after the idle cache its
        // keys let go) is suspended for the head, never a process failed.
        // One the anti-thrash rules hold for this head (restored past it,
        // or it was evicted for this one) is passed by: moved again for
        // the same head, it would go round with it. Only with no resident's
        // move fitting below does one fail.
        let residents: Vec<ProcessId> = self.with_inner(|inner| {
            let head = inner.unmet_head().map(|(_, head)| head.pid);
            let mut residents: Vec<_> = inner
                .procs
                .iter()
                .filter(|(pid, proc)| {
                    Some(**pid) != head
                        && Some(**pid) != chosen
                        && proc.admitted
                        && holding.contains(*pid)
                        && !inner.killing.contains(*pid)
                        && proc.state == Residency::Resident
                })
                .map(|(pid, proc)| ((proc.rank(), proc.seq, *pid), *pid))
                .collect();
            residents.sort_by_key(|a| std::cmp::Reverse(a.0));
            residents.into_iter().map(|(_, pid)| pid).collect()
        });
        let mut held_back = Vec::new();
        for &pid in &residents {
            let (fits, room, expected) = self.victim_room(pid);
            if !fits {
                continue;
            }
            let protected = self.with_inner(|inner| {
                let head = inner.unmet_head().map(|(_, head)| head.pid);
                head.is_some_and(|head| {
                    inner.evicted_for_by(head, pid)
                        || inner
                            .procs
                            .get(&pid)
                            .is_some_and(|proc| proc.restored_past.contains(&head))
                })
            });
            if protected {
                held_back.push(pid);
                continue;
            }
            if self.suspend_for_head(pid, expected) {
                tracing::warn!(pid = %pid, %room, "planner: tiers_full averted: a resident's move fits below, so it is suspended");
                return true;
            }
            held_back.push(pid);
        }
        let Some(victim) = self.with_inner(|inner| {
            let head = inner.unmet_head().map(|(_, head)| head.pid);
            let lowest = |resident: bool| {
                inner
                    .procs
                    .iter()
                    .filter(|(pid, proc)| {
                        Some(**pid) != head
                            && proc.admitted
                            && !proc.holder
                            && holding.contains(*pid)
                            && !inner.killing.contains(*pid)
                            && (proc.state == Residency::Resident) == resident
                    })
                    .max_by_key(|(pid, proc)| (proc.rank(), proc.seq, **pid))
                    .map(|(pid, _)| *pid)
            };
            chosen
                .filter(|pid| inner.procs.get(pid).is_some_and(|proc| !proc.holder))
                .filter(|pid| !inner.killing.contains(pid))
                .or_else(|| lowest(true))
                .or_else(|| lowest(false))
        }) else {
            return false;
        };
        let (fits, room, _) = self.victim_room(victim);
        tracing::warn!(
            pid = %victim,
            fits,
            residents = residents.len(),
            fitting_residents = held_back.len(),
            held_back = ?held_back,
            %room,
            "planner: tiers_full census: the victim's move against each tier's room"
        );
        let head = self.with_inner(|inner| inner.unmet_head().map(|(_, head)| head.pid));
        let need = self.with_inner(|inner| {
            inner.unmet_head().map_or(0, |(_, head)| match head.kind {
                WaitKind::BindRoom { pages, .. } => pages,
                _ => head.kv_need(),
            })
        });
        let tiers = PlannerError::TiersFull {
            need,
            held: self.device_pages_held(victim),
            device: self.port.device_stats(),
            host: self.port.host_stats(),
            disk: self.port.disk_stats(),
        };
        if !self.end_process(victim, tiers, None) {
            return false;
        }
        tracing::warn!(pid = %victim, head = ?head, reason = %tiers.lead(format!("planner: {tiers}")), "planner: a process fails: every tier is full");
        true
    }

    /// Fails the head by name, for good, where it holds the device alone and
    /// asks more than stands free beside what it holds: nobody is left whose
    /// end would serve it, and asked again it would stand here again
    /// ([`PlannerError::Hog`]). Whether it did.
    fn fail_a_hopeless_head(self: &Arc<Self>) -> bool {
        let head = self.with_inner(|inner| {
            let (_, head) = inner.unmet_head()?;
            let need = match head.kind {
                WaitKind::BindRoom { pages, .. } => pages,
                WaitKind::Allocation { rise: false, .. } => head.kv_need(),
                _ => return None,
            };
            Some((head.pid, need))
        });
        let Some((pid, need)) = head else {
            return false;
        };
        let (free, _) = self.port.device_stats();
        // Guest state a shard placed for another is room its end gives.
        if need <= free || !self.port.guest_state_all_of(pid) || !self.alone_on_device(pid) {
            return false;
        }
        let held = self.device_pages_held(pid);
        let total = held.saturating_add(free);
        let hog = PlannerError::Hog { need, held, total };
        if !self.end_process(pid, hog, None) {
            return false;
        }
        tracing::warn!(%pid, reason = %hog.coded(), "planner: a process fails: it holds the device alone and asks more than is left");
        true
    }

    /// The device pages `pid`'s kv and guest state take.
    pub(super) fn device_pages_held(&self, pid: ProcessId) -> u32 {
        let (model, engine) = self.port.locus();
        let guest = u32::try_from(self.port.guest_device_pages_of(pid)).unwrap_or(u32::MAX);
        held_page_count(pid, model, engine)
            .saturating_sub(super::holdings::swapped_page_count(pid, model, engine))
            .saturating_add(guest)
    }

    /// Fails `victim` with `error`: each of its waits ends with it (an
    /// allocation's outcome, a bind's or a restore's wait gone from the
    /// queue), and the process is terminated with the error's text, which
    /// its client reads. An expired allocation only gets the error: its
    /// program, not ended, can still return what it has, and its later asks
    /// get the same error. Whether it failed now (not one failing already).
    pub(super) fn end_process(
        self: &Arc<Self>,
        victim: ProcessId,
        error: PlannerError,
        request: Option<EntryKey>,
    ) -> bool {
        let Some((signal, notify, terminate)) = self.with_inner(|inner| {
            let terminate = match request {
                Some(key) => {
                    let (head, waiter) = inner.unmet_head()?;
                    if (head.1, waiter.pid) != (key.1, victim)
                        || !inner.no_work_in_progress()
                        || !inner.stall_expired(waiter)
                    {
                        return None;
                    }
                    !matches!(waiter.kind, WaitKind::Allocation { .. })
                }
                None => true,
            };
            if inner.killing.contains(&victim) {
                return None;
            }
            if terminate {
                inner.killing.insert(victim);
            }
            inner.failed.insert(victim, error);
            inner.handed.insert(victim, error);
            let mut notify = Vec::new();
            let keys: Vec<EntryKey> = inner
                .queue
                .iter()
                .filter(|(_, waiter)| waiter.pid == victim)
                .map(|(&key, _)| key)
                .collect();
            for key in keys {
                let Some(waiter) = inner.queue.get_mut(&key) else {
                    continue;
                };
                match &mut waiter.kind {
                    WaitKind::Allocation {
                        outcome,
                        notify: wake,
                        ..
                    } if outcome.is_none() => {
                        *outcome = Some(Err(error));
                        notify.push(wake.clone());
                    }
                    WaitKind::BindRoom { notify: wake, .. } => {
                        notify.push(wake.clone());
                        inner.queue.remove(&key);
                    }
                    WaitKind::Restore { .. } => {
                        inner.queue.remove(&key);
                    }
                    WaitKind::Allocation { .. } => {}
                }
            }
            let signal = inner.procs.get(&victim).map(|proc| proc.signal.clone());
            Some((signal, notify, terminate))
        }) else {
            return false;
        };
        let reason = error.coded();
        self.stats.starvations.fetch_add(1, Ordering::Relaxed);
        crate::scheduler::worker::notify_process_resume(victim);
        if let Some(signal) = signal {
            signal.notify_waiters();
        }
        for wake in notify {
            wake.notify_waiters();
        }
        if terminate {
            crate::inferlet::process::terminate_by(victim, Err(reason), crate::policy::By::Host);
        }
        self.poke();
        true
    }

    /// Whether `victim`'s eviction lands below: its kv pages (quoted
    /// whole) within the swap room (host, then disk, with the idle cache
    /// its keys let go), its suspendable state within the host rows (else
    /// it stays on the device, as a pick's does). With the census: each
    /// tier's free room, the victim's need on each, and the last plan's
    /// end and the checks that kept the victim from its picks.
    pub(super) fn victim_room(
        self: &Arc<Self>,
        victim: ProcessId,
    ) -> (bool, String, super::reclaim::Reclaim) {
        let (model, engine) = self.port.locus();
        let quote = crate::inferlet::process::residency::kv_reclaim_quotes(
            &[victim],
            model,
            engine,
            u32::MAX,
        )
        .pop()
        .flatten();
        let pages = match quote {
            Some(ReclaimQuote::Pages(pages)) => pages,
            _ => 0,
        };
        let rs = super::holdings::suspendable_rs_units(victim, model, engine);
        let room = self.swap_room();
        let guest = self.port.guest_pages_of(victim);
        let guest_device = self.port.guest_device_pages_of(victim);
        let resident = self.with_inner(|inner| {
            inner
                .procs
                .get(&victim)
                .is_some_and(|proc| proc.state == Residency::Resident)
        });
        // Its move takes below its kv pages and the guest state it still
        // holds on the device (live parts park to the host, else the disk
        // tier's slot file; [`crate::store::roles`]).
        // What the shard placed stays whatever moves: with nothing beside it
        // to move, its eviction gives no room.
        let fixed = self.port.guest_fixed_pages_of(victim);
        let need = pages.saturating_add(
            u32::try_from(guest_device.saturating_sub(fixed.unwrap_or(0))).unwrap_or(u32::MAX),
        );
        let fits = need <= room.pages && (fixed.is_none() || need > 0);
        let (device_free, device_total) = self.port.device_stats();
        let (host_free, host_total) = self.port.host_stats();
        let (disk_free, disk_total) = self.port.disk_stats();
        let (host_idle, disk_idle) = self.port.idle_below_device();
        let held = held_page_count(victim, model, engine);
        let swapped = super::holdings::swapped_page_count(victim, model, engine);
        let checks = self.with_inner(|inner| {
            let head = inner
                .unmet_head()
                .map(|(_, head)| (head.pid, inner.procs.get(&head.pid).map(|proc| proc.rank())));
            let plan = inner
                .last_plan
                .as_ref()
                .map(|end| (end.ended, end.unhostable.contains(&victim)));
            let proc = inner.procs.get(&victim);
            let head_pid = head.map(|(pid, _)| pid);
            format!(
                "head={:?} last_plan={plan:?} state={:?} rank={:?} head_rank={:?} unfired={:?} \
                 unfired_protects={} restored_past_head={:?} last_resort_for_head={:?} \
                 evicted_for_by_head={:?} bind_served={} host_swap_blocked={} prepare_blocked={} \
                 idle={:?} held={:?} bind_waiting={:?} fires={:?}",
                head_pid,
                proc.map(|proc| proc.state),
                proc.map(|proc| proc.rank()),
                head.and_then(|(_, rank)| rank),
                proc.map(|proc| proc.unfired),
                inner.unfired_protects(victim),
                proc.zip(head_pid)
                    .map(|(proc, head)| proc.restored_past.contains(&head)),
                proc.zip(head_pid)
                    .map(|(proc, head)| proc.last_resort_for == Some(head)),
                head_pid.map(|head| inner.evicted_for_by(head, victim)),
                inner.bind_served(victim),
                inner.host_swap_blocked.contains(&victim),
                inner.prepare_blocked.contains(&victim),
                proc.map(|proc| proc.idle),
                proc.map(|proc| proc.held),
                proc.map(|proc| proc.bind_waiting),
                proc.map(|proc| proc.fires),
            )
        });
        let census = format!(
            "device free {device_free}/{device_total} pages ({} whole chunks free); \
             host free {host_free}/{host_total} (+{host_idle} idle it lets go); \
             disk free {disk_free}/{disk_total} (+{disk_idle} idle); host/disk are slot tiers, \
             no compaction changes them; swap room {} pages, host rs rows {:?}; \
             victim holds {held} device kv pages ({swapped} swapped), {guest} guest pages ({guest_device} on the device), \
             suspendable rs {rs:?}; resident={resident}: its move takes {need} pages below \
             (kv quote {quote:?}), its rs {} below; {checks}",
            self.port.free_chunks(),
            room.pages,
            room.rs,
            if room.rs.covers(rs) {
                "goes"
            } else {
                "stays on the device (no host rows)"
            },
        );
        let expected = super::reclaim::Reclaim {
            pages,
            rs: if room.rs.covers(rs) {
                rs
            } else {
                crate::store::rs::RsUnits::default()
            },
        };
        (fits, census, expected)
    }

    /// A resident victim whose move the tiers below take is suspended for
    /// the stalled head, as the victim set's picks are ([`Self::victim_room`]):
    /// evicted for it, its restore waits until that head is served. Whether
    /// its eviction began.
    fn suspend_for_head(
        self: &Arc<Self>,
        victim: ProcessId,
        expected: super::reclaim::Reclaim,
    ) -> bool {
        let wake = self.with_inner(|inner| {
            let head = inner.unmet_head().map(|(_, head)| head.pid);
            let queued = inner.queue.values().any(|waiter| {
                waiter.pid == victim
                    && waiter.is_unmet()
                    && !matches!(waiter.kind, WaitKind::Restore { .. })
            });
            let proc = inner.procs.get(&victim)?;
            if proc.state != Residency::Resident
                || inner.killing.contains(&victim)
                || (proc.holder && (!proc.idle || inner.prepare_blocked.contains(&victim)))
            {
                return None;
            }
            let wake = inner.begin_eviction(victim, expected);
            if let Some(proc) = inner.procs.get_mut(&victim) {
                proc.evicted_for = head;
                proc.evicted_queued = queued;
            }
            Some(wake)
        });
        let Some(wake) = wake else {
            return false;
        };
        tracing::warn!(pid = %victim, "planner: tiers_full averted: the victim's move fits below, so it is suspended");
        self.start_evictions(wake, vec![victim]);
        true
    }

    pub(super) fn check_rs_starvation(self: &Arc<Self>, key: EntryKey) {
        if !self.is_wedged() || self.waits_on_policy() {
            return;
        }
        let Some((pid, need)) = self.with_inner(|inner| {
            inner
                .queue
                .get(&key)
                .map(|waiter| (waiter.pid, waiter.rs_need()))
        }) else {
            return;
        };
        let (free, total) = self.port.rs_stats();
        if free.covers(need) {
            self.poke();
            return;
        }
        if !self.is_wedged() {
            return;
        }
        // What the head itself holds is not coming back while it waits, so
        // past that the pool is too small for it; short of that, the slots
        // are held by processes no suspend can move, and a restart frees them.
        let (model, engine) = self.port.locus();
        let held = held_rs_units(pid, model, engine);
        let restore = self.with_inner(|inner| {
            inner
                .queue
                .get(&key)
                .is_some_and(|waiter| matches!(waiter.kind, WaitKind::Restore { .. }))
        });
        if restore || total.covers(need.add(held)) {
            self.check_starvation(StarveCause::NoRsSlots);
            return;
        }
        let notify = self.with_inner(|inner| {
            match inner.unmet_head() {
                Some((head, _)) if head == key => {}
                _ => return None,
            }
            let waiter = inner.queue.get_mut(&key)?;
            let WaitKind::Allocation {
                notify, outcome, ..
            } = &mut waiter.kind
            else {
                return None;
            };
            if outcome.is_some() {
                return None;
            }
            *outcome = Some(Err(PlannerError::RsHog { need, held, total }));
            Some(notify.clone())
        });
        if let Some(notify) = notify {
            self.stats.hog_failures.fetch_add(1, Ordering::Relaxed);
            tracing::warn!(
                %need,
                %free,
                %held,
                %total,
                "planner: RS ask past the pool — failing the head"
            );
            notify.notify_waiters();
        }
    }

    pub(super) fn check_starvation(self: &Arc<Self>, cause: StarveCause) {
        if !self.is_wedged() {
            return;
        }
        // The policy's answer the planner gives itself: idle cache and
        // checkpoints go now, for what the head lacks, and that is a step
        // (its room plans again). Found none, it waits on no answer.
        if self.waits_on_policy() {
            let kv_pages = self
                .with_inner(|inner| inner.unmet_head().map(|(_, head)| head.kv_need()))
                .unwrap_or(0)
                .max(self.port.chunks_as_pages(1))
                .max(1);
            let short = super::pool::IdleShort {
                kv_pages,
                rs: true,
                chunks: 0,
            };
            if self.reclaim_idle_once(short) != super::residency_planner::IdleOutcome::Nothing {
                self.poke();
                return;
            }
            if self.waits_on_policy() {
                return;
            }
        }
        // Idle cache on its way to the host is neither dropped nor swept
        // while it moves, and frees its device pages when it lands (which
        // pokes the planner): the pool is not starved, it is waiting.
        if self.demoting.load(Ordering::Acquire) || self.sweeping.load(Ordering::Acquire) {
            return;
        }
        if self.salvage_free_pages() {
            self.poke();
            return;
        }
        if cause == StarveCause::NoEligibleVictim && self.last_resort_evict() {
            return;
        }
        if !self.is_wedged() {
            return;
        }
        if self.salvage_free_pages() {
            self.poke();
            return;
        }
        if self.serve_from_hoard() {
            return;
        }
        let (free, total) = self.port.device_stats();
        if self.with_inner(|inner| inner.kill_in_flight()) {
            return;
        }
        // A head past the pool with what it holds itself fails: restarting
        // it would only replay it into the same wall.
        if let Some((head, pid)) =
            self.with_inner(|inner| inner.unmet_head().map(|(k, w)| (k, w.pid)))
            && self.check_hog(head, pid)
        {
            return;
        }
        // What a reader holds comes back as it ends: no one fails for it.
        if self.port.readers_hold() {
            return;
        }
        let Some(victim_key) = self.pick_starvation_victim(cause) else {
            return;
        };
        // A victim that alone holds anything in the pool, with nothing of
        // it running, replays into the same stall: it fails, not restarts.
        let cause = match self.with_inner(|inner| inner.queue.get(&victim_key).map(|w| w.pid)) {
            Some(victim) if self.sole_holder(victim) => StarveCause::SoleHolder,
            _ => cause,
        };
        // The head itself picked, short only of room others hold that no
        // move frees now (no eligible victim), its need fitting the pool
        // alone: it waits (the user's ruling: no waiter that fits alone
        // gives up). The holders' completions, a room change or an arrival
        // plan again; the stall is named meanwhile (`dump_stall`). Failed
        // here, a rise that fit was refused once its holders' moves found
        // nothing to move.
        // So too any other waiter picked: one that fits the pool alone is
        // never failed for another's room (seed 3243: a decoder's one-page
        // ask failed for a head behind a full disk, the pool able to serve
        // both in turn).
        let victim_fits_alone = self.with_inner(|inner| {
            inner
                .queue
                .get(&victim_key)
                .map(|victim| victim.kv_need() <= total)
        });
        if victim_fits_alone == Some(true) {
            return;
        }
        let (rs_free, rs_total) = self.port.rs_stats();
        let notify = self.with_inner(|inner| {
            let (_, head) = inner.unmet_head()?;
            // A head the pools already cover is served next, so a kill would
            // free nothing it lacks. One short of state alone is not covered
            // by the pages it has.
            let servable = (inner.accum.len() as u32) >= head.kv_need()
                && self.port.rs_fits(rs_free, head.rs_need());
            if servable || !inner.evicting.is_empty() {
                return None;
            }
            let victim = inner.queue.get_mut(&victim_key)?;
            let victim_pid = victim.pid;
            let WaitKind::Allocation {
                demand,
                notify,
                outcome,
                ..
            } = &mut victim.kind
            else {
                return None;
            };
            if outcome.is_some() {
                return None;
            }
            // A shared pool routes a state shortfall as kv pages to park: an
            // ask whose pages stand free lacked the state, and says so.
            let state = (cause == StarveCause::NoRsSlots || !self.port.rs_fits(rs_free, demand.rs))
                .then_some((demand.rs, rs_free, rs_total));
            *outcome = Some(Err(PlannerError::Starved {
                need: demand.kv_pages,
                free,
                total,
                cause,
                state,
            }));
            let notify = notify.clone();
            inner.killing.insert(victim_pid);
            Some((notify, victim_pid))
        });
        if let Some((notify, victim_pid)) = notify {
            self.stats.starvations.fetch_add(1, Ordering::Relaxed);
            let restarting = cause != StarveCause::SoleHolder
                && crate::inferlet::process::request_restart(victim_pid);
            if restarting {
                self.stats
                    .starvation_restarts
                    .fetch_add(1, Ordering::Relaxed);
                tracing::info!(
                    cause = ?cause,
                    pid = %victim_pid,
                    "planner: pool starved — reclaiming a restartable process, its work is re-queued"
                );
            } else {
                tracing::warn!(
                    cause = ?cause,
                    pid = %victim_pid,
                    "planner: pool starved with no reclaim path — failing the youngest parked ask that holds pages"
                );
            }
            notify.notify_waiters();
        }
    }

    /// `pid` holds all that is held in the pool: no other process holds kv
    /// pages or state or guest state on the device
    /// ([`super::PoolPort::holds_device_room`]: its instances' scratch, its
    /// parked role slots lying there), none is on its way back, and no idle
    /// cache could go.
    /// Stalled (nothing of it in flight), it is stuck on what it holds
    /// itself, and a restart frees only that to ask for the same again.
    pub(super) fn sole_holder(&self, pid: ProcessId) -> bool {
        let (model, engine) = self.port.locus();
        let (others, quiet) = self.with_inner(|inner| {
            let others: Vec<ProcessId> = inner
                .procs
                .keys()
                .filter(|other| **other != pid)
                .copied()
                .collect();
            (others, inner.evicting.is_empty())
        });
        quiet
            && self.port.reclaimable_idle() == 0
            && others.into_iter().all(|other| {
                held_page_count(other, model, engine) == 0
                    && held_rs_units(other, model, engine).is_zero()
                    && !self.port.holds_device_room(other)
            })
    }

    /// `pid` alone holds room on the device: every other process holds
    /// none there (moved off it whole, or holding nothing), none is on its
    /// way anywhere, and no idle cache could go. What [`Self::sole_holder`]
    /// reads, past state a move took off the device: room only `pid`'s own
    /// end gives back.
    pub(super) fn alone_on_device(&self, pid: ProcessId) -> bool {
        let (model, engine) = self.port.locus();
        let Some(others) = self.with_inner(|inner| {
            inner.evicting.is_empty().then(|| {
                inner
                    .procs
                    .iter()
                    .filter(|(other, _)| **other != pid)
                    .map(|(other, proc)| (*other, proc.state))
                    .collect::<Vec<_>>()
            })
        }) else {
            return false;
        };
        self.port.reclaimable_idle() == 0
            && others.into_iter().all(|(other, state)| {
                let off = state == Residency::Evicted
                    || (held_page_count(other, model, engine)
                        <= super::holdings::swapped_page_count(other, model, engine)
                        && held_rs_units(other, model, engine)
                            .sub(super::holdings::swapped_rs_units(other, model, engine))
                            .is_zero());
                off && !self.port.holds_device_room(other)
            })
    }

    fn pick_starvation_victim(&self, cause: StarveCause) -> Option<EntryKey> {
        let candidates: Vec<(EntryKey, ProcessId)> = self.with_inner(|inner| {
            inner
                .queue
                .iter()
                .rev()
                .filter(|(_, waiter)| {
                    matches!(&waiter.kind, WaitKind::Allocation { outcome: None, .. })
                })
                .map(|(key, waiter)| (*key, waiter.pid))
                .collect()
        });
        let fallback = candidates.first().map(|(key, _)| *key);
        let (model, engine) = self.port.locus();
        let mut first_holder = None;
        for restartable_only in [true, false] {
            let selected: Vec<(EntryKey, ProcessId)> = candidates
                .iter()
                .filter(|(_, pid)| {
                    !restartable_only || crate::inferlet::process::is_restartable(*pid)
                })
                .copied()
                .collect();
            if selected.is_empty() {
                continue;
            }
            let pids: Vec<ProcessId> = selected.iter().map(|(_, pid)| *pid).collect();
            let quotes =
                crate::inferlet::process::residency::kv_reclaim_quotes(&pids, model, engine, 1);
            for ((key, pid), quote) in selected.iter().zip(quotes) {
                // A restart frees what the stall lacks: pages, or the state
                // slots (windows included) a stuck restore waits on.
                let holds = match cause {
                    StarveCause::NoRsSlots => !held_rs_units(*pid, model, engine).is_zero(),
                    _ => matches!(quote, Some(ReclaimQuote::Pages(pages)) if pages > 0),
                };
                if holds {
                    if restartable_only {
                        return Some(*key);
                    }
                    first_holder.get_or_insert(*key);
                    break;
                }
            }
        }
        first_holder.or(fallback)
    }

    fn transfers_in_flight(&self) -> bool {
        self.with_inner(|inner| {
            !inner.evicting.is_empty()
                || inner
                    .procs
                    .values()
                    .any(|proc| proc.state == Residency::Restoring)
        })
    }

    pub(super) fn check_hog(self: &Arc<Self>, head_key: EntryKey, head_pid: ProcessId) -> bool {
        if self.transfers_in_flight() {
            return false;
        }
        let (model, engine) = self.port.locus();
        let held = held_page_count(head_pid, model, engine);
        let (_, total) = self.port.device_stats();
        // The total is net of the channels the head's own passes hold, which
        // come back as those run: what fits beside none of them waits.
        let own = self.port.guest_fixed_pages_of(head_pid).unwrap_or(0);
        let most = total.saturating_add(u32::try_from(own).unwrap_or(u32::MAX));
        // Its state's slots and its buffered rows open chunks of one pool:
        // each may fit beside what it holds, and all of them not.
        let asks = self.with_inner(|inner| {
            let head = inner.queue.get(&head_key)?;
            let (kv_pages, rs) = (head.kv_need(), head.rs_need());
            (rs != crate::store::rs::RsUnits::default()).then_some(super::Demand { kv_pages, rs })
        });
        let past = asks.map_or(0, |asks| {
            let chunks = self.port.chunks_past_device(head_pid, asks);
            self.port.chunks_as_pages(chunks)
        });
        let notify = self.with_inner(|inner| {
            let waiter = inner.queue.get_mut(&head_key)?;
            let WaitKind::Allocation {
                demand,
                notify,
                outcome,
                rise,
                ..
            } = &mut waiter.kind
            else {
                return None;
            };
            let need = demand.kv_pages;
            // A rise moves the requester's own pages, holding none past its
            // grant: what one process holds the load seats beside the
            // largest rung, so a rise is no hog.
            let hog = need.saturating_add(held) > most;
            if outcome.is_some() || *rise || (!hog && past == 0) {
                return None;
            }
            *outcome = Some(Err(if hog {
                PlannerError::Hog { need, held, total }
            } else {
                PlannerError::PastDevice {
                    need: total.saturating_add(past),
                    total,
                    runs: None,
                    lacks: self.port.pages_bytes(past),
                }
            }));
            Some(notify.clone())
        });
        let Some(notify) = notify else {
            return false;
        };
        self.stats.hog_failures.fetch_add(1, Ordering::Relaxed);
        notify.notify_waiters();
        true
    }
}
