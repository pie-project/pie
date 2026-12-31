use std::collections::HashSet;
use std::sync::Arc;
use std::sync::atomic::Ordering;

use crate::store::kv::page_table::ReclaimQuote;
use crate::store::rs::RsUnits;

use super::error::StarveCause;
use super::grant::AllocationGrant;
use super::holdings::suspendable_rs_units;
use super::plan::ServeOutcome;
use super::pool::RunNeed;
use super::proc::Residency;
use super::rank::Rank;
use super::reclaim::Reclaim;
use super::victim::{Victim, VictimSet};
use super::wait::{EntryKey, WaitKind, Waiter};
use super::{ProcessId, ResidencyPlanner};

/// Plan ends that wait for room something in flight gives back: chosen
/// with nothing in flight, each is a planner bug ([`ResidencyPlanner::plan_ended`]).
const WAITS_ON_FLIGHT: &[&str] = &[
    "something in flight",
    "kv on its way",
    "once room is given back",
    "waits for the restored one's bind to fire",
];

// The ends of the quiet waits said on this thread, for the simulation to
// fail by name.
#[cfg(test)]
thread_local! {
    pub(super) static QUIET_WAITS: std::cell::RefCell<Vec<String>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

impl ResidencyPlanner {
    pub(super) fn quote_and_pick(
        &self,
        candidates: Vec<(ProcessId, Rank)>,
        deficit: Reclaim,
        room: Reclaim,
        state_pages: u32,
        model: usize,
        engine: usize,
    ) -> (Vec<(ProcessId, Reclaim)>, Vec<ProcessId>) {
        let mut ordered: Vec<(ProcessId, Rank, bool)> = candidates
            .into_iter()
            .map(|(pid, rank)| {
                let quiescent =
                    crate::inferlet::process::residency::kv_lease_quiescent(pid, model, engine);
                (pid, rank, quiescent)
            })
            .collect();
        ordered.sort_by_key(|&(_, rank, quiescent)| victim_order(rank, quiescent));
        let pids: Vec<ProcessId> = ordered.iter().map(|(pid, ..)| *pid).collect();
        // On a shared pool the state a victim parks frees chunks kv takes:
        // it is worth that many kv pages to a head short of kv.
        let rs_quotes: Vec<(RsUnits, u32)> = pids
            .iter()
            .map(|&pid| {
                let rs = suspendable_rs_units(pid, model, engine);
                (rs, self.port.rs_as_pages(rs))
            })
            .collect();
        Self::pick_with_budget_escalation(
            &pids,
            &rs_quotes,
            deficit,
            room,
            state_pages,
            |pids, budget| {
                crate::inferlet::process::residency::kv_reclaim_quotes(pids, model, engine, budget)
            },
        )
    }

    fn pick_with_budget_escalation(
        pids: &[ProcessId],
        rs_quotes: &[(RsUnits, u32)],
        deficit: Reclaim,
        room: Reclaim,
        state_pages: u32,
        quote: impl Fn(&[ProcessId], u32) -> Vec<Option<ReclaimQuote>>,
    ) -> (Vec<(ProcessId, Reclaim)>, Vec<ProcessId>) {
        // A pick moves its pages whole, so every candidate is quoted when
        // slots, not pages, are what the head lacks.
        let budget = if !deficit.rs.is_zero() {
            u32::MAX
        } else {
            deficit.pages
        };
        let (picks, unhostable) = Self::pick_from_quotes(
            pids,
            quote(pids, budget),
            rs_quotes,
            deficit,
            room,
            state_pages,
        );
        let covered = picks
            .iter()
            .fold(Reclaim::default(), |sum, &(_, pick)| sum.add(pick));
        if !covered.covers(deficit) && !unhostable.is_empty() {
            return Self::pick_from_quotes(
                pids,
                quote(pids, u32::MAX),
                rs_quotes,
                deficit,
                room,
                state_pages,
            );
        }
        (picks, unhostable)
    }

    /// Picks candidates in order until what they free covers the deficit.
    /// A pick's pages move whole, so one whose pages exceed the room left
    /// is unhostable; its rs slots park only when host rows hold them all,
    /// and stay on the device otherwise. One that adds nothing the head
    /// still lacks stays. Each quote's rs comes with what it is worth in kv
    /// pages (on a shared pool the chunks it frees; else 0), which counts
    /// toward the head's pages.
    ///
    /// Of `deficit.pages`, `state_pages` stand for state the head lacks on a
    /// shared pool. A victim whose own state the host cannot take would
    /// park its kv and leave its record where it lies, freeing no chunk
    /// that state opens: it is picked only for kv the head itself lacks.
    pub(super) fn pick_from_quotes(
        pids: &[ProcessId],
        quotes: Vec<Option<ReclaimQuote>>,
        rs_quotes: &[(RsUnits, u32)],
        deficit: Reclaim,
        room: Reclaim,
        state_pages: u32,
    ) -> (Vec<(ProcessId, Reclaim)>, Vec<ProcessId>) {
        let kv_part = deficit.pages.saturating_sub(state_pages);
        let mut picks = Vec::new();
        let mut unhostable = Vec::new();
        let (mut covered, mut room) = (Reclaim::default(), room);
        for ((&pid, quote), &(rs, worth)) in pids.iter().zip(quotes).zip(rs_quotes) {
            if covered.covers(deficit) {
                break;
            }
            let pages = match quote {
                Some(ReclaimQuote::Pages(pages)) => pages,
                _ => 0,
            };
            let stranded = !rs.is_zero() && !room.rs.covers(rs);
            let (rs, worth) = if stranded {
                (RsUnits::default(), 0)
            } else {
                (rs, worth)
            };
            let frees = Reclaim { pages, rs };
            let wanted = if stranded && state_pages > 0 {
                kv_part
            } else {
                deficit.pages
            };
            let helps = (pages.saturating_add(worth) > 0 && covered.pages < wanted)
                || (rs.slots > 0 && covered.rs.slots < deficit.rs.slots)
                || (rs.pages > 0 && covered.rs.pages < deficit.rs.pages);
            if !helps {
                continue;
            }
            if !frees.fits(room) {
                unhostable.push(pid);
                continue;
            }
            room = room.sub(frees);
            covered = covered.add(Reclaim {
                pages: pages.saturating_add(worth),
                rs,
            });
            picks.push((pid, frees));
        }
        (picks, unhostable)
    }

    /// Free and total slots suspended kv can go to.
    pub(super) fn swap_stats(&self) -> (u32, u32) {
        self.port.host_stats()
    }

    /// The room below the device: swap slots for pages, host rows for rs.
    pub(super) fn swap_room(&self) -> Reclaim {
        Reclaim {
            pages: self.swap_stats().0,
            rs: self.port.rs_host_stats().0,
        }
    }

    /// The pages the planner gathered for its heads, unwritten, taken again,
    /// the fullest chunks first (no copy: the chunks only they held stand
    /// free at once). True where a chunk came free, or where they could not
    /// be had again: the head is planned on what stands now.
    pub(super) fn repack_gathered(self: &Arc<Self>, head: ProcessId) -> bool {
        // Packed once with nothing landed since, the head would gather its
        // pages again from the chunks the packing freed and pack them again,
        // pass after pass: packed again only once something has landed.
        let landed = self.landed();
        if self.repacked_at.load(Ordering::Acquire) == landed {
            return false;
        }
        let before = self.port.free_chunks();
        let gathered = self.with_inner(|inner| std::mem::take(inner.accum.lend()));
        if gathered.is_empty() {
            return false;
        }
        let count = gathered.len();
        let packed = self.port.repack_device(gathered);
        let taken = packed.len() == count;
        self.with_inner(|inner| inner.accum.lend().extend(packed));
        if !taken {
            // Given back and not had again: the head gathers them anew, and
            // may pack them then though nothing has landed.
            self.returns.given();
            return true;
        }
        let freed = self.port.free_chunks().saturating_sub(before);
        if freed == 0 {
            return false;
        }
        self.repacked_at.store(landed, Ordering::Release);
        tracing::debug!(
            %head,
            freed,
            "planner: the pages gathered for the heads are taken again, the fullest chunks first"
        );
        self.returns.given();
        true
    }

    /// The pages of idle cache to let go for a head short of `chunks` whole
    /// chunks, `in_runs` of its ask in runs, past the chunks that hold nothing
    /// else. `None`: no cache goes for it at all.
    ///
    /// Where the pool packs what is held, as many as the chunks hold, for
    /// the pack between the reclaims makes chunks of them; none where all cache
    /// gone and what stays laid together would leave too few, for it would go
    /// for nothing, and a resident is moved first; and none for a restore while
    /// something in flight may yet free its room.
    ///
    /// Where it does not pack, the runs' pages: a resident's pages and cache
    /// share their chunks there, and neither frees one before the other goes.
    pub(super) fn idle_for_chunks(&self, chunks: u32, in_runs: u32, restore: bool) -> Option<u32> {
        if !self.port.packs_kv() {
            return Some(self.port.chunks_as_pages(in_runs));
        }
        let per_chunk = self.port.chunks_as_pages(1).max(1);
        let held = (self.port.device_out()).saturating_sub(self.port.idle_room());
        let most =
            (self.port.device_stats().1 / per_chunk).saturating_sub(held.div_ceil(per_chunk));
        if self.port.free_chunks().saturating_add(chunks) > most {
            return None;
        }
        let waits = restore && !self.with_inner(|inner| inner.nothing_in_flight());
        Some(if waits {
            0
        } else {
            self.port.chunks_as_pages(chunks)
        })
    }

    pub(super) fn plan_eviction(self: &Arc<Self>) {
        let Some(victims) = self.victim_set() else {
            return;
        };
        let snapshot = self.with_inner(|inner| {
            inner
                .queue
                .get(&victims.head)
                .is_some_and(Waiter::is_snapshot)
        });
        let (swap_free, _) = self.swap_stats();
        let deficit = self.bytes_of(victims.deficit);
        // A new ask leaves one set's state room on the host: a set at rest
        // there comes back by parking another in its place, so what rests
        // still resumes once the host is full.
        let mut room = self.swap_room();
        if !victims.restore {
            room.rs = room.rs.sub(self.restore_reserve());
        }
        // The host is short where it is the move's way out: its kv swap is
        // full, or its rows cannot take the state the head lacks (on a
        // shared pool, the state a victim must park to free its chunks).
        let state = victims.deficit.rs.add(victims.rs_short);
        let host_short = self.port.suspend_capable()
            && ((victims.deficit.pages > 0 && swap_free == 0) || !room.rs.covers(state));
        // Kv the head itself lacks waits on the supply first; kv that stands
        // for state it lacks moves now, as nothing else frees its chunks.
        // The queue's quantum (other waiters' one-page asks, counted in the
        // deficit) is no kv of the head's: a bind or a restore whose kv is
        // gathered would wait on a full disk for it, its runs one queued
        // resident away and nothing issued. A victim the room below cannot
        // take is found unhostable at its quote.
        let kv_deficit = victims.deficit.pages.saturating_sub(victims.rs_pages);
        let kv_own = victims.own_pages.min(kv_deficit);
        if victims.deficit.pages > 0 {
            // No room below for kv: only kv the head itself lacks waits on
            // it. Chunks a head's runs need empty as their occupants' guest
            // scratch is given back and their state moves, which a full
            // swap tier does not stop; returning here for them would leave
            // a restore head with a plan (an eviction, or the compaction
            // after it) issuing nothing on a disk full of parked kv.
            if kv_own > 0 && (!self.port.suspend_capable() || swap_free == 0) {
                self.plan_ended(
                    victims.head,
                    "no room below for the head's own kv",
                    host_short,
                    &[],
                );
                self.swap_bound.store(true, Ordering::Release);
                self.note_short(victims.head, deficit, if host_short { deficit } else { 0 });
                if snapshot {
                    self.refuse_snapshot(victims.head);
                } else {
                    self.check_starvation(StarveCause::NoSwapRoom);
                }
                return;
            }
            // Kv the head lacks waits on the supply only while some is on
            // its way (`supply_stalled`: pages free, gathered, or an
            // eviction landing). No share of the swap tiers is kept back
            // from a victim: a fraction held there defers the head for
            // good under a tight disk budget, nothing in flight to free
            // anything, and a victim the swap cannot take is found
            // unhostable when it is quoted.
            // With nothing in flight no kv is on its way: the free pages
            // the supply counts are ones the head's gathering did not take
            // (held for another's restore, fenced, past the budget), and
            // a wait would be for good.
            // The head's need is planned as any other's.
            if kv_deficit > 0
                && !self.supply_stalled()
                && !self.with_inner(|inner| inner.nothing_in_flight())
            {
                self.plan_ended(victims.head, "kv on its way", host_short, &[]);
                self.stats
                    .eviction_deferrals
                    .fetch_add(1, Ordering::Relaxed);
                return;
            }
        }
        let (model, engine) = self.port.locus();
        // A bind short of whole chunks (a run of slots in a chunk, or runs
        // of adjacent chunks): pages moved anywhere free none of them, so
        // the occupants of the cheapest chunks it could take, each free or
        // emptied whole by evicting them, are the picks, every one of them.
        // A restore head's own takes placed first by the store's takes
        // ([`Self::head_placement`]): its runs are what does not stand once
        // they are, laid in the room they leave. Read as a mirror of the
        // takes, the map stands runs the restore's own takes then break,
        // and plans no move.
        let mut shape = self.head_room(victims.head);
        let placement = match (victims.restore, shape.as_ref()) {
            (true, Some(need)) => self.head_placement(victims.head, need),
            _ => None,
        };
        // After a pass settled with the head waiting and nothing in flight
        // (the progress invariant, [`Self::dump_stall`]), its placement and
        // the takes differ: the head never waits on it.
        // There its whole need is planned on the map as it stands, the
        // placement's reading of the room set aside.
        // Something in flight since the stall moves the generation: that is
        // progress, and the pass plans as any other.
        let forced = self.force_moves.swap(false, Ordering::AcqRel)
            && self.with_inner(|inner| inner.nothing_in_flight());
        if forced {
            self.stats.forced_passes.fetch_add(1, Ordering::Relaxed);
            // Each forced pass is a placement disagreement still in the
            // planner: said once, with what a replay snapshot needs.
            let (bind_room, end) = self.with_inner(|inner| {
                let bind = (inner.procs.get(&victims.head_pid)).and_then(|proc| proc.bind_room);
                let end = inner.plan_fields(victims.head).0;
                (bind.map(|need| (need.run, need.pieces)), end)
            });
            tracing::warn!(
                head = %victims.head_pid,
                restore = victims.restore,
                need = ?shape,
                kv_deficit,
                kv_own,
                rs_short = ?victims.rs_short,
                short = ?placement.as_ref().map(|placement| &placement.short),
                own_opened = ?placement.as_ref().map(|placement| placement.opened.len()),
                ?bind_room,
                free_chunks = self.port.free_chunks(),
                %end,
                "planner: a pass forced for a head left waiting with nothing in flight \
                 (a placement disagreement: its snapshot)"
            );
        }
        if forced
            && victims.restore
            && let Some(head) = self.head_room(victims.head)
        {
            shape = Some(head);
        }
        // The whole chunks its placement lacks, read before a forced pass
        // sets the placement aside: what it leaves short past the free
        // chunks its own takes leave.
        let placed_short: Option<u32> = placement.as_ref().map(|placement| {
            let short: u32 = placement
                .short
                .entries()
                .iter()
                .map(|&(run, pieces)| run.saturating_mul(pieces))
                .sum();
            let left = self
                .port
                .free_chunks()
                .saturating_sub(u32::try_from(placement.opened.len()).unwrap_or(u32::MAX));
            short.saturating_sub(left)
        });
        let placement = placement.filter(|_| !forced);
        if let Some(placement) = &placement {
            shape = Some(placement.short.clone());
        }
        // A process made no progress since its last move is spared only
        // while something in flight may move it on: with nothing in flight
        // (every waiter parked, none progressing), the fresh alone were a
        // map of two stuck chunks, and the head's window never qualified
        // while 371 chunks stood emptiable. Then every member is a
        // candidate; the anti-thrash rule still spares what can fire.
        let quiet = self.with_inner(|inner| inner.nothing_in_flight());
        let candidates = victims.candidates(quiet);
        let residents: Vec<ProcessId> = candidates.iter().map(|&(pid, _)| pid).collect();
        let map = shape.as_ref().map(|_| {
            let mut map = self.occupants(&residents);
            if let Some(placement) = &placement {
                placement.lay(&mut map);
            }
            map
        });
        // Short of whole chunks, the pages gathered for the heads are laid
        // together first, only with nothing in flight: a move on its way
        // changes the room first.
        if let Some(need) = shape.as_ref()
            && self.with_inner(|inner| inner.nothing_in_flight())
        {
            let wanted = placed_short.unwrap_or_else(|| {
                need.entries()
                    .iter()
                    .map(|&(run, pieces)| run.saturating_mul(pieces))
                    .sum::<u32>()
                    .saturating_sub(self.port.free_chunks())
            });
            if wanted > 0 && self.repack_gathered(victims.head_pid) {
                self.plan_ended(
                    victims.head,
                    "the gathered pages laid together free whole chunks",
                    host_short,
                    &[],
                );
                self.note_short(victims.head, 0, 0);
                return;
            }
        }
        let (candidates, wanted, occupants) =
            chunk_picks(candidates, victims.deficit, shape.as_ref(), map.as_ref());
        let (mut picks, unhostable) =
            self.quote_and_pick(candidates, wanted, room, victims.rs_pages, model, engine);
        // An occupant with no kv or state to move (only guest scratch,
        // given back at its park) quotes nothing and is no pick by pages:
        // it is one all the same, or its chunk does not empty.
        for pid in occupants {
            if !picks.iter().any(|&(picked, _)| picked == pid) && !unhostable.contains(&pid) {
                picks.push((pid, Reclaim::default()));
            }
        }
        if let Some(need) = shape.as_ref() {
            let (run, _) = need.longest().unwrap_or((1, 0));
            tracing::debug!(
                head = %victims.head_pid,
                ?need,
                picks = ?picks.iter().map(|&(pid, _)| pid).collect::<Vec<_>>(),
                chunks = ?map.as_ref().map(|map| (map.held.len(), map.free.len())),
                "planner: a bind short of whole chunks: the occupants of the cheapest it could \
                 take, or none qualified (every chunk holds a slot no candidate moves)"
            );
            // None qualified: what stands between the free chunks and a run,
            // the planner's map and the pool's own count, so a stall names
            // its cause.
            if picks.is_empty() {
                // The need of the bind the head was evicted under.
                let recorded = self.with_inner(|inner| {
                    let pid = inner.queue.get(&victims.head)?.pid;
                    let bind = inner.procs.get(&pid)?.bind_room?;
                    Some((bind.run, bind.pieces))
                });
                tracing::debug!(
                    map = %map.as_ref().map(|map| map.explain(run)).unwrap_or_default(),
                    pool = %self.port.chunk_census(run),
                    head_recorded = ?recorded,
                    "planner: no run for the head and no one to move: census"
                );
            }
        }
        if !unhostable.is_empty() {
            self.swap_bound.store(true, Ordering::Release);
            let pool_now = self.pool_now();
            self.with_inner(|inner| {
                inner.block_on(pool_now);
                for pid in &unhostable {
                    inner.host_swap_blocked.insert(*pid);
                }
            });
        }
        if snapshot {
            if picks.is_empty() {
                self.refuse_snapshot(victims.head);
            } else {
                self.commit_evictions(victims.head, picks, quiet);
            }
            return;
        }
        // The map stands the head with no move and its store refuses it: the
        // two disagree, nothing moves, the takes decide. It is sent once a
        // room on its placement, never held with nothing in flight.
        let free_now = self.port.free_chunks();
        let map_stands_store_refuses = victims.restore
            && placement
                .as_ref()
                .is_some_and(|placement| !placement.stands())
            && matches!(
                (shape.as_ref(), map.as_ref()),
                (Some(need), Some(map)) if map.cheapest_need(need).is_some_and(|moves| moves.is_empty())
            );
        let send_once = map_stands_store_refuses
            && picks.is_empty()
            && self.with_inner(|inner| {
                inner.procs.get_mut(&victims.head_pid).is_some_and(|proc| {
                    if proc.mismatch_sent_at == Some(free_now) {
                        return false;
                    }
                    proc.mismatch_sent_at = Some(free_now);
                    proc.send_regardless = true;
                    true
                })
            });
        if send_once {
            self.plan_ended(
                victims.head,
                "a placement mismatch with no move to make: sent on its placement",
                host_short,
                &unhostable,
            );
            self.events.fetch_add(1, Ordering::AcqRel);
            if let Some(notify) = self.returns.drain.get() {
                notify.notify_one();
            }
            return;
        }
        if picks.is_empty() {
            // Nothing the planner may move covers the head: it parks, its
            // shortfall reported (`pie/{tier}-band`), and waits for room a
            // completion, a move or a commit gives back: no deadline, and
            // no runtime responder chooses what goes. The host is short
            // too where a victim's move found no room there.
            let host = if host_short || !unhostable.is_empty() {
                deficit
            } else {
                0
            };
            // Every resident left out for a block its move set (room
            // below short, or nothing found to move) is said as the end,
            // not as the policy's: lifted by the event that ends its cause
            // ([`Self::lapse_blocks`]).
            let blocked = self.with_inner(|inner| {
                victims.members.is_empty()
                    && !(inner.host_swap_blocked.is_empty() && inner.prepare_blocked.is_empty())
            });
            // A restore head the planner reads as fitting is never the
            // policy's to make room for: either
            // the store's placement stands it, and it is sent again once
            // room is given back since its refusal, or its own
            // check refuses what the map stands, and that is said.
            let fits = match (placement.as_ref(), shape.as_ref(), map.as_ref()) {
                (Some(placement), Some(need), Some(map)) => map
                    .cheapest_need(need)
                    .is_some_and(|moves| moves.is_empty())
                    .then(|| placement.stands()),
                _ => None,
            };
            if let Some(stands) = fits
                && unhostable.is_empty()
            {
                // A free chunk's event pokes the plan.
                let end = if stands {
                    "the head's placement stands: sent again once room is given back since its refusal"
                } else {
                    "the map stands the head and its own check refuses it (why=)"
                };
                self.plan_ended(victims.head, end, host_short, &unhostable);
                self.note_short(victims.head, 0, 0);
                return;
            }
            self.plan_ended(
                victims.head,
                if !unhostable.is_empty() {
                    "every pick unhostable: the policy is asked"
                } else if blocked {
                    "every candidate blocked: its move found no room below or nothing to move"
                } else {
                    "no pick: the policy is asked"
                },
                host_short,
                &unhostable,
            );
            // Asked once for a head and room: asked again on the same room,
            // the ask's answer (none) planned at once, a pass would spin
            // (the policy asked without end, nothing moving). The
            // rest of the pass still reads the fleet (a hog, a starvation:
            // what changes beside the room); only the ask is not sent again.
            let gives = self.port.room_gives();
            let asked_again = self.with_inner(|inner| {
                let again = inner.policy_asked == Some((victims.head, gives));
                inner.policy_asked = Some((victims.head, gives));
                again
            });
            if !asked_again {
                self.note_short(victims.head, deficit, host);
            }
            // The policy asked with nothing in flight while the map of what
            // a step moves names moves for the head: a quiet wait too, said with
            // who those moves name and why this pass moved none of them.
            if unhostable.is_empty()
                && !blocked
                && let Some(need) = shape.as_ref()
                && self.with_inner(|inner| inner.nothing_in_flight())
            {
                // Only moves a step can make: the victim set's members (the
                // head's own parts, a process in a fire, one the finisher's
                // gate or its request keeps, are no move made for it). Read over every process, the
                // map names residents no step moves (guest channels packed in
                // one chunk beside firing processes', residents kept in
                // their requests), and a wait on them is said as a bug.
                let everyone: Vec<ProcessId> =
                    victims.members.iter().map(|victim| victim.pid).collect();
                let all = self.occupants(&everyone);
                // A named one whose move found no room below (or nothing to
                // move) waits on the room the policy is asked for here: the
                // ask is the step, and the block lifts as that room comes
                // ([`Self::lapse_blocks`]). One restored for a head and not
                // fired since, able to fire, is spared by the anti-thrash
                // rule and fires next: its fire landing plans again. Only a
                // named one none of these holds back is a move this pass
                // missed.
                let movable = |named: &Vec<ProcessId>| {
                    self.with_inner(|inner| {
                        named.iter().any(|pid| {
                            !inner.host_swap_blocked.contains(pid)
                                && !inner.prepare_blocked.contains(pid)
                                && !inner.unfired_protects(*pid)
                        })
                    })
                };
                if let Some(named) = all
                    .cheapest_need(need)
                    .filter(|named| !named.is_empty() && movable(named))
                {
                    self.stats.quiet_waits.fetch_add(1, Ordering::Relaxed);
                    let states: Vec<String> = self.with_inner(|inner| {
                        named
                            .iter()
                            .map(|pid| match inner.procs.get(pid) {
                                Some(proc) => format!(
                                    "{pid}: {:?} queued={} idle={} held={} holder={} candidate={} \
                                     unfired={} firing={} bind_waiting={} restored_past={} blocked={}",
                                    proc.state,
                                    inner.queue.values().any(|w| w.pid == *pid && w.is_unmet()),
                                    proc.idle,
                                    proc.held,
                                    proc.holder,
                                    victims.members.iter().any(|v| v.pid == *pid),
                                    proc.unfired,
                                    proc.firing(),
                                    proc.bind_waiting,
                                    !proc.restored_past.is_empty(),
                                    inner.host_swap_blocked.contains(pid) || inner.prepare_blocked.contains(pid),
                                ),
                                None => format!("{pid}: gone"),
                            })
                            .collect()
                    });
                    // Each named one's attribution by source beside the
                    // map's per-chunk count: the two can disagree.
                    let sources: Vec<String> = named
                        .iter()
                        .map(|pid| format!("{pid}: {}", self.port.occupancy_sources(*pid)))
                        .collect();
                    let chunks: Vec<String> = all
                        .held
                        .iter()
                        .filter(|held| held.by.iter().any(|(pid, _)| named.contains(pid)))
                        .map(|held| {
                            format!("chunk {} used {} by {:?}", held.chunk, held.used, held.by)
                        })
                        .collect();
                    tracing::warn!(
                        head = %victims.head_pid,
                        ?need,
                        ?states,
                        ?sources,
                        ?chunks,
                        "planner: the policy asked with nothing in flight while the map names moves \
                         for the head (a planner bug: no step found)"
                    );
                }
            }
            // No move goes below: every candidate's move found no room on
            // the tiers below and nothing is in flight that frees any.
            // What a bind waits for is the most it opens: its small parts may
            // go into chunks open already, and beside what it holds itself so
            // much may never stand free. With no other move it is sent on the
            // room there is, once that is another than refused it.
            if self.with_inner(|inner| inner.truly_wedged()) && self.send_bind_anyway(victims.head)
            {
                self.plan_ended(
                    victims.head,
                    "no other move: the bind is sent on the room there is",
                    host_short,
                    &unhostable,
                );
                self.note_short(victims.head, 0, 0);
                return;
            }
            if self.with_inner(|inner| inner.truly_wedged()) && self.ask_device_again() {
                self.plan_ended(
                    victims.head,
                    "no other move: the device is asked for the segments it refused",
                    host_short,
                    &unhostable,
                );
                self.note_short(victims.head, 0, 0);
                return;
            }
            // A resident whose guest state no tier below takes is no pick by
            // its chunks either: they are read as none a move empties.
            let none_lands =
                || !residents.is_empty() && residents.iter().all(|&pid| !self.victim_room(pid).0);
            // Nor does a bind not sent above have a step left where all guest
            // state is its own process's: refused in this very room, whatever
            // the counts say of it, it is refused again, and nobody is left
            // to give any back.
            let refused_here = || {
                self.waits_at_bind(victims.head) && self.port.guest_state_all_of(victims.head_pid)
            };
            let tier_full = self.with_inner(|inner| inner.truly_wedged())
                && !self.port.readers_hold()
                && !self.waits_on_policy()
                && (host_short
                    || !unhostable.is_empty()
                    || blocked
                    || none_lands()
                    || refused_here());
            // The bind itself, where no other holds room its failure gives.
            if tier_full
                && (self.fail_tiers_full(None)
                    || refused_here() && self.fail_tiers_full(Some(victims.head_pid)))
            {
                return;
            }
            if victims.deficit.pages == 0 {
                self.check_rs_starvation(victims.head);
            } else if !unhostable.is_empty() {
                self.check_starvation(StarveCause::NoSwapRoom);
            } else if !self.check_hog(victims.head, victims.head_pid) {
                self.check_starvation(StarveCause::NoEligibleVictim);
            }
            return;
        }
        if self.commit_evictions(victims.head, picks, quiet) {
            self.plan_ended(victims.head, "evictions issued", host_short, &unhostable);
            // Moves on their way fund it: nothing for the policy yet.
            self.note_short(victims.head, 0, 0);
        } else {
            // Every pick declined at its start: the head is short as with
            // none, and says so, rather than waiting on moves never begun.
            tracing::debug!(head = ?victims.head_pid, "planner: no pick could start its move");
            self.plan_ended(
                victims.head,
                "no pick could start its move",
                host_short,
                &unhostable,
            );
            self.note_short(victims.head, deficit, if host_short { deficit } else { 0 });
        }
    }

    /// A plan pass begins: what ends from here on ended under it
    /// ([`Self::plan_ended`]).
    pub(super) fn pass_began(&self) {
        let landed = self.stats.fires_landed.load(Ordering::Acquire);
        self.pass_landed.store(landed, Ordering::Release);
        let moved = self.with_inner(|inner| inner.moves_ended);
        self.pass_moved.store(moved, Ordering::Release);
        self.let_back_beside();
    }

    /// Finds the processes put out for one that goes on in its request beside
    /// which there is room for them again: all they had, and a step's growth
    /// for each that runs, idle cache counted as room. Held till that one
    /// ended, a chat stopped for as long as another's answer took, with
    /// nearly the whole pool free. Once beside the same one: put out for it
    /// again, they wait.
    fn let_back_beside(&self) {
        let waits =
            |inner: &super::inner::Inner| -> Vec<(ProcessId, u32, crate::store::rs::RsUnits)> {
                let restores = inner.queue.values().filter(|waiter| waiter.is_unmet());
                restores
                    .filter(|waiter| matches!(waiter.kind, WaitKind::Restore { .. }))
                    .filter(|waiter| {
                        inner.procs.get(&waiter.pid).is_some_and(|proc| {
                            let head = proc.evicted_for;
                            head.is_some_and(|head| !proc.back_beside.contains(&head))
                        })
                    })
                    .map(|waiter| (waiter.pid, waiter.kv_need(), waiter.rs_need()))
                    .collect()
            };
        // (none: no store is read, as in nearly every pass)
        let (waits, asked, running) = self.with_inner(|inner| {
            // (one on its way back keeps it: read as it lands)
            for proc in inner.procs.values_mut() {
                proc.fits_beside &= proc.state == super::proc::Residency::Restoring;
            }
            let waits = waits(inner);
            if waits.is_empty() {
                return (waits, 0, 0);
            }
            let others = inner.queue.values().filter(|waiter| {
                waiter.is_unmet() && !matches!(waiter.kind, WaitKind::Restore { .. })
            });
            let asked: u32 = others.map(super::wait::Waiter::kv_need).sum();
            let running = inner
                .procs
                .values()
                .filter(|proc| super::inner::Inner::in_request(proc));
            (waits, asked, running.count() as u32)
        });
        if waits.is_empty() {
            return;
        }
        // What is free and what idle cache frees; no more than the pool's
        // total leaves, where more is out than the card has now.
        let (idle, (free, total)) = (self.port.reclaimable_idle(), self.port.device_stats());
        let held = (self.port.device_out()).saturating_sub(idle);
        let mut room = (free.saturating_add(idle))
            .min(total.saturating_sub(held))
            .saturating_sub(asked.saturating_add(running));
        for (pid, kv, rs) in waits {
            let bind = self.with_inner(|inner| {
                let bind = inner.procs.get(&pid)?.bind_room?;
                Some(
                    bind.run
                        .saturating_mul(bind.pieces)
                        .saturating_add(bind.singles),
                )
            });
            let needs = kv
                .saturating_add(self.port.rs_as_pages(rs))
                .saturating_add(self.port.chunks_as_pages(bind.unwrap_or(0)));
            if needs > room {
                continue;
            }
            room -= needs;
            self.with_inner(|inner| {
                if let Some(proc) = inner.procs.get_mut(&pid) {
                    proc.fits_beside = true;
                }
            });
        }
    }

    /// Records where a plan pass stopped for the queue's head short of the
    /// eviction plan (something in flight): every stall line then says where
    /// its head's plan stopped, with the same fields an eviction plan's end
    /// carries.
    pub(super) fn plan_stopped(&self, ended: &'static str) {
        let Some(head) = self.with_inner(|inner| inner.unmet_head().map(|(key, _)| key)) else {
            return;
        };
        self.plan_ended(head, ended, false, &[]);
    }

    /// Records where the eviction plan for `head` stopped, for the stall
    /// dump ([`super::victim::PlanEnd`]).
    pub(super) fn plan_ended(
        &self,
        head: EntryKey,
        ended: &'static str,
        host_short: bool,
        unhostable: &[ProcessId],
    ) {
        // A head waits for room only while something in flight or moving
        // gives room back (a fire, a copy, a restore landing): a wait so
        // chosen with nothing in flight is a planner bug, said as one.
        // A fire that landed while the pass ran was in flight when the
        // wait was chosen: its landing plans again, and the wait is no
        // bug (the restored one's bind fired under the pass). So was an
        // eviction or a restore that ended under it.
        tracing::debug!("plan ended head={head:?} ended={ended}");
        let landed_since = self.stats.fires_landed.load(Ordering::Acquire)
            != self.pass_landed.load(Ordering::Acquire);
        if WAITS_ON_FLIGHT.iter().any(|wait| ended.contains(wait))
            && !landed_since
            && self.with_inner(|inner| {
                inner.moves_ended == self.pass_moved.load(Ordering::Acquire)
                    && inner.nothing_in_flight()
            })
        {
            self.stats.quiet_waits.fetch_add(1, Ordering::Relaxed);
            #[cfg(test)]
            QUIET_WAITS.with(|waits| waits.borrow_mut().push(ended.to_string()));
            // Planned again at once: a completion that raced this pass is
            // seen and funded; a wait that stands with nothing in flight is
            // said again, never silent.
            if let Some(notify) = self.returns.drain.get() {
                notify.notify_one();
            }
            tracing::warn!(
                ended,
                "planner: a wait only something in flight could end, chosen with nothing in \
                 flight (a planner bug: no step found)"
            );
        }
        self.with_inner(|inner| {
            let end = super::victim::PlanEnd {
                head,
                ended,
                host_short,
                unhostable: unhostable.to_vec(),
            };
            if let Some(pid) = inner
                .queue
                .get(&inner.locate(head).unwrap_or(head))
                .map(|waiter| waiter.pid)
            {
                // Only the queued keep an end: one gone leaves none behind.
                let queued: std::collections::HashSet<ProcessId> =
                    inner.queue.values().map(|waiter| waiter.pid).collect();
                inner.ends.retain(|pid, _| queued.contains(pid));
                inner.ends.insert(pid, end.clone());
            }
            inner.last_plan = Some(end);
        });
    }

    /// The pool's room count and the swap tiers' free slots now: what a
    /// block of a victim is set on ([`Self::lapse_blocks`]).
    pub(super) fn pool_now(&self) -> (u64, u32) {
        let (host_free, _) = self.port.host_stats();
        // A fire landed is a change too: a victim whose move found nothing
        // to move (its state still settling) may find it settled now, and
        // would stay blocked for good where no room comes back.
        let landed = self.stats.fires_landed.load(Ordering::Relaxed);
        (self.port.room_gives().wrapping_add(landed), host_free)
    }

    /// Victims blocked (their move found no swap room, or nothing to move)
    /// go back among the candidates once the pool has moved past the
    /// block: room given back, or swap slots freed. Cleared only by a
    /// restore or a departure, a block outlived the pool it was set on, and
    /// a stall where neither came kept every such resident out of the
    /// victim set for good. Never on the same pool twice, but for a full
    /// tier below and a head left waiting with nothing in flight on the
    /// pool the block was set on ([`Self::dump_stall`]).
    pub(super) fn lapse_blocks(&self) {
        let blocked = self.with_inner(|inner| inner.blocked_at);
        let Some(at) = blocked else {
            return;
        };
        let now = self.pool_now();
        if now.0 == at.0 && now.1 <= at.1 {
            return;
        }
        self.with_inner(|inner| {
            if inner.blocked_at == Some(at) {
                inner.host_swap_blocked.clear();
                inner.prepare_blocked.clear();
                inner.blocked_at = None;
            }
        });
    }

    pub(super) fn victim_set(&self) -> Option<VictimSet> {
        self.lapse_blocks();
        let (free, _) = self.port.device_stats();
        let (rs_free, _) = self.port.rs_stats();
        let (mut victims, spare, state_pages) = self.with_inner(|inner| {
            let (head, waiter) = inner.unmet_head()?;
            // What the device still has free and an eviction in flight
            // returns is supply, not deficit, as `supply_stalled` counts it.
            let missing = waiter
                .kv_need()
                .max(inner.queued_quantum())
                .saturating_sub(inner.accum.len() as u32);
            let expected = inner.expected_reclaim();
            // In-flight moves past what the head's own kv takes free chunks
            // for its state too.
            let spare = expected.pages.saturating_sub(missing);
            // A bind short of room is short the pages that, moved out
            // whole, free its chunks: free pages are no runs of chunks. So
            // is the restore of a process such a bind suspended.
            let room = inner.room_pages(waiter).saturating_sub(expected.pages);
            let own_pages = waiter
                .kv_need()
                .saturating_sub(inner.accum.len() as u32)
                .saturating_sub(expected.pages.saturating_add(free));
            let ask = waiter.rs_need();
            let chunks = self.port.rs_short_chunks(ask.sub(expected.rs));
            let state_pages = self.port.chunks_as_pages(chunks);
            let deficit = Reclaim {
                pages: missing
                    .saturating_sub(expected.pages.saturating_add(free))
                    .saturating_add(room),
                rs: ask.sub(rs_free.add(expected.rs)),
            };
            if deficit == Reclaim::default() && state_pages == 0 {
                return None;
            }
            // With nothing in flight, a process waiting in the queue runs
            // nothing: its resident slots are a victim's like any other's,
            // whatever its rank or the head's seating.
            // Read once for every member, each only where some member
            // needs it: per member, the anti-thrash rule's own reads (the
            // queue, then every process) cost a pass tenfold.
            let quiet_cell = std::cell::OnceCell::new();
            let quiet = || *quiet_cell.get_or_init(|| inner.nothing_in_flight());
            let waiting_cell = std::cell::OnceCell::<HashSet<ProcessId>>::new();
            let queued = |pid: &ProcessId| {
                waiting_cell
                    .get_or_init(|| {
                        inner
                            .queue
                            .values()
                            .filter(|waiter| waiter.is_unmet())
                            .map(|waiter| waiter.pid)
                            .collect()
                    })
                    .contains(pid)
            };
            let members = inner
                .procs
                .iter()
                .filter(|(pid, proc)| {
                    // Never the head's own process: a bind short of room
                    // waiting is "bind waiting" as its victims are, and
                    // picked, it would evict itself, come back, and be
                    // evicted again.
                    // Not admitted to run yet (waiting for its execution
                    // seat after its bind): with nothing in flight it runs
                    // nothing and holds what its bind took, a victim like
                    // any other. Left out, such processes hold chunks with
                    // no candidate to move them.
                    **pid != waiter.pid
                        && !proc.snapshot
                        && (!waiter.is_snapshot() || proc.holder && proc.idle)
                        // One rule: any resident process not in a fire in
                        // flight is a candidate for the victim order (rank
                        // first) to choose from, whatever its admission,
                        // its queue or its seat. Read by admission, rank and
                        // seating, residents between fires fall in no set.
                        // Waiting at a bind, held or idle, it makes no
                        // progress whatever is in flight of its own.
                        && (!proc.firing() || proc.bind_waiting || proc.idle || proc.held)
                        // A fire of its held short of device room holds its
                        // sets' leases until room comes: its eviction would
                        // wait on the room it was to give ([`super::RoomHeldFire`]).
                        && proc.room_held == 0
                        // On its way into a process: it was asked back.
                        && (!proc.holder || proc.idle)
                        && proc.state == Residency::Resident
                        // Restored or bound for a waiting head and not
                        // fired since: never moved back before it runs,
                        // while it can run.
                        // ([`Inner::unfired_protects`], its reads shared.)
                        // Asking for its first fire's room is part of
                        // that fire: while anything is in flight it is
                        // spared queued too, else a restore's first ask
                        // would leave it a victim for the next head, back
                        // down before it ran. With nothing in
                        // flight it runs nothing, a victim like any other.
                        && !(proc.unfired
                            && !proc.bind_waiting
                            && (!queued(pid) || !quiet()))
                        // Restored past this head while it stood passed
                        // over: it fires before this head moves it again.
                        && !proc.restored_past.contains(&waiter.pid)
                        && !inner.host_swap_blocked.contains(*pid)
                        && !inner.prepare_blocked.contains(*pid)
                        // Being failed: it frees its pages as it ends.
                        && !inner.killing.contains(*pid)
                        // Its pages move under a list compaction.
                        && inner.settled_resident(**pid)
                        // Served its bind's room, it takes it as it wakes.
                        && !inner.bind_served(**pid)
                        // The head is a restore of one evicted for this
                        // process: moved for it, the two go round, each
                        // evicted for the other's ask (a bind's victim,
                        // restored as the head, evicts the bind it was moved
                        // for, and is moved for it again).
                        && !inner.evicted_for_by(waiter.pid, **pid)
                        // In its request, it runs to its end but for room
                        // something ranked above it asks
                        // ([`Inner::keeps_room`]).
                        && !inner.keeps_room(**pid, head.0, quiet())
                })
                .map(|(pid, proc)| Victim {
                    pid: *pid,
                    rank: proc.rank(),
                    // A bind waiter makes no progress until room comes: it
                    // counts as fresh, as an idle one does, or it is never
                    // a pick and the bind waits on it for good.
                    e6_fresh: proc.progressed
                        || proc.idle
                        || proc.held
                        || proc.bind_waiting
                        || quiet(),
                })
                .collect();
            Some((
                VictimSet {
                    head,
                    head_pid: waiter.pid,
                    deficit,
                    // The bind's runs are state the head lacks, not kv to
                    // wait on the supply for: moved now, as nothing else
                    // frees their chunks.
                    rs_pages: room,
                    own_pages,
                    rs_short: RsUnits::default(),
                    restore: matches!(waiter.kind, WaitKind::Restore { .. }),
                    members,
                },
                spare,
                state_pages,
            ))
        })?;
        // State the head lacks on a shared pool is kv to move: the chunks it
        // frees open for the state's shapes. Without this the planner moves
        // nothing for it and it waits on the shortfall instead.
        let as_pages = self.port.rs_as_pages(victims.deficit.rs).max(state_pages);
        if as_pages > 0 {
            victims.rs_short = victims.deficit.rs;
            let missing = as_pages.saturating_sub(spare);
            victims.rs_pages = victims.rs_pages.saturating_add(missing);
            victims.deficit.pages = victims.deficit.pages.saturating_add(missing);
            victims.deficit.rs = RsUnits::default();
            if victims.deficit == Reclaim::default() {
                return None;
            }
        }
        Some(victims)
    }

    fn commit_evictions(
        self: &Arc<Self>,
        head_key: EntryKey,
        picks: Vec<(ProcessId, Reclaim)>,
        e6_relaxed: bool,
    ) -> bool {
        let (wake, spawned) = self.with_inner(|inner| {
            let (mut wake, mut spawned) = (Vec::new(), Vec::new());
            let (head_rank, head_pid, snapshot) = match inner.unmet_head() {
                Some((key, waiter)) if key == head_key => (key.0, waiter.pid, waiter.is_snapshot()),
                _ => return (wake, spawned),
            };
            let quiet = inner.nothing_in_flight();
            let queued: HashSet<ProcessId> = inner
                .queue
                .values()
                .filter(|waiter| {
                    waiter.is_unmet() && !matches!(waiter.kind, WaitKind::Restore { .. })
                })
                .map(|waiter| waiter.pid)
                .collect();
            for (pid, expected) in picks {
                let Some(proc) = inner.procs.get(&pid) else {
                    continue;
                };
                // Waiting at a bind for room it makes no progress: it
                // yields as an idle one does, as the victim set chose it
                // (dropped here, it would be chosen again on every quote and
                // nothing moved).
                // So does one waiting in the queue with nothing in flight
                // (the victim set's rule).
                let waits = queued.contains(&pid);
                // Not in a fire in flight, it runs nothing now: it yields as
                // the victim set chose it (the one rule there).
                let yields = proc.idle || proc.held || proc.bind_waiting || quiet || !proc.firing();
                if proc.state != Residency::Resident
                    || proc.room_held > 0
                    || (proc.holder && !proc.idle)
                    || (snapshot && !proc.holder)
                    || inner.bind_served(pid)
                    || inner.evicted_for_by(head_pid, pid)
                    || inner.unfired_protects(pid)
                    || proc.restored_past.contains(&head_pid)
                    || (proc.rank() <= head_rank && !yields)
                    || inner.keeps_room(pid, head_rank, quiet)
                    || (!proc.progressed && !yields && !e6_relaxed)
                {
                    continue;
                }
                wake.extend(inner.begin_eviction(pid, expected));
                // Evicted for this head: not restored while it waits. And
                // evicted while it waited in the queue: restored only once
                // nothing ahead of it waits ([`Inner::unmet_head`]).
                if let Some(proc) = inner.procs.get_mut(&pid) {
                    proc.evicted_for = Some(head_pid);
                    proc.evicted_queued = waits;
                }
                spawned.push(pid);
            }
            // A head moves are made for is held for no one: what it was
            // evicted for is past. Kept, two restores each evicted for the
            // other would each be held behind the other, the older restored
            // first every time, evicted again for the younger, and round.
            if !spawned.is_empty()
                && let Some(proc) = inner.procs.get_mut(&head_pid)
            {
                proc.evicted_for = None;
            }
            (wake, spawned)
        });
        let any = !spawned.is_empty();
        for pid in &spawned {
            tracing::debug!("evict pid={} head={:?}", pid, head_key);
        }
        self.start_evictions(wake, spawned);
        any
    }

    /// Drops the checkpoints sharing `pid`'s state that their keys let the
    /// runtime drop unasked; whether any went.
    pub(super) fn reclaim_own_sharing(&self, pid: ProcessId) -> bool {
        let (model, engine) = self.port.locus();
        let working_sets: Vec<_> =
            crate::inferlet::process::residency::rs_working_set_ids(pid, model, engine)
                .into_iter()
                .collect();
        !working_sets.is_empty() && self.port.reclaim_sharing(&working_sets) > 0
    }

    /// When the head's ask is short of state, the snapshots sharing its
    /// state that their keys let go are dropped so its write lands in place,
    /// and the head re-quotes as a yielded waiter. One a policy keeps stays:
    /// the head asks for room with tier pressure instead.
    pub(super) fn reclaim_head_sharing(self: &Arc<Self>) -> bool {
        let Some((key, pid)) = self.with_inner(|inner| {
            inner
                .unmet_head()
                .and_then(|(key, waiter)| match waiter.kind {
                    WaitKind::Allocation { .. } => Some((key, waiter.pid)),
                    WaitKind::Restore { .. } | WaitKind::BindRoom { .. } => None,
                })
        }) else {
            return false;
        };
        if !self.reclaim_own_sharing(pid) {
            return false;
        }
        let wake = self.with_inner(|inner| {
            let waiter = inner.queue.get_mut(&key)?;
            let WaitKind::Allocation {
                notify, yielded, ..
            } = &mut waiter.kind
            else {
                return None;
            };
            *yielded = true;
            Some(notify.clone())
        });
        match wake {
            Some(notify) => {
                notify.notify_waiters();
                true
            }
            None => false,
        }
    }

    pub(super) fn supply_stalled(&self) -> bool {
        let (free, _) = self.port.device_stats();
        self.with_inner(|inner| {
            let accum = inner.accum.len() as u32;
            if inner.kill_in_flight() {
                return false;
            }
            if inner.unmet_head().is_none() {
                return false;
            }
            let expected = inner.expected_reclaim().pages;
            let supply = free + accum + expected;
            if inner.queued_quantum() > supply {
                return true;
            }
            free == 0
                && inner
                    .unmet_head()
                    .is_some_and(|(_, head)| head.kv_need() > accum + expected)
        })
    }

    pub(super) fn is_wedged(&self) -> bool {
        self.with_inner(|inner| inner.fleet_stalled())
    }

    pub(super) fn last_resort_evict(self: &Arc<Self>) -> bool {
        let (model, engine) = self.port.locus();
        let Some(stores) = crate::store::registry::try_get(model, engine) else {
            return false;
        };
        let pids: Vec<ProcessId> = self.with_inner(|inner| inner.procs.keys().copied().collect());
        if pids.is_empty() {
            return false;
        }
        let working_sets =
            crate::inferlet::process::residency::kv_working_sets_for(&pids, model, engine);
        let rs_quotes: Vec<RsUnits> = pids
            .iter()
            .map(|&pid| suspendable_rs_units(pid, model, engine))
            .collect();

        let (head, picks) =
            crate::store::registry::with_kv_lock(&stores.kv, "planner-endgame", |kv| {
                self.with_inner(|inner| {
                    let Some((head, waiter)) = inner.unmet_head() else {
                        return (None, Vec::new());
                    };
                    // Its kv, and the pages that free the runs a bind short
                    // of room asks, as the victim set counts them.
                    let missing = waiter.kv_need().saturating_sub(inner.accum.len() as u32);
                    let expected = inner.expected_reclaim().pages;
                    let deficit = missing
                        .saturating_sub(expected)
                        .saturating_add(inner.room_pages(waiter).saturating_sub(expected));
                    if deficit == 0 {
                        return (None, Vec::new());
                    }
                    let head_rank = head.0;
                    let quotes = crate::inferlet::process::residency::quote_locked(
                        kv,
                        working_sets,
                        u32::MAX,
                    );
                    let mut legal: Vec<(ProcessId, Rank, bool, Reclaim)> = pids
                        .iter()
                        .zip(quotes)
                        .zip(&rs_quotes)
                        .filter_map(|((pid, quote), &rs)| {
                            let proc = inner.procs.get(pid)?;
                            // Restored past this head while it stood passed
                            // over: the last resort keeps that rule too, or
                            // it goes round with the head, restored past it
                            // and moved for it again.
                            if proc.restored_past.contains(&waiter.pid)
                                || proc.last_resort_for == Some(waiter.pid)
                                || (proc.rank() <= head_rank && !proc.idle && !proc.held)
                                || (proc.holder && !proc.idle)
                                || proc.state != Residency::Resident
                                || inner.host_swap_blocked.contains(pid)
                                || inner.prepare_blocked.contains(pid)
                            {
                                return None;
                            }
                            match quote? {
                                ReclaimQuote::Pages(pages) if pages > 0 => Some((
                                    *pid,
                                    proc.rank(),
                                    proc.progressed,
                                    Reclaim { pages, rs },
                                )),
                                _ => None,
                            }
                        })
                        .collect();
                    legal.sort_by_key(|&(_, rank, fresh, _)| victim_order(rank, fresh));
                    let mut picks = Vec::new();
                    let mut covered = 0u32;
                    for (pid, _, _, frees) in legal {
                        if covered >= deficit {
                            break;
                        }
                        covered += frees.pages;
                        picks.push((pid, frees));
                    }
                    (Some(head), picks)
                })
            });
        let (Some(head), false) = (head, picks.is_empty()) else {
            return false;
        };
        tracing::debug!(
            ?head,
            picks = ?picks.iter().map(|&(pid, _)| pid).collect::<Vec<_>>(),
            "planner: the last resort moves residents the victim set found no fresh one among"
        );
        // Moved for this head once by the last resort, a victim is not
        // again until the head arrives: moved for pages, it forms the
        // head nothing, and would be restored and moved again.
        self.with_inner(|inner| {
            let head_pid = inner.queue.get(&head).map(|waiter| waiter.pid);
            for &(pid, _) in &picks {
                if let Some(proc) = inner.procs.get_mut(&pid) {
                    proc.last_resort_for = head_pid;
                }
            }
        });
        self.commit_evictions(head, picks, true)
    }

    pub(super) fn salvage_free_pages(&self) -> bool {
        let missing = self.with_inner(|inner| {
            let (_, head) = inner.unmet_head()?;
            Some(head.kv_need().saturating_sub(inner.accum.len() as u32))
        });
        missing.is_some_and(|missing| missing > 0 && self.absorb_free(missing))
    }

    pub(super) fn serve_from_hoard(self: &Arc<Self>) -> bool {
        let Some((key, demand)) = self.with_inner(|inner| {
            let (head_key, _) = inner.unmet_head()?;
            let hoard = inner.accum.len() as u32;
            inner.queue.iter().find_map(|(&key, waiter)| {
                if key == head_key || !waiter.is_unmet() {
                    return None;
                }
                match &waiter.kind {
                    WaitKind::Allocation { demand, .. } if hoard >= demand.kv_pages => {
                        Some((key, *demand))
                    }
                    _ => None,
                }
            })
        }) else {
            return false;
        };
        let Some(rs) = self.reserve_rs_slots(demand.rs) else {
            return false;
        };
        let outcome = self.with_inner(|inner| {
            if (inner.accum.len() as u32) < demand.kv_pages {
                return ServeOutcome::Stale(rs);
            }
            let Some(waiter) = inner.queue.get_mut(&key) else {
                return ServeOutcome::Stale(rs);
            };
            let WaitKind::Allocation {
                demand: queued,
                outcome,
                notify,
                yielded,
                ..
            } = &mut waiter.kind
            else {
                return ServeOutcome::Stale(rs);
            };
            if outcome.is_some() || *yielded || *queued != demand {
                return ServeOutcome::Stale(rs);
            }
            let kv = inner.accum.donate(demand.kv_pages);
            *outcome = Some(Ok(AllocationGrant::new(kv, rs)));
            ServeOutcome::Served(notify.clone())
        });
        match outcome {
            ServeOutcome::Served(notify) => {
                self.stats.serves.fetch_add(1, Ordering::Relaxed);
                notify.notify_waiters();
                self.poke();
                true
            }
            ServeOutcome::Stale(rs) => {
                drop(rs);
                false
            }
        }
    }
}

/// The order victims go in, each key only ordering what the ones before it
/// leave equal:
///
/// 1. PLEX priority, lowest first: the policy's `schedule/priority`, a
///    holder's retention key after it (PLEX 1.1 §4.1).
/// 2. `first` (quiescent, or fresh): feasibility, as a lane with a fire in
///    flight cannot move until it lands; and anti-thrash, as a lane just
///    restored must progress before it is a victim again, or two lanes go
///    round, each evicted for the other.
/// 3. The fewest moves that free the whole chunk runs the head needs
///    ([`chunk_picks`], over this order).
/// 4. The engine's own tie: first come, first served, reversed for
///    victims, so the youngest (least recently admitted) goes first.
///
/// 2 and 3 are mechanism, not a preference among tenants: neither
/// reorders priorities the policy states.
pub(super) fn victim_order(rank: Rank, first: bool) -> impl Ord {
    (rank.priority(), !first, std::cmp::Reverse(rank))
}

/// The candidates a plan quotes, and what it covers: for a bind short of
/// whole chunks (`shape`, its run and pieces), the occupants of the
/// cheapest chunks it could take ([`super::pool::ChunkMap::cheapest_runs`]),
/// every one of them (the deficit past what they free, so none is left
/// out); else `candidates` against `deficit`, as pages counted anywhere.
fn chunk_picks(
    candidates: Vec<(ProcessId, super::rank::Rank)>,
    deficit: Reclaim,
    shape: Option<&RunNeed>,
    map: Option<&super::pool::ChunkMap>,
) -> (Vec<(ProcessId, super::rank::Rank)>, Reclaim, Vec<ProcessId>) {
    // Of the runs that serve it, those whose highest-priority occupant is
    // lowest (PLEX priority first, [`victim_order`]), then the set that
    // frees the whole chunk runs the head needs with the fewest moves.
    let priority: std::collections::HashMap<ProcessId, (i64, i64)> = candidates
        .iter()
        .map(|&(pid, rank)| (pid, rank.priority()))
        .collect();
    let occupants = shape
        .zip(map)
        .and_then(|(need, map)| {
            map.cheapest_need_by(need, &|pid| {
                priority.get(&pid).copied().unwrap_or((i64::MIN, i64::MIN))
            })
        })
        .filter(|occupants| !occupants.is_empty());
    // Short of whole chunks with the map read and no runs its candidates
    // could empty: no one is moved by pages counted anywhere, which frees
    // no run (one resident evicted at a time, each freeing nothing the
    // run could take, until none is resident).
    if occupants.is_none() && shape.is_some() && map.is_some() {
        return (Vec::new(), deficit, Vec::new());
    }
    match occupants {
        Some(occupants) => (
            candidates
                .into_iter()
                .filter(|(pid, _)| occupants.contains(pid))
                .collect(),
            Reclaim {
                pages: u32::MAX,
                rs: deficit.rs,
            },
            occupants,
        ),
        None => (candidates, deficit, Vec::new()),
    }
}

#[cfg(test)]
mod chunk_picks_tests {
    use super::super::pool::{ChunkHeld, ChunkMap};
    use super::*;

    fn pid(n: u128) -> ProcessId {
        ProcessId::from_u128(n)
    }

    fn held(chunk: u32, used: u32, by: &[(u128, u32)]) -> ChunkHeld {
        ChunkHeld {
            chunk,
            used,
            by: by.iter().map(|&(p, pages)| (pid(p), pages)).collect(),
        }
    }

    /// 1867 chunks free and runs of 4 standing in the planner's map (cost
    /// 0), the head short all the same (its need understates what its
    /// unpark takes). The cheapest runs are "no one", and evicting by pages
    /// instead frees nothing the run could take, one resident after
    /// another. A run standing free moves no one; nor does a map where no
    /// candidate's eviction empties a run.
    #[test]
    fn a_head_short_of_a_run_moves_no_one_whose_eviction_makes_none() {
        let rank = |seq: u64| super::super::rank::Rank::of(0, seq);
        let candidates = vec![(pid(1), rank(1)), (pid(2), rank(2))];
        let deficit = Reclaim::default();
        // Free 4..8 and 12..16: runs of 4 stand; the residents hold 9 and 11.
        let standing = ChunkMap {
            held: vec![held(9, 2, &[(1, 2)]), held(11, 1, &[(2, 1)])],
            free: (4..8).chain(12..16).collect(),
            headroom: Some(64),
        };
        assert_eq!(standing.cheapest_runs(4, 1), Some(vec![]), "a run stands");
        let (kept, _, occupants) = chunk_picks(
            candidates.clone(),
            deficit,
            Some(&RunNeed::one(4, 1)),
            Some(&standing),
        );
        assert!(
            kept.is_empty() && occupants.is_empty(),
            "a free run: no one moved"
        );
        // No candidate's chunk lies where a run could form: none moved.
        let scattered = ChunkMap {
            held: vec![held(1, 3, &[(1, 1)]), held(3, 3, &[(2, 1)])],
            free: vec![0, 2, 4],
            headroom: Some(64),
        };
        assert_eq!(
            scattered.cheapest_runs(3, 1),
            None,
            "their chunks do not empty"
        );
        let (kept, _, _) = chunk_picks(
            candidates,
            deficit,
            Some(&RunNeed::one(3, 1)),
            Some(&scattered),
        );
        assert!(kept.is_empty(), "evicting them makes no run: none moved");
        assert!(
            scattered.explain(3).contains("stuck=2"),
            "{}",
            scattered.explain(3)
        );
    }
}

#[cfg(test)]
mod order_tests {
    use super::super::pool::{ChunkHeld, ChunkMap, RunNeed};
    use super::*;

    fn pid(n: u128) -> ProcessId {
        ProcessId::from_u128(n)
    }

    /// A15: of the runs that serve a bind, those whose highest-priority
    /// occupant is lowest, then the cheapest; equal priorities leave the
    /// cheapest.
    #[test]
    fn a_run_is_emptied_of_its_lowest_priority_occupants_before_its_cheapest() {
        let held = |chunk: u32, by: u128, pages: u32| ChunkHeld {
            chunk,
            used: pages,
            by: vec![(pid(by), pages)],
        };
        let map = ChunkMap {
            held: vec![held(1, 1, 1), held(2, 2, 5)],
            free: vec![],
            headroom: None,
        };
        let need = RunNeed::one(1, 1);
        assert_eq!(
            map.cheapest_need(&need),
            Some(vec![pid(1)]),
            "no priorities: the cheapest"
        );
        let priority = |p: ProcessId| if p == pid(1) { (5, 0) } else { (0, 0) };
        assert_eq!(
            map.cheapest_need_by(&need, &priority),
            Some(vec![pid(2)]),
            "the low-priority occupant moves, though its chunk holds more"
        );
        // Both chunks wanted: whatever their priority, both move.
        let mut both = map
            .cheapest_need_by(&RunNeed::one(1, 2), &priority)
            .unwrap();
        both.sort_unstable();
        assert_eq!(both, vec![pid(1), pid(2)]);
    }
}
