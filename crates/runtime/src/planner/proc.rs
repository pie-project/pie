use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Weak};

use tokio::sync::Notify;

use super::ProcessId;
use super::departure::Departure;
use super::grant::Demand;
use super::rank::Rank;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Residency {
    Resident,
    Evicting,
    Evicted,
    Restoring,
}

pub(super) struct Proc {
    pub(super) seq: u64,
    pub(super) key: i64,
    pub(super) held: bool,
    pub(super) state: Residency,
    pub(super) progressed: bool,
    pub(super) admitted: bool,
    pub(super) respawn: bool,
    pub(super) signal: Arc<Notify>,
    pub(super) resident: Arc<AtomicBool>,
    /// A handle's stand-in: never ran, so its leaving is no completion.
    pub(super) holder: bool,
    /// A saved load's queue entry has fixed priority below draws.
    pub(super) snapshot: bool,
    /// Waiting on its client: a victim for anyone, however old it is.
    pub(super) idle: bool,
    /// Waiting at a bind for room (a commit, room given back, the planner's
    /// serve, or its turn behind a guest bind's head): it makes no progress
    /// until room comes, its refused bind holds nothing, and parked it binds
    /// once restored, so it yields as an idle process does.
    pub(super) bind_waiting: bool,
    /// Its fires the scheduler holds short of device room
    /// ([`super::RoomHeldFire`]): never run, they hold their sets' leases
    /// until room comes, and an eviction of it waits on those leases, so
    /// it is no victim while any is held: evicted, it would wait on the
    /// room its own eviction was to give.
    pub(super) room_held: u32,
    /// Its fires queued behind a held one of their pipeline
    /// ([`super::FireBehindHeld`]).
    pub(super) behind_held: u32,
    /// Its held fires last refused each in a batch of its own.
    pub(super) refused_alone: Vec<super::in_flight::RefusedAlone>,
    /// Its eviction takes its held fires back from the scheduler
    /// ([`super::ResidencyPlanner::take_back_a_held_fire`]), where another's
    /// is taken back itself for one.
    pub(super) gives_held_back: bool,
    /// What an idle eviction freed; it asks for it back only once it wakes.
    pub(super) parked: Option<Demand>,
    /// Held (`schedule/hold`) and parked, it gave its execution seat back: it takes
    /// one again before its restore is queued.
    pub(super) seatless: bool,
    pub(super) reseating: bool,
    /// It has been granted pages: a seated lane whose next claim is growth.
    pub(super) seated: bool,
    /// A holder's retention key: among those at rest, the lowest goes first.
    pub(super) kept: i64,
    /// The most device kv pages and rs units it has held at a grant, for
    /// [`super::to_end::ToEnd`].
    pub(super) peak: (u32, crate::store::rs::RsUnits),
    /// Its holds past its exit; see [`Departure`].
    pub(super) departure: Weak<Departure>,
    /// Admitted against the state pool: it counts for the fixed sets a
    /// running working set takes until it leaves.
    pub(super) charged: bool,
    /// Its fires on their way through the engine ([`super::FireInFlight`]).
    pub(super) fires: u32,
    /// When it last began or settled a fire.
    pub(super) fired_at: crate::rt::Instant,
    /// Its fires stood unsettled past `FIRE_PROGRESS`, and the planner was
    /// told.
    pub(super) fire_lapsed: bool,
    /// Its bind's last serve and what came of it ([`BindTries`]).
    pub(super) bind_tries: Option<BindTries>,
    /// The room its bind began to wait in, refused there.
    pub(super) bind_waits_from: Option<BindRoomNow>,
    /// The free chunks and runs its bind was last sent on for want of
    /// another move, and the fires landed and guest state closed by then.
    pub(super) bind_sent: Option<(u32, u32, u64, u64)>,
    /// The free chunks it was last sent on as a placement mismatch with no
    /// move to make: sent once a room, never re-sent on the same one.
    pub(super) mismatch_sent_at: Option<u32>,
    /// Sent once on that room whatever its placement reads: the takes
    /// decide ([`Self::mismatch_sent_at`]).
    pub(super) send_regardless: bool,
    /// Evicted while it waited in the queue: its restore goes only once no
    /// process ahead of it (older) has an entry in the queue. Restored for
    /// its own queued bind while the binds ahead of it still wait, it would
    /// be evicted for them again, round after round.
    pub(super) evicted_queued: bool,
    /// Evicted while its bind waited for guest-state room: the room that bind
    /// asks. Its restore is served only once that room stands free beside
    /// its kv pages, as a bind short of room is
    /// ([`super::wait::WaitKind::BindRoom`]), so it never comes back to be
    /// short again.
    pub(super) bind_room: Option<PendingBind>,
    /// Restored, or its bind served, for a waiting head, and not fired
    /// since: no eviction candidate until it fires once (the anti-thrash
    /// rule's first half). Evicted back before it ran, a process would be
    /// moved again and again with the head it was moved for never served.
    pub(super) unfired: bool,
    /// A fire of its landed since it was last brought back: until one does,
    /// of those that hold fires for room another gives way before it
    /// ([`super::inner::Inner::held_fire_to_take_back`]).
    pub(super) stepped: bool,
    /// The head (its process) this one was evicted for: its restore is not
    /// served while that head waits unserved (the rule's second half),
    /// whatever key the head waits under now.
    pub(super) evicted_for: Option<ProcessId>,
    /// Whom it was let back beside while their requests go on
    /// ([`super::ResidencyPlanner::let_back_beside`]): put out for one of
    /// them again, it waits till that one's ends, so a pair swaps once in it.
    /// Its own ended, none is kept.
    pub(super) back_beside: Vec<ProcessId>,
    /// The room holds it beside the one it was put out for, as this pass
    /// began, or the one that sent it back.
    pub(super) fits_beside: bool,
    /// Binds served it so far ([`super::ResidencyPlanner::serve_bind_room`]).
    pub(super) binds_served: u64,
    /// The heads this one was evicted for, its restore served ahead of
    /// each while that head stood passed over with no move to make
    /// ([`super::ResidencyPlanner::stuck_head`]): no victim for any of
    /// them until that head arrives ([`super::inner::Inner::arrived`]).
    /// Each is kept until its own head arrives: restored past a second
    /// head, a mark for the first alone would be overwritten, and the
    /// first head move it again with no arrival between.
    /// Moved back first, it would go round with the
    /// head, restored past it and evicted for it again, its waits never
    /// served (queued for a page behind the head, so the mark alone does
    /// not hold it).
    pub(super) restored_past: Vec<ProcessId>,
    /// The head the last resort last moved it for, until that head arrives
    /// ([`super::inner::Inner::arrived`]): it moves no victim twice for one
    /// head ([`super::ResidencyPlanner::last_resort_evict`]).
    pub(super) last_resort_for: Option<ProcessId>,
}

/// The device room a bind is weighed against: free chunks, free runs of its
/// length, and the count of gives.
pub(super) type BindRoomNow = (u32, u32, u64);

/// A bind served its room and refused it all the same (what it takes and what
/// the planner counts differ): sent again on the same room it is refused
/// again, without end. Two refusals alike hold it until the room changes.
#[derive(Clone, Copy, Debug)]
pub(super) struct BindTries {
    /// `(run, pieces, singles)` it asked.
    pub(super) need: (u32, u32, u32),
    /// The room it was last served in.
    pub(super) served: BindRoomNow,
    /// The gives counted from that serve to its refusal, where the free
    /// chunks and runs stood as before: its own take given back, and any
    /// other's since. A second refusal that counts the same saw no other's.
    pub(super) refused: Option<u64>,
    /// The room it is held in: served again once it is another.
    pub(super) held: Option<BindRoomNow>,
}

impl BindTries {
    /// Asked again, in the room `now`: after a refusal of what it was served.
    pub(super) fn asked_again(&mut self, now: BindRoomNow) {
        let same = (now.0, now.1) == (self.served.0, self.served.1);
        let gives = same.then(|| now.2.wrapping_sub(self.served.2));
        self.held = (same && self.refused == gives).then_some(now);
        self.refused = gives;
    }
}

/// The guest-state room a suspended process's pending bind asks:
/// `pieces` free runs of `run` adjacent chunks and `singles` single chunks
/// beside them (its tables, rings and adapter), `pages` the kv pages that,
/// moved out whole, free them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct PendingBind {
    pub(super) run: u32,
    pub(super) pieces: u32,
    pub(super) singles: u32,
    pub(super) pages: u32,
}

impl PendingBind {
    /// The runs it asks, each length apart.
    pub(super) fn runs(&self) -> super::pool::RunNeed {
        super::pool::RunNeed::of([(self.run, self.pieces), (1, self.singles)])
    }
}

impl Proc {
    /// A fire of its own is on its way through the engine and has been
    /// begun or settled lately: it is making progress, whatever of it is
    /// parked (see [`super::in_flight`]). One behind a held fire, or taken back
    /// with it, is on no way.
    pub(super) fn firing(&self) -> bool {
        self.fires > self.behind_held && self.fired_at.elapsed() < super::in_flight::FIRE_PROGRESS
    }

    pub(super) fn rank(&self) -> Rank {
        Rank::of(self.key, self.seq).kept(self.kept)
    }

    /// A holder at rest: past every process, whose rank is what goes first,
    /// and the longest parked past all. `order` counts up as holders park.
    pub(super) fn rest(&mut self, order: u64) {
        self.key = i64::MIN;
        self.seq = u64::MAX - order;
    }

    pub(super) fn new(seq: u64) -> Self {
        Self {
            seq,
            key: 0,
            kept: 0,
            held: false,
            state: Residency::Resident,
            progressed: true,
            admitted: false,
            respawn: false,
            signal: Arc::new(Notify::new()),
            resident: Arc::new(AtomicBool::new(true)),
            holder: false,
            snapshot: false,
            idle: false,
            bind_waiting: false,
            room_held: 0,
            behind_held: 0,
            refused_alone: Vec::new(),
            gives_held_back: false,
            parked: None,
            seatless: false,
            reseating: false,
            seated: false,
            peak: Default::default(),
            departure: Weak::new(),
            charged: false,
            fires: 0,
            fired_at: crate::rt::Instant::now(),
            fire_lapsed: false,
            bind_tries: None,
            bind_waits_from: None,
            bind_sent: None,
            mismatch_sent_at: None,
            send_regardless: false,
            evicted_queued: false,
            bind_room: None,
            unfired: false,
            stepped: true,
            evicted_for: None,
            back_beside: Vec::new(),
            fits_beside: false,
            binds_served: 0,
            restored_past: Vec::new(),
            last_resort_for: None,
        }
    }
}
