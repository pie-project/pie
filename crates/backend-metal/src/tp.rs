//! Tensor-parallel ranks of one model on one Mac: the cross-process group a
//! TP collective exchanges through, GPU-ordered with no host wait on the
//! thread that submits.
//!
//! Each rank maps one POSIX shared-memory segment: a header, then the data
//! slots, laid `[parity][rank][slot_bytes]`, wrapped as one no-copy Metal
//! buffer. A collective is one exchange:
//!
//! 1. the rank's GPU writes its operand into its slot of the exchange's
//!    parity and signals its own event (`mine`) at the exchange's sequence;
//! 2. the frame commits what came before and goes on in a fresh command
//!    buffer it enqueues (reserving its place in the queue) but leaves to the
//!    group to commit, behind a GPU wait on `ready` at the sequence;
//! 3. a relay thread publishes the rank's `mine` in the header and, once
//!    every peer has published the sequence, raises `ready` and commits the
//!    held buffer; the GPU then reads every rank's slot.
//!
//! The held buffer is committed only once the peers have published, so the
//! GPU never waits on a peer that is merely slow: Metal fails a command
//! buffer whose event wait runs past a few seconds. Slots alternate by the
//! sequence's parity: a rank overwrites a parity only after every peer has
//! published the next sequence, which each does after reading the last.
//!
//! A peer's death (its process exits: `EVFILT_PROC`; or a death socket
//! closes: EOF) or a peer's poison poisons the group: every held buffer is
//! committed and `ready` raised past every wait, so nothing stays queued
//! behind it, and every step from then on is refused with the reason. No
//! wait in this module gives up on a timer.

#![allow(unsafe_code)]

/// The most ranks one group holds.
pub const MAX_RANKS: usize = 8;

/// One rank's slot, on every rank alike: an operand wider goes in row
/// chunks, one exchange each. Every rank of a group must lay the same.
pub const SLOT_BYTES: u64 = 16 << 20;

/// How a TP rank opens its group: what the bootstrap hands it.
#[derive(Clone, Debug)]
pub struct GroupSpec {
    /// The POSIX shared-memory name: starts with '/', at most 30 bytes.
    pub shm_name: String,
    pub rank: u32,
    pub world: u32,
    /// The peers' process ids (this rank's own left out): watched for exit.
    pub peer_pids: Vec<i32>,
    /// Descriptors whose EOF says a peer, or the coordinator, is gone.
    pub death_fds: Vec<i32>,
    /// The largest operand one exchange carries, in bytes.
    pub slot_bytes: u64,
}

#[cfg(target_vendor = "apple")]
pub use imp::{Gate, PoisonProbe, TpGroup};

#[cfg(target_vendor = "apple")]
mod imp {
    use std::collections::BTreeMap;
    use std::ffi::CString;
    use std::ptr::NonNull;
    use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};
    use std::sync::{Arc, Mutex};

    use objc2::rc::Retained;
    use objc2::runtime::ProtocolObject;
    use objc2_metal::{MTLCommandBuffer, MTLDevice as _, MTLSharedEvent};

    use super::{GroupSpec, MAX_RANKS};
    use crate::device::{Buffer, Context};
    use crate::error::{Fault, Result};

    const MAGIC: u64 = 0x5049_4554_5047_5231; // "PIETPGR1"
    /// A value past every sequence: raised on `ready` when the group is
    /// poisoned, so every queued wait passes.
    const PAST_ALL: u64 = u64::MAX >> 1;

    #[repr(C)]
    struct Header {
        magic: AtomicU64,
        world: AtomicU32,
        _pad: u32,
        /// Each rank's last sequence its GPU signaled.
        published: [AtomicU64; MAX_RANKS],
        /// Non-zero once any rank poisoned the group.
        poison: AtomicU64,
        /// Each rank's 1 once it mapped the segment: rank 0 unlinks the name
        /// when every rank has.
        attached: [AtomicU32; MAX_RANKS],
    }

    struct Event(Retained<ProtocolObject<dyn MTLSharedEvent>>);
    // SAFETY: `MTLSharedEvent` is thread-safe: its signaled value is read and
    // set from any thread, and command buffers encode it from any thread.
    unsafe impl Send for Event {}
    // SAFETY: as for `Send`: a shared event is read and signaled from any thread.
    unsafe impl Sync for Event {}

    struct Held(Retained<ProtocolObject<dyn MTLCommandBuffer>>);
    // SAFETY: a command buffer is committed from one thread once its encoding
    // is done (the gate hands it over only sealed); `commit` is thread-safe.
    unsafe impl Send for Held {}

    /// A held command buffer's commit: whoever comes second commits it — the
    /// frame sealing its encoding, or the relay releasing it once the peers
    /// published (or the group is poisoned).
    pub struct Gate {
        seq: u64,
        state: Mutex<GateState>,
    }

    #[derive(Default)]
    struct GateState {
        held: Option<Held>,
        released: bool,
        committed: bool,
    }

    impl Gate {
        /// The frame is done encoding `buffer`: commit it if the peers are
        /// there, else leave it for the relay.
        pub(crate) fn seal(&self, buffer: Retained<ProtocolObject<dyn MTLCommandBuffer>>) {
            let mut state = self.state.lock().expect("gate lock");
            if state.released {
                state.committed = true;
                drop(state);
                buffer.commit();
            } else {
                state.held = Some(Held(buffer));
            }
        }

        fn release(&self) {
            let held = {
                let mut state = self.state.lock().expect("gate lock");
                state.released = true;
                if state.committed {
                    None
                } else {
                    state.held.take().inspect(|_| state.committed = true)
                }
            };
            if let Some(Held(buffer)) = held {
                buffer.commit();
            }
        }

        #[must_use]
        pub fn seq(&self) -> u64 {
            self.seq
        }
    }

    struct Shared {
        map: usize,
        rank: usize,
        world: usize,
        mine: Event,
        ready: Event,
        /// The last sequence handed out (the submit thread's).
        issued: AtomicU64,
        gates: Mutex<BTreeMap<u64, Arc<Gate>>>,
        poisoned: Mutex<Option<String>>,
        poison_flag: AtomicBool,
        stop: AtomicBool,
        kq: i32,
        name: CString,
    }

    impl Shared {
        fn hdr(&self) -> &Header {
            // SAFETY: the mapping outlives the relay thread (joined in Drop
            // before unmapping) and holds the header at its start.
            unsafe { &*(self.map as *const Header) }
        }

        fn poison(&self, why: String) {
            {
                let mut slot = self.poisoned.lock().expect("poison lock");
                if slot.is_none() {
                    tracing::error!(rank = self.rank, %why, "metal TP group poisoned");
                    *slot = Some(why);
                }
            }
            self.poison_flag.store(true, Ordering::Release);
            self.hdr().poison.store(1, Ordering::Release);
            // Every queued wait passes and every held buffer goes to the GPU:
            // nothing stays queued behind a dead peer.
            self.ready.0.setSignaledValue(PAST_ALL);
            let gates: Vec<Arc<Gate>> =
                std::mem::take(&mut *self.gates.lock().expect("gates lock"))
                    .into_values()
                    .collect();
            for gate in gates {
                gate.release();
            }
        }

        fn ring(&self) {
            let ev = libc::kevent {
                ident: 1,
                filter: libc::EVFILT_USER,
                flags: 0,
                fflags: libc::NOTE_TRIGGER,
                data: 0,
                udata: std::ptr::null_mut(),
            };
            // SAFETY: `kq` is this group's live kqueue; one change, no events out.
            unsafe { libc::kevent(self.kq, &ev, 1, std::ptr::null_mut(), 0, std::ptr::null()) };
        }

        /// One look at deaths: `block` waits for one (or the doorbell) with
        /// no timeout; otherwise it only polls.
        fn deaths(&self, block: bool) -> Option<String> {
            let zero = libc::timespec {
                tv_sec: 0,
                tv_nsec: 0,
            };
            // SAFETY: `kevent` is a plain C struct, valid zeroed.
            let mut out: [libc::kevent; 8] = unsafe { std::mem::zeroed() };
            // SAFETY: `kq` is live; `out` holds 8 events.
            let n = unsafe {
                libc::kevent(
                    self.kq,
                    std::ptr::null(),
                    0,
                    out.as_mut_ptr(),
                    out.len() as i32,
                    if block { std::ptr::null() } else { &zero },
                )
            };
            for ev in out.iter().take(n.max(0) as usize) {
                let (filter, flags, ident) = (ev.filter, ev.flags, ev.ident);
                match filter {
                    libc::EVFILT_PROC => return Some(format!("TP peer process {ident} exited")),
                    libc::EVFILT_READ if flags & libc::EV_EOF != 0 => {
                        return Some(format!(
                            "TP death descriptor {ident} closed (peer or coordinator gone)"
                        ));
                    }
                    _ => {}
                }
            }
            if self.hdr().poison.load(Ordering::Acquire) != 0 {
                return Some("a TP peer poisoned the group".to_string());
            }
            None
        }

        /// Publishes to the peers the last sequence this rank's GPU
        /// signaled, and answers it.
        fn publish(&self) -> u64 {
            let mine = self.mine.0.signaledValue();
            let published = &self.hdr().published[self.rank];
            if mine > published.load(Ordering::Relaxed) {
                published.store(mine, Ordering::Release);
            }
            mine
        }

        fn run(&self) {
            let hdr = self.hdr();
            let mut released = 0u64;
            let mut unlinked = self.rank != 0;
            let mut spins = 0u32;
            while !self.stop.load(Ordering::Acquire) {
                if self.poison_flag.load(Ordering::Acquire) {
                    return;
                }
                if !unlinked
                    && (0..self.world).all(|r| hdr.attached[r].load(Ordering::Acquire) != 0)
                {
                    // SAFETY: the name is this group's; every rank has mapped it.
                    unsafe { libc::shm_unlink(self.name.as_ptr()) };
                    unlinked = true;
                }
                let mine = self.publish();
                // Release what every peer has reached.
                let reached = (0..self.world)
                    .filter(|&r| r != self.rank)
                    .map(|r| hdr.published[r].load(Ordering::Acquire))
                    .min()
                    .unwrap_or(u64::MAX);
                if reached > released {
                    let _drained = engine::memory::drained();
                    released = reached;
                    self.ready.0.setSignaledValue(reached);
                    let due: Vec<Arc<Gate>> = {
                        let mut gates = self.gates.lock().expect("gates lock");
                        let later = gates.split_off(&(reached + 1));
                        std::mem::replace(&mut *gates, later)
                            .into_values()
                            .collect()
                    };
                    for gate in due {
                        gate.release();
                    }
                }
                let idle = unlinked
                    && self.gates.lock().expect("gates lock").is_empty()
                    && self.issued.load(Ordering::Acquire) <= mine;
                spins = spins.wrapping_add(1);
                if idle {
                    // Nothing owed: sleep until a death or the next exchange's
                    // doorbell, with no timeout.
                    if let Some(why) = self.deaths(true) {
                        self.poison(why);
                        return;
                    }
                } else if spins.is_multiple_of(64) {
                    if let Some(why) = self.deaths(false) {
                        self.poison(why);
                        return;
                    }
                    std::thread::yield_now();
                } else {
                    std::hint::spin_loop();
                }
            }
        }
    }

    /// Reads whether a group is poisoned, from any thread (a frame's
    /// completion handler).
    #[derive(Clone)]
    pub struct PoisonProbe(Arc<Shared>);

    impl PoisonProbe {
        #[must_use]
        pub fn poisoned(&self) -> Option<String> {
            self.0.poisoned.lock().expect("poison lock").clone()
        }
    }

    /// One TP rank's group.
    pub struct TpGroup {
        shared: Arc<Shared>,
        rank: u32,
        world: u32,
        slot_bytes: u64,
        data: Option<Buffer>,
        map_len: usize,
        header_bytes: usize,
        name: CString,
        relay: Option<std::thread::JoinHandle<()>>,
        /// The parity the next exchange writes (the submit thread's).
        next: std::cell::Cell<u64>,
    }

    // SAFETY: the group is driven from the one thread that submits; the
    // relay thread shares only `Shared`, which synchronizes itself.
    unsafe impl Send for TpGroup {}

    #[cfg(test)]
    pub(super) fn page_size() -> usize {
        page()
    }

    fn page() -> usize {
        // SAFETY: `sysconf(_SC_PAGESIZE)` has no preconditions.
        let ps = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
        usize::try_from(ps)
            .ok()
            .filter(|&p| p >= 4096)
            .unwrap_or(16384)
    }

    /// Why a peer of `spec` is gone, if one is: its process exited, or a
    /// death descriptor reads end of file (or fails).
    fn peer_gone(spec: &GroupSpec) -> Option<String> {
        for &pid in &spec.peer_pids {
            // SAFETY: signal 0 only probes that `pid` exists.
            if unsafe { libc::kill(pid, 0) } != 0
                && std::io::Error::last_os_error().raw_os_error() == Some(libc::ESRCH)
            {
                return Some(format!("peer process {pid} exited"));
            }
        }
        for &fd in &spec.death_fds {
            let mut poll = libc::pollfd {
                fd,
                events: libc::POLLIN,
                revents: 0,
            };
            // SAFETY: one pollfd, no wait.
            if unsafe { libc::poll(&mut poll, 1, 0) } > 0 {
                let mut byte = 0u8;
                // SAFETY: peeks one byte into a local; the descriptor stays unread.
                let n = unsafe {
                    libc::recv(
                        fd,
                        (&raw mut byte).cast(),
                        1,
                        libc::MSG_PEEK | libc::MSG_DONTWAIT,
                    )
                };
                if n == 0 || poll.revents & (libc::POLLHUP | libc::POLLERR | libc::POLLNVAL) != 0 {
                    return Some(format!("death descriptor {fd} closed"));
                }
            }
        }
        None
    }

    fn os(call: &'static str) -> Fault {
        Fault::Device {
            call,
            why: std::io::Error::last_os_error().to_string(),
        }
    }

    impl TpGroup {
        /// Opens rank `spec.rank`'s group. Every rank creates or attaches the
        /// segment (the bootstrap mints a name of its own per group), laid
        /// alike from the same `slot_bytes`: the first rank in sizes it, and a
        /// later one waits only for that size, and only while its peers live.
        /// Rank 0's relay unlinks the name once every rank attached.
        pub fn open(ctx: &Context, spec: &GroupSpec) -> Result<TpGroup> {
            let refuse = |why: String| Fault::Device {
                call: "TpGroup::open",
                why,
            };
            if spec.world < 2 || spec.world as usize > MAX_RANKS || spec.rank >= spec.world {
                return Err(refuse(format!(
                    "rank {} of {} (at most {MAX_RANKS})",
                    spec.rank, spec.world
                )));
            }
            if !spec.shm_name.starts_with('/') || spec.shm_name.len() > 30 {
                return Err(refuse(format!(
                    "shm name `{}`: '/' then at most 29 bytes",
                    spec.shm_name
                )));
            }
            let name = CString::new(spec.shm_name.clone()).map_err(|e| refuse(e.to_string()))?;
            let ps = page();
            let header_bytes = ps;
            let slot_bytes = (spec.slot_bytes.max(1) as usize).next_multiple_of(ps) as u64;
            let data_bytes = 2 * u64::from(spec.world) * slot_bytes;
            let map_len = header_bytes
                + usize::try_from(data_bytes).map_err(|_| refuse("too large".into()))?;
            // The first rank in creates the segment and sizes it; a later
            // rank opens it and reads the size. macOS sizes a shared-memory
            // object once, by `ftruncate` on the descriptor that made it, so
            // a later rank may open it before its creator has sized it: it
            // waits for the size while every peer lives (a peer that is gone
            // never sizes it), and the size it reads must be its own.
            // SAFETY: plain POSIX calls on a name we own; results checked.
            let fd = unsafe {
                let fd = libc::shm_open(
                    name.as_ptr(),
                    libc::O_CREAT | libc::O_EXCL | libc::O_RDWR,
                    0o600 as libc::c_uint,
                );
                if fd >= 0 {
                    if libc::ftruncate(fd, map_len as libc::off_t) != 0 {
                        let err = os("ftruncate(TpGroup)");
                        libc::close(fd);
                        libc::shm_unlink(name.as_ptr());
                        return Err(err);
                    }
                    fd
                } else if std::io::Error::last_os_error().raw_os_error() == Some(libc::EEXIST) {
                    let fd = libc::shm_open(name.as_ptr(), libc::O_RDWR, 0o600 as libc::c_uint);
                    if fd < 0 {
                        return Err(os("shm_open(TpGroup)"));
                    }
                    let mut st: libc::stat = std::mem::zeroed();
                    loop {
                        if libc::fstat(fd, &mut st) != 0 {
                            libc::close(fd);
                            return Err(os("fstat(TpGroup)"));
                        }
                        if st.st_size != 0 {
                            break;
                        }
                        if let Some(why) = peer_gone(spec) {
                            libc::close(fd);
                            return Err(refuse(format!(
                                "`{}` was never sized: {why}",
                                spec.shm_name
                            )));
                        }
                        std::thread::yield_now();
                    }
                    if st.st_size as usize != map_len {
                        libc::close(fd);
                        return Err(refuse(format!(
                            "`{}` holds {} bytes and this rank lays {map_len}: the ranks disagree on slot_bytes",
                            spec.shm_name, st.st_size
                        )));
                    }
                    fd
                } else {
                    return Err(os("shm_open(TpGroup)"));
                }
            };
            // SAFETY: map the segment shared; `fd` is closed once mapped.
            let raw = unsafe {
                let raw = libc::mmap(
                    std::ptr::null_mut(),
                    map_len,
                    libc::PROT_READ | libc::PROT_WRITE,
                    libc::MAP_SHARED,
                    fd,
                    0,
                );
                libc::close(fd);
                raw
            };
            if raw == libc::MAP_FAILED || raw.is_null() {
                return Err(os("mmap(TpGroup)"));
            }
            let base = NonNull::new(raw.cast::<u8>()).expect("mapped");
            // SAFETY: the header lies at the mapping's page-aligned start.
            let hdr = unsafe { &*base.as_ptr().cast::<Header>() };
            // The first rank in stamps the header; every rank checks it.
            match hdr
                .magic
                .compare_exchange(0, MAGIC, Ordering::AcqRel, Ordering::Acquire)
            {
                Ok(_) => hdr.world.store(spec.world, Ordering::Release),
                Err(MAGIC) => {}
                Err(_) => {
                    // SAFETY: undo the mapping made above.
                    unsafe { libc::munmap(raw, map_len) };
                    return Err(refuse(format!(
                        "`{}` is not a TP group segment",
                        spec.shm_name
                    )));
                }
            }
            hdr.attached[spec.rank as usize].store(1, Ordering::Release);
            // SAFETY: the data region is page-aligned and page-rounded, and
            // `Drop` drops `data` before it unmaps.
            let data = unsafe {
                Buffer::foreign(
                    ctx,
                    NonNull::new(base.as_ptr().add(header_bytes)).expect("in map"),
                    data_bytes,
                )
            }?;
            let event = || {
                ctx.device()
                    .newSharedEvent()
                    .map(Event)
                    .ok_or_else(|| refuse("the device would not make a shared event".into()))
            };
            // SAFETY: a fresh kqueue; registrations checked below.
            let kq = unsafe { libc::kqueue() };
            if kq < 0 {
                return Err(os("kqueue(TpGroup)"));
            }
            let mut changes = vec![libc::kevent {
                ident: 1,
                filter: libc::EVFILT_USER,
                flags: libc::EV_ADD | libc::EV_CLEAR,
                fflags: 0,
                data: 0,
                udata: std::ptr::null_mut(),
            }];
            for &pid in &spec.peer_pids {
                changes.push(libc::kevent {
                    ident: pid as usize,
                    filter: libc::EVFILT_PROC,
                    flags: libc::EV_ADD | libc::EV_ONESHOT,
                    fflags: libc::NOTE_EXIT,
                    data: 0,
                    udata: std::ptr::null_mut(),
                });
            }
            for &fd in &spec.death_fds {
                changes.push(libc::kevent {
                    ident: fd as usize,
                    filter: libc::EVFILT_READ,
                    flags: libc::EV_ADD,
                    fflags: 0,
                    data: 0,
                    udata: std::ptr::null_mut(),
                });
            }
            for change in &changes {
                // SAFETY: one registration on the live kqueue.
                if unsafe { libc::kevent(kq, change, 1, std::ptr::null_mut(), 0, std::ptr::null()) }
                    < 0
                {
                    let err = std::io::Error::last_os_error();
                    // A peer already gone is a death, not an error to open on.
                    if change.filter != libc::EVFILT_PROC || err.raw_os_error() != Some(libc::ESRCH)
                    {
                        // SAFETY: close the kqueue made above.
                        unsafe { libc::close(kq) };
                        return Err(refuse(format!("kevent registration: {err}")));
                    }
                    hdr.poison.store(1, Ordering::Release);
                }
            }
            let shared = Arc::new(Shared {
                map: base.as_ptr() as usize,
                rank: spec.rank as usize,
                world: spec.world as usize,
                mine: event()?,
                ready: event()?,
                issued: AtomicU64::new(0),
                gates: Mutex::new(BTreeMap::new()),
                poisoned: Mutex::new(None),
                poison_flag: AtomicBool::new(false),
                stop: AtomicBool::new(false),
                kq,
                name: name.clone(),
            });
            let relay = {
                let shared = Arc::clone(&shared);
                std::thread::Builder::new()
                    .name(format!("pie-tp-relay-{}", spec.rank))
                    .spawn(move || shared.run())
                    .map_err(|e| refuse(format!("relay thread: {e}")))?
            };
            Ok(TpGroup {
                shared,
                rank: spec.rank,
                world: spec.world,
                slot_bytes,
                data: Some(data),
                map_len,
                header_bytes,
                name,
                relay: Some(relay),
                next: std::cell::Cell::new(0),
            })
        }

        #[must_use]
        pub fn rank(&self) -> u32 {
            self.rank
        }

        #[must_use]
        pub fn world(&self) -> u32 {
            self.world
        }

        #[must_use]
        pub fn slot_bytes(&self) -> u64 {
            self.slot_bytes
        }

        /// The data region: `[parity][rank][slot_bytes]`.
        #[must_use]
        pub fn data(&self) -> &Buffer {
            self.data.as_ref().expect("live until Drop")
        }

        /// The byte offset of `parity`'s slots (every rank's, in rank order).
        #[must_use]
        pub fn parity_offset(&self, parity: u64) -> u64 {
            (parity & 1) * u64::from(self.world) * self.slot_bytes
        }

        /// A probe a completion handler reads the group's poison through.
        #[must_use]
        pub fn probe(&self) -> PoisonProbe {
            PoisonProbe(Arc::clone(&self.shared))
        }

        /// Why the group is poisoned, once it is.
        #[must_use]
        pub fn poisoned(&self) -> Option<String> {
            self.shared.poisoned.lock().expect("poison lock").clone()
        }

        /// Opens the next exchange: its sequence, and its slots' parity.
        pub(crate) fn begin(&self) -> Result<(u64, u64)> {
            if let Some(why) = self.poisoned() {
                return Err(Fault::Device {
                    call: "tp.exchange",
                    why,
                });
            }
            let seq = self.next.get() + 1;
            self.next.set(seq);
            Ok((seq, seq & 1))
        }

        /// The event the GPU signals at `seq` once this rank's slot is written.
        pub(crate) fn mine(&self) -> &ProtocolObject<dyn MTLSharedEvent> {
            &self.shared.mine.0
        }

        /// The event the held buffer waits on at `seq`.
        pub(crate) fn ready(&self) -> &ProtocolObject<dyn MTLSharedEvent> {
            &self.shared.ready.0
        }

        /// Registers `seq`'s gate and wakes the relay: from here the relay
        /// owes the buffer the gate will hold its commit.
        pub(crate) fn gate(&self, seq: u64) -> Arc<Gate> {
            let gate = Arc::new(Gate {
                seq,
                state: Mutex::new(GateState::default()),
            });
            if self.shared.poison_flag.load(Ordering::Acquire) {
                gate.release();
                return gate;
            }
            self.shared
                .gates
                .lock()
                .expect("gates lock")
                .insert(seq, Arc::clone(&gate));
            self.shared.issued.fetch_max(seq, Ordering::AcqRel);
            self.shared.ring();
            // A poison that landed between the check and the insert took the
            // gates before this one: release it here.
            if self.shared.poison_flag.load(Ordering::Acquire) {
                gate.release();
            }
            gate
        }
    }

    impl Drop for TpGroup {
        fn drop(&mut self) {
            self.shared.stop.store(true, Ordering::Release);
            self.shared.ring();
            if let Some(relay) = self.relay.take() {
                let _ = relay.join();
            }
            // The relay may have stopped before it saw the last exchange
            // signaled, which a peer still waits on.
            self.shared.publish();
            // Nothing queued may wait on a group that is gone.
            self.shared.ready.0.setSignaledValue(PAST_ALL);
            for gate in
                std::mem::take(&mut *self.shared.gates.lock().expect("gates lock")).into_values()
            {
                gate.release();
            }
            self.data = None;
            // SAFETY: the relay is joined and the buffer over the data region
            // is dropped; nothing reads the mapping any more.
            unsafe {
                libc::munmap(self.shared.map as *mut libc::c_void, self.map_len);
                libc::close(self.shared.kq);
                // A group torn down before every rank attached still leaves
                // no name behind (unlinking twice is a no-op).
                libc::shm_unlink(self.name.as_ptr());
            }
            let _ = self.header_bytes;
        }
    }
}

/// Two real processes on this Mac's GPU: the test re-runs itself as rank 0
/// and rank 1 (`PIE_TP_TEST_RANK`), each learning its peer's pid on stdin.
#[cfg(all(test, target_vendor = "apple"))]
fn imp_page() -> usize {
    imp::page_size()
}

#[cfg(all(test, target_vendor = "apple"))]
mod tests {
    use std::io::{BufRead, BufReader, Read, Write};
    use std::process::{Child, Command, Stdio};

    use crate::kernels_metal::Tensor;
    use crate::kernels_metal::collective::{self, TpSlots};
    use crate::kernels_metal::encode::Encode;
    use poem_ir::Dtype;

    use super::{GroupSpec, TpGroup};
    use crate::device::library::Pipelines;
    use crate::device::{Buffer, Context, Handles};
    use crate::encode::Sink;

    const N: u32 = 4096;
    const ITERS: u32 = 64;

    fn slots(handles: &Handles, g: &TpGroup, parity: u64) -> TpSlots {
        let stride = (g.slot_bytes() / 4) as u32;
        let base = g.parity_offset(parity);
        let all = handles
            .bind(g.data(), base, u64::from(g.world()) * g.slot_bytes())
            .unwrap();
        let own = handles
            .bind(
                g.data(),
                base + u64::from(g.rank()) * g.slot_bytes(),
                g.slot_bytes(),
            )
            .unwrap();
        TpSlots {
            slots: Tensor::new(all, g.world(), stride, Dtype::F32),
            own: Tensor::new(own, 1, stride, Dtype::F32),
            world: g.world(),
            stride,
        }
    }

    fn value(rank: u32, iter: u32, i: u32) -> f32 {
        (rank * 100_000 + iter * 7 + i) as f32
    }

    /// One rank: `ITERS` all-reduces of an `N`-float operand, every frame
    /// committed without waiting on the last; the sums checked at the end.
    fn worker(rank: u32, shm: &str, mode: &str) {
        let mut line = String::new();
        std::io::stdin().lock().read_line(&mut line).unwrap();
        let peer: i32 = line.trim().parse().unwrap();
        let ctx = Context::bind().unwrap();
        let group = TpGroup::open(
            &ctx,
            &GroupSpec {
                shm_name: shm.to_string(),
                rank,
                world: 2,
                peer_pids: vec![peer],
                death_fds: vec![],
                slot_bytes: u64::from(N) * 4,
            },
        )
        .unwrap();
        let pipelines = Pipelines::new();
        let handles = Handles::new();
        if mode == "gather" {
            gather_rows(rank, &ctx, &group, &pipelines, &handles);
            return;
        }
        let mut bufs: Vec<Buffer> = (0..ITERS)
            .map(|_| Buffer::zeroed(&ctx, u64::from(N) * 4).unwrap())
            .collect();
        let mut pending = Vec::new();
        for (iter, buf) in bufs.iter_mut().enumerate() {
            let iter = iter as u32;
            if mode == "delay" && rank == 1 && iter == 5 {
                std::thread::sleep(std::time::Duration::from_secs(7));
            }
            if mode == "death" && rank == 1 && iter == 5 {
                std::process::abort();
            }
            let raw: Vec<u8> = (0..N)
                .flat_map(|i| value(rank, iter, i).to_le_bytes())
                .collect();
            buf.write(0, &raw).unwrap();
            let frame = ctx.frame().unwrap();
            {
                let sink = Sink::new(&ctx, &frame, &pipelines, &handles).with_tp(Some(&group));
                let x = Tensor::new(
                    handles.bind(buf, 0, u64::from(N) * 4).unwrap(),
                    1,
                    N,
                    Dtype::F32,
                );
                let (seq, parity) = match group.begin() {
                    Ok(s) => s,
                    Err(why) => {
                        println!("rank {rank}: refused at iter {iter}: {why}");
                        return;
                    }
                };
                let s = slots(&handles, &group, parity);
                collective::tp_publish(&sink, x, s).unwrap();
                sink.exchange(seq).unwrap();
                collective::tp_sum(&sink, s, 0, x).unwrap();
            }
            pending.push(frame.commit_async(None).unwrap());
        }
        for p in pending {
            let _ = p.wait();
        }
        if let Some(why) = group.poisoned() {
            println!("rank {rank}: poisoned: {why}");
            return;
        }
        let mut bad = 0;
        for (iter, buf) in bufs.iter().enumerate() {
            let got = buf.as_slice(0, (N * 4) as usize).unwrap();
            for i in 0..N {
                let have = f32::from_le_bytes(got[(i * 4) as usize..][..4].try_into().unwrap());
                if have != value(0, iter as u32, i) + value(1, iter as u32, i) {
                    bad += 1;
                }
            }
        }
        println!("rank {rank}: done, wrong={bad}");
    }

    /// A column-split 3 x 4 operand on each rank, gathered row by row into
    /// rows 1..4 of a 4 x 8 output (a chunk past the first row): each row
    /// is every rank's row side by side, in rank order.
    fn gather_rows(
        rank: u32,
        ctx: &Context,
        group: &TpGroup,
        pipelines: &Pipelines,
        handles: &Handles,
    ) {
        let (rows, width) = (3u32, 4u32);
        let cell = |w: u32, r: u32, c: u32| (w * 1000 + r * 10 + c) as f32;
        let mut x = Buffer::zeroed(ctx, u64::from(rows * width) * 4).unwrap();
        x.write(
            0,
            &(0..rows * width)
                .flat_map(|i| cell(rank, i / width, i % width).to_le_bytes())
                .collect::<Vec<u8>>(),
        )
        .unwrap();
        let y = Buffer::zeroed(ctx, u64::from((rows + 1) * 2 * width) * 4).unwrap();
        let frame = ctx.frame().unwrap();
        {
            let sink = Sink::new(ctx, &frame, pipelines, handles).with_tp(Some(group));
            let tx = Tensor::new(
                handles.bind(&x, 0, x.bytes()).unwrap(),
                rows,
                width,
                Dtype::F32,
            );
            let ty = Tensor::new(
                handles.bind(&y, 0, y.bytes()).unwrap(),
                rows + 1,
                2 * width,
                Dtype::F32,
            );
            let (seq, parity) = group.begin().unwrap();
            let s = slots(handles, group, parity);
            collective::tp_publish(&sink, tx, s).unwrap();
            sink.exchange(seq).unwrap();
            collective::tp_gather_rows(&sink, s, rows, width, 1, ty).unwrap();
        }
        frame.commit().unwrap();
        let got = y
            .as_slice(0, ((rows + 1) * 2 * width * 4) as usize)
            .unwrap();
        let mut bad = 0;
        for r in 0..rows {
            for w in 0..2 {
                for c in 0..width {
                    let at = (((r + 1) * 2 * width + w * width + c) * 4) as usize;
                    if f32::from_le_bytes(got[at..at + 4].try_into().unwrap()) != cell(w, r, c) {
                        bad += 1;
                    }
                }
            }
        }
        println!("rank {rank}: done, wrong={bad}");
    }

    /// Two ranks gather a column-split value row by row through the group.
    #[test]
    fn two_ranks_gather_a_column_split_value_row_by_row() {
        if !crate::device::present() {
            return;
        }
        let (a, b) = run_pair("gather");
        assert!(a.contains("rank 0: done, wrong=0"), "rank 0: {a}");
        assert!(b.contains("rank 1: done, wrong=0"), "rank 1: {b}");
    }

    fn run_pair(mode: &str) -> (String, String) {
        let shm = format!("/pie-tpt-{}-{mode}", std::process::id());
        let exe = std::env::current_exe().unwrap();
        let spawn = |rank: u32| {
            Command::new(&exe)
                .args([
                    "tp::tests::tp_pair_worker",
                    "--exact",
                    "--nocapture",
                    "--test-threads=1",
                ])
                .env("PIE_TEST_TP_RANK", rank.to_string())
                .env("PIE_TEST_TP_SHM", &shm)
                .env("PIE_TEST_TP_MODE", mode)
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .spawn()
                .unwrap()
        };
        let (mut a, mut b) = (spawn(0), spawn(1));
        let (mut to_a, mut to_b) = (a.stdin.take().unwrap(), b.stdin.take().unwrap());
        writeln!(to_a, "{}", b.id()).unwrap();
        writeln!(to_b, "{}", a.id()).unwrap();
        // What a rank says once it is done, or all it said if it died. A
        // rank that is done stays until it is told to go: one that left
        // while its peer still checked its sums would read there as dead.
        let said = |child: &mut Child, rank: u32| {
            let mut out = BufReader::new(child.stdout.take().unwrap());
            let mut text = String::new();
            while !text.contains(&format!("rank {rank}: ")) && out.read_line(&mut text).unwrap() > 0
            {
            }
            (out, text)
        };
        let told = [said(&mut a, 0), said(&mut b, 1)];
        for to in [&mut to_a, &mut to_b] {
            // One that died reads nothing.
            let _ = writeln!(to, "go");
        }
        let [a_said, b_said] = told.map(|(mut out, mut text)| {
            out.read_to_string(&mut text).unwrap();
            text
        });
        let _ = (a.wait().unwrap(), b.wait().unwrap());
        (a_said, b_said)
    }

    /// A segment its creator has made but not yet sized: a later rank
    /// waits for the size while its peer lives, then attaches.
    #[test]
    fn a_rank_waits_for_its_creator_to_size_the_segment() {
        if !crate::device::present() {
            return;
        }
        let shm = format!("/pie-tpt-{}-sz", std::process::id());
        let name = std::ffi::CString::new(shm.clone()).unwrap();
        // SAFETY: a fresh name of this test's own.
        let fd = unsafe {
            libc::shm_open(
                name.as_ptr(),
                libc::O_CREAT | libc::O_EXCL | libc::O_RDWR,
                0o600 as libc::c_uint,
            )
        };
        assert!(fd >= 0, "the creator makes the segment");
        let spec = GroupSpec {
            shm_name: shm.clone(),
            rank: 1,
            world: 2,
            peer_pids: vec![std::process::id() as i32],
            death_fds: vec![],
            slot_bytes: u64::from(N) * 4,
        };
        let opener = std::thread::spawn(move || {
            let ctx = Context::bind().unwrap();
            TpGroup::open(&ctx, &spec).map(|g| g.world())
        });
        // The opener finds it unsized for a while: its creator sizes it late.
        std::thread::sleep(std::time::Duration::from_millis(200));
        let ps = super::imp_page();
        let len = ps + 2 * 2 * (u64::from(N) as usize * 4).next_multiple_of(ps);
        // SAFETY: sizes the descriptor that made the segment.
        let sized = unsafe { libc::ftruncate(fd, len as libc::off_t) };
        assert_eq!(sized, 0, "the creator sizes it");
        assert_eq!(opener.join().unwrap().expect("the later rank attaches"), 2);
        // SAFETY: closes and unlinks what this test made.
        unsafe {
            libc::close(fd);
            libc::shm_unlink(name.as_ptr());
        }
    }

    /// A segment whose creator exited before sizing it: a later rank refuses
    /// it, naming the gone peer, and does not wait on it.
    #[test]
    fn a_rank_refuses_a_segment_its_gone_creator_never_sized() {
        if !crate::device::present() {
            return;
        }
        let shm = format!("/pie-tpt-{}-gone", std::process::id());
        let name = std::ffi::CString::new(shm.clone()).unwrap();
        // SAFETY: a fresh name of this test's own.
        let fd = unsafe {
            libc::shm_open(
                name.as_ptr(),
                libc::O_CREAT | libc::O_EXCL | libc::O_RDWR,
                0o600 as libc::c_uint,
            )
        };
        assert!(fd >= 0, "the creator makes the segment");
        let mut gone = Command::new("true").spawn().unwrap();
        let pid = gone.id() as i32;
        gone.wait().unwrap();
        let ctx = Context::bind().unwrap();
        let why = TpGroup::open(
            &ctx,
            &GroupSpec {
                shm_name: shm,
                rank: 1,
                world: 2,
                peer_pids: vec![pid],
                death_fds: vec![],
                slot_bytes: u64::from(N) * 4,
            },
        )
        .err()
        .expect("an unsized segment of a gone peer is refused")
        .to_string();
        assert!(why.contains("never sized"), "{why}");
        // SAFETY: closes and unlinks what this test made.
        unsafe {
            libc::close(fd);
            libc::shm_unlink(name.as_ptr());
        }
    }

    /// The worker's entry: inert unless the pair test spawned it.
    #[test]
    fn tp_pair_worker() {
        if let (Ok(rank), Ok(shm), Ok(mode)) = (
            std::env::var("PIE_TEST_TP_RANK"),
            std::env::var("PIE_TEST_TP_SHM"),
            std::env::var("PIE_TEST_TP_MODE"),
        ) {
            worker(rank.parse().unwrap(), &shm, &mode);
            // Its peer may not be done yet (`run_pair`).
            let _ = std::io::stdin().lock().read_line(&mut String::new());
        }
    }

    /// Two ranks all-reduce 64 times over the group, every frame committed
    /// without a host wait between: every sum lands, bit for bit.
    #[test]
    fn two_ranks_all_reduce_through_the_group() {
        if !crate::device::present() {
            return;
        }
        let (a, b) = run_pair("ok");
        assert!(a.contains("rank 0: done, wrong=0"), "rank 0: {a}");
        assert!(b.contains("rank 1: done, wrong=0"), "rank 1: {b}");
    }

    /// A peer that is alive but stalls 7 s (past Metal's few-second event-wait
    /// limit) holds the exchange; nothing fails, every sum lands.
    #[test]
    fn a_slow_live_peer_fails_no_step() {
        if !crate::device::present() {
            return;
        }
        let (a, b) = run_pair("delay");
        assert!(a.contains("rank 0: done, wrong=0"), "rank 0: {a}");
        assert!(b.contains("rank 1: done, wrong=0"), "rank 1: {b}");
    }

    /// A peer that dies mid-run poisons the group: the survivor's held
    /// buffers drain and it reports why, no hang.
    #[test]
    fn a_dead_peer_poisons_the_group() {
        if !crate::device::present() {
            return;
        }
        let t0 = std::time::Instant::now();
        let (a, _) = run_pair("death");
        assert!(
            a.contains("rank 0: poisoned") || a.contains("rank 0: refused"),
            "rank 0: {a}"
        );
        assert!(t0.elapsed() < std::time::Duration::from_secs(60), "no hang");
    }
}
