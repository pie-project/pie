//! Page-locked memory the driver refuses while the host has plenty. A driver
//! asked to pin memory may be refused for a while beside a download or an
//! import, whose file pages lie dirty until they are written; nothing in the
//! driver's own call waits for that. [`with_room`] asks again after a pause,
//! each twice the last, and where little lies free it first makes the kernel
//! give clean file cache back, by taking ordinary memory and letting go of it.

use std::fmt;
use std::time::Duration;
#[cfg(target_os = "linux")]
use std::time::Instant;

const MIB: u64 = 1 << 20;
const GIB: u64 = 1 << 30;

/// The pause before an ask is first made again, each next twice the last, and
/// how many are made: 0.1 to 1.6 s, 3.1 s in all.
const FIRST_PAUSE: Duration = Duration::from_millis(100);
const TRIES: u32 = 5;
/// The longest ordinary memory is taken for before one ask.
#[cfg(target_os = "linux")]
const TAKING: Duration = Duration::from_secs(1);
/// The most ordinary memory held at once to make room.
const MOST: u64 = 16 * GIB;

/// What the host held when an ask was refused, in bytes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Host {
    pub free: u64,
    /// What the process may have ([`crate::host_memory::available`]).
    pub available: u64,
    /// File cache the kernel can give back at once.
    pub clean: u64,
    /// File cache changed and not yet written, or being written: none of it
    /// is given back before it is.
    pub dirty: u64,
}

impl fmt::Display for Host {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "the host has {} MiB free, {} MiB of clean file cache and {} MiB dirty or under \
             writeback, {} MiB of it available to this process",
            self.free / MIB,
            self.clean / MIB,
            self.dirty / MIB,
            self.available / MIB
        )
    }
}

impl Host {
    /// Read now; `None` off Linux, or where a reading cannot be taken.
    #[must_use]
    pub fn now() -> Option<Host> {
        #[cfg(target_os = "linux")]
        {
            let meminfo = std::fs::read_to_string("/proc/meminfo").ok()?;
            Host::of(&meminfo, crate::host_memory::available().ok()?.bytes())
        }
        #[cfg(not(target_os = "linux"))]
        None
    }

    /// What `/proc/meminfo`'s text says, the process having `available`;
    /// `None` where it states no such figure.
    #[must_use]
    pub fn of(meminfo: &str, available: u64) -> Option<Host> {
        let of = |name: &str| {
            let line = meminfo.lines().find_map(|line| line.strip_prefix(name))?;
            let kib: u64 = line.trim().strip_suffix("kB")?.trim().parse().ok()?;
            kib.checked_mul(1024)
        };
        let dirty = of("Dirty:")?.saturating_add(of("Writeback:")?);
        // (`Cached` counts shared memory too, which no file holds)
        let files = of("Active(file):")?.saturating_add(of("Inactive(file):")?);
        Some(Host {
            free: of("MemFree:")?,
            available,
            clean: files.saturating_sub(dirty),
            dirty,
        })
    }

    /// What an ask of `ask` bytes leaves of the memory the process may have
    /// of `cache` and what lies free; `None` where that is not ample.
    fn left(&self, ask: u64, cache: u64) -> Option<u64> {
        let spare = (self.free.saturating_add(cache)).min(self.available);
        let left = spare.saturating_sub(ask);
        (left >= ask.saturating_add(256 * MIB)).then_some(left)
    }

    /// The pause before an ask of `ask` bytes refused `tried` times before is
    /// made again, dirty pages being written meanwhile; `None` where the
    /// refusal stands: the host or a cgroup of the process is short even once
    /// they are, or was asked enough.
    #[must_use]
    pub fn pause(&self, ask: u64, tried: u32) -> Option<Duration> {
        let cache = self.clean.saturating_add(self.dirty);
        (tried < TRIES && self.left(ask, cache).is_some()).then(|| FIRST_PAUSE * (1 << tried))
    }

    /// What to take and let go before an ask of `ask` bytes refused `tried`
    /// times before is made again; `None` where that would give nothing back:
    /// no clean cache worth the ask, or more free memory than may be taken.
    #[must_use]
    pub fn room_to_make(&self, ask: u64, tried: u32) -> Option<Room> {
        let left = self.left(ask, self.clean)?;
        if self.clean < ask {
            return None;
        }
        let back = ask
            .saturating_mul(2)
            .max(512 * MIB)
            .saturating_mul(1 << tried);
        let most = self.free.saturating_add(back).min(MOST).min(left / 2);
        // (what does not pass the free memory has nothing given back)
        (most > self.free).then_some(Room { back, most })
    }
}

/// How ordinary memory is taken to have file cache given back. The kernel
/// gives none while free memory serves, so what lies free is taken first.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Room {
    /// The cache to have given back.
    pub back: u64,
    /// The most to take for it: no more than half of what the ask leaves the
    /// process, its cgroups' limits counted.
    pub most: u64,
}

impl Room {
    /// Whether to take no more once `taken` is, the host holding `now` where
    /// it held `then`: enough was given back, as much is taken as may be, or
    /// others took what was left meanwhile.
    #[must_use]
    pub fn made(&self, then: Host, now: Host, taken: u64) -> bool {
        taken >= self.most
            || (now.free.saturating_add(taken)) >= then.free.saturating_add(self.back)
            || now.available < then.available / 2
    }
}

/// `make`'s answer, asked again after a pause ([`Host::pause`]) while it is
/// refused for memory (`short`) and the host has plenty. A refusal that stands
/// for memory comes with what the host held, where that can be read. An ask
/// made inside another's `make` is made once: the outer one waits.
///
/// # Errors
///
/// `make`'s own, the last time it was asked.
#[cfg(target_os = "linux")]
pub fn with_room<T, E>(
    what: &str,
    ask: u64,
    short: impl Fn(&E) -> bool,
    mut make: impl FnMut() -> Result<T, E>,
) -> Result<T, (E, Option<Host>)> {
    thread_local! {
        static WAITING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }
    struct Outer(bool);
    impl Drop for Outer {
        fn drop(&mut self) {
            WAITING.set(self.0);
        }
    }
    let outer = Outer(WAITING.replace(true));
    let start = Instant::now();
    let mut tried = 0;
    loop {
        let refused = match make() {
            Ok(made) => {
                if tried > 0 {
                    tracing::info!(
                        what,
                        mib = ask / MIB,
                        tried,
                        waited_ms = start.elapsed().as_millis() as u64,
                        "pinned, asked again"
                    );
                }
                return Ok(made);
            }
            Err(refused) => refused,
        };
        if outer.0 || !short(&refused) {
            return Err((refused, None));
        }
        let host = Host::now();
        let Some((then, pause)) = host.and_then(|host| Some((host, host.pause(ask, tried)?)))
        else {
            return Err((refused, host));
        };
        tracing::debug!(what, tried, ?pause, "refused, to be asked again: {then}");
        std::thread::sleep(pause);
        // (all of it let go again before the next ask)
        if let Some(now) = Host::now()
            && let Some(room) = now.room_to_make(ask, tried)
        {
            take(room, now, Instant::now() + TAKING);
        }
        tried += 1;
    }
}

/// Takes ordinary memory a piece at a time, every page of it written, until
/// the room is made ([`Room::made`]) or it is `until`, and lets go of it all.
#[cfg(target_os = "linux")]
#[allow(unsafe_code)]
fn take(room: Room, then: Host, until: Instant) {
    const PAGE: usize = 4 << 10;
    const PIECE: usize = 256 << 20;
    const THREADS: usize = 8;
    let Ok(bytes) = usize::try_from(room.most) else {
        return;
    };
    // SAFETY: a fresh private anonymous mapping of a stated length, owned by
    // this call alone.
    let at = unsafe {
        libc::mmap(
            std::ptr::null_mut(),
            bytes,
            libc::PROT_READ | libc::PROT_WRITE,
            libc::MAP_PRIVATE | libc::MAP_ANONYMOUS | libc::MAP_NORESERVE,
            -1,
            0,
        )
    };
    if at == libc::MAP_FAILED {
        return;
    }
    let base = at as usize;
    let mut taken = 0;
    while Instant::now() < until {
        // (a reading that fails ends it: a limit may be what it could not read)
        let Some(now) = Host::now() else { break };
        if room.made(then, now, taken as u64) {
            break;
        }
        let end = bytes.min(taken + PIECE);
        std::thread::scope(|scope| {
            for from in (taken..end).step_by(PIECE / THREADS) {
                scope.spawn(move || {
                    for page in (from..end.min(from + PIECE / THREADS)).step_by(PAGE) {
                        // SAFETY: inside the mapping made above, each page
                        // one thread's.
                        unsafe { std::ptr::write_volatile((base + page) as *mut u8, 1) };
                    }
                });
            }
        });
        taken = end;
    }
    // SAFETY: the mapping made above, no thread left in it.
    unsafe { libc::munmap(at, bytes) };
}

/// `make`'s answer: what the host holds is read on Linux alone
/// ([`Host::now`]), so a refusal stands elsewhere.
///
/// # Errors
///
/// `make`'s own.
#[cfg(not(target_os = "linux"))]
pub fn with_room<T, E>(
    _what: &str,
    _ask: u64,
    _short: impl Fn(&E) -> bool,
    mut make: impl FnMut() -> Result<T, E>,
) -> Result<T, (E, Option<Host>)> {
    make().map_err(|refused| (refused, None))
}

#[cfg(test)]
mod tests {
    use super::*;

    const ASK: u64 = 128 * MIB;

    fn host(free: u64, available: u64, clean: u64) -> Host {
        Host {
            free,
            available,
            clean,
            dirty: 0,
        }
    }

    /// A host after a large import: 40 GiB lie free, and of 300 GiB of file
    /// pages 260 wait to be written.
    const IMPORTING: &str = "\
MemTotal:       394000000 kB
MemFree:         41943040 kB
MemAvailable:   356515840 kB
Cached:         325058560 kB
Active(file):   104857600 kB
Inactive(file): 209715200 kB
Dirty:          251658240 kB
Writeback:       20971520 kB
Shmem:           10485760 kB
";

    #[test]
    fn a_refusal_says_what_is_clean_and_what_waits_to_be_written() {
        let read = Host::of(IMPORTING, 340 * GIB).expect("it states them");
        assert_eq!(
            (read.free, read.clean, read.dirty),
            (40 * GIB, 40 * GIB, 260 * GIB)
        );
        assert_eq!(
            read.to_string(),
            "the host has 40960 MiB free, 40960 MiB of clean file cache and 266240 MiB dirty or \
             under writeback, 348160 MiB of it available to this process"
        );
        assert_eq!(Host::of("MemFree: 1 kB\n", GIB), None);
        // 100 GiB is ample once the dirty pages are written, so it is waited
        // for, and no room is made by them before; 200 is not even then.
        assert_eq!(read.pause(100 * GIB, 0), Some(FIRST_PAUSE));
        assert_eq!(read.room_to_make(100 * GIB, 0), None);
        assert_eq!(read.pause(200 * GIB, 0), None);
    }

    #[test]
    fn an_ask_is_made_again_after_longer_and_longer_while_memory_is_ample() {
        // Mostly free: nothing to give back, and still asked again.
        let idle = host(900 * GIB, 900 * GIB, 0);
        let pauses: Vec<u128> = (0..)
            .map_while(|tried| idle.pause(ASK, tried))
            .map(|pause| pause.as_millis())
            .collect();
        assert_eq!(pauses, [100, 200, 400, 800, 1600]);
        assert_eq!(idle.room_to_make(ASK, 0), None);
        let short = host(100 * MIB, 300 * MIB, 200 * MIB);
        assert_eq!(short.pause(ASK, 0), None);
    }

    #[test]
    fn clean_cache_is_given_back_where_little_lies_free() {
        let full = host(9 * GIB, 972 * GIB, 963 * GIB);
        let room = |back: u64, most: u64| Some(Room { back, most });
        assert_eq!(
            full.room_to_make(ASK, 0),
            room(512 * MIB, 9 * GIB + 512 * MIB)
        );
        assert_eq!(full.room_to_make(ASK, 2), room(2 * GIB, 11 * GIB));
        let half = host(595 * GIB, 972 * GIB, 370 * GIB);
        assert_eq!(half.room_to_make(ASK, 0), None);
        // A cgroup leaves the process less than the host has: never more than
        // half of what the ask leaves there, and nothing where that is free.
        let capped = host(200 * MIB, 1152 * MIB, 970 * GIB);
        assert_eq!(capped.room_to_make(ASK, 0), room(512 * MIB, 512 * MIB));
        let capped = host(9 * GIB, 4 * GIB, 970 * GIB);
        assert_eq!(capped.room_to_make(ASK, 0), None);
    }

    #[test]
    fn room_is_made_once_enough_is_given_back() {
        let room = Room {
            back: GIB,
            most: 10 * GIB,
        };
        let then = host(9 * GIB, 972 * GIB, 970 * GIB);
        let made = |now, taken| room.made(then, now, taken);
        assert!(
            !made(host(GIB, 964 * GIB, 970 * GIB), 8 * GIB),
            "free memory served"
        );
        assert!(
            made(host(GIB, 963 * GIB, 969 * GIB), 9 * GIB),
            "a GiB given back"
        );
        assert!(
            made(host(0, 962 * GIB, 970 * GIB), 10 * GIB),
            "all it may take"
        );
        assert!(
            made(host(9 * GIB, 400 * GIB, 400 * GIB), 0),
            "others took it"
        );
    }

    #[test]
    fn an_ask_refused_for_another_reason_is_made_once() {
        let mut asked = 0;
        let refused = with_room(
            "a test",
            ASK,
            |_: &&str| false,
            || {
                asked += 1;
                Err::<(), _>("no device")
            },
        );
        assert_eq!((refused, asked), (Err(("no device", None)), 1));
    }
}
