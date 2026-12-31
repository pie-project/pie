//! A process that dies says why. A watched process forks at start
//! ([`watch`]): the child runs on, and the parent waits on it and, where it
//! dies of a signal or a failing exit, logs how (the signal, a core dumped,
//! the OOM kills its memory cgroup counted while it ran, that cgroup's limit
//! and peak) and the last fire the child noted ([`note_fire`]), and how long
//! before it died. A SIGKILL (the kernel's OOM killer) leaves the dying
//! process no word of its own; its watch has them. The watch then ends as
//! the child did: it raises the child's signal on itself (a supervisor sees
//! the signal, not an exit code), or exits with its status.
//!
//! The child notes into a page it shares with its watch: counters stored
//! into memory, no formatting, cheap enough for every fire. A process no
//! watch forked notes nothing ([`watched`] is false).

// a page shared across a fork, `fork`, `waitpid`, `kill`, signal masks: libc's
#![allow(unsafe_code)]

use std::sync::atomic::{AtomicPtr, AtomicU64, Ordering};

/// The program instances a note keeps; past them it counts how many more.
const INSTANCES: usize = 32;

/// The page a watched process notes into, shared with its watch.
#[repr(C)]
struct Page {
    /// Odd while a note is being written.
    seq: AtomicU64,
    /// When the note was written, in ms since the Unix epoch; 0 for none.
    at_ms: AtomicU64,
    /// Not 0 once the process has logged why it ends ([`told`]).
    told: AtomicU64,
    /// The engine, the fire, its steps, rows and lanes, and its instances'
    /// count.
    fire: [AtomicU64; 6],
    instances: [AtomicU64; INSTANCES],
}

static PAGE: AtomicPtr<Page> = AtomicPtr::new(std::ptr::null_mut());

/// Whether a watch keeps this process's last fire.
#[must_use]
pub fn watched() -> bool {
    !PAGE.load(Ordering::Relaxed).is_null()
}

/// This process has logged why it ends, as its last line: its watch adds
/// none below it. A no-op where no watch forked it.
pub fn told() {
    let page = PAGE.load(Ordering::Acquire);
    if !page.is_null() {
        // SAFETY: `PAGE` is set once, to a page mapped for the process's life.
        unsafe { &*page }.told.store(1, Ordering::Release);
    }
}

/// A fire an engine is handed: noted, in place of the last, for the watch
/// to log should the process die in it. A no-op where no watch forked it.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Fire<'a> {
    pub engine: u64,
    pub fire: u64,
    pub steps: u64,
    pub rows: u64,
    pub lanes: u64,
    /// The program instances it runs.
    pub instances: &'a [u64],
}

/// Notes `fire` (see [`Fire`]).
pub fn note_fire(fire: &Fire<'_>) {
    let page = PAGE.load(Ordering::Acquire);
    if page.is_null() {
        return;
    }
    // SAFETY: `PAGE` is set once, to a page mapped for the process's life.
    let page = unsafe { &*page };
    // a writer at a time: the note's sequence from even to odd
    loop {
        let seq = page.seq.load(Ordering::Relaxed);
        if seq % 2 == 0
            && page
                .seq
                .compare_exchange_weak(seq, seq + 1, Ordering::Acquire, Ordering::Relaxed)
                .is_ok()
        {
            break;
        }
        std::hint::spin_loop();
    }
    let counts = [
        fire.engine,
        fire.fire,
        fire.steps,
        fire.rows,
        fire.lanes,
        fire.instances.len() as u64,
    ];
    for (at, count) in page.fire.iter().zip(counts) {
        at.store(count, Ordering::Relaxed);
    }
    for (at, &instance) in page.instances.iter().zip(fire.instances) {
        at.store(instance, Ordering::Relaxed);
    }
    page.at_ms.store(now_ms(), Ordering::Relaxed);
    page.seq.fetch_add(1, Ordering::Release);
}

fn now_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| u64::try_from(d.as_millis()).unwrap_or(u64::MAX))
}

/// The child's last note, told, and when it was written (ms since the
/// epoch): partial where the child died writing it.
#[cfg_attr(not(all(target_os = "linux", feature = "process")), allow(dead_code))]
fn last_note(page: &Page) -> Option<(String, u64)> {
    let at_ms = page.at_ms.load(Ordering::Acquire);
    if at_ms == 0 {
        return None;
    }
    let partial = page.seq.load(Ordering::Acquire) % 2 == 1;
    let [engine, fire, steps, rows, lanes, n] =
        page.fire.each_ref().map(|at| at.load(Ordering::Relaxed));
    let shown = usize::try_from(n).map_or(INSTANCES, |n| n.min(INSTANCES));
    let instances: Vec<u64> = (page.instances[..shown].iter())
        .map(|at| at.load(Ordering::Relaxed))
        .collect();
    let more = n.saturating_sub(shown as u64);
    let more = if more > 0 {
        format!(" and {more} more")
    } else {
        String::new()
    };
    let partial = if partial {
        " (partial: it died writing this note)"
    } else {
        ""
    };
    Some((
        format!(
            "engine {engine} was handed fire {fire}: {steps} step(s), {rows} rows over {lanes} \
             lanes, of program instance(s) {instances:?}{more}{partial}"
        ),
        at_ms,
    ))
}

/// How a watched child ended: its `waitpid` status, read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum End {
    Exited(i32),
    Signaled { signal: i32, core: bool },
}

impl End {
    /// The status to exit with where the end cannot be raised: the child's
    /// code, or a shell's `128 + signal`.
    #[must_use]
    pub fn code(self) -> u8 {
        match self {
            End::Exited(code) => u8::try_from(code & 0xff).unwrap_or(1),
            End::Signaled { signal, .. } => u8::try_from((128 + signal) & 0xff).unwrap_or(1),
        }
    }
}

/// What the memory cgroup a process runs in has counted: its OOM kills, its
/// limit and its peak charge, each where it states one (the host's reading
/// of its cgroups is `engine::host_memory`'s; the watch is handed it).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Memory {
    pub oom_kills: Option<u64>,
    pub limit: Option<u64>,
    pub peak: Option<u64>,
}

/// What the watch of process `name` (pid `pid`) says of its end `end`: how
/// it died, what its memory cgroup counted while it ran (`before`, at its
/// start, and `after`), and its last note (`last`, with the ms since it was
/// written); `None` where it exited cleanly.
#[must_use]
pub fn report(
    name: &str,
    pid: i32,
    end: End,
    before: Memory,
    after: Memory,
    last: Option<(String, u64)>,
) -> Option<String> {
    let how = match end {
        End::Exited(0) => return None,
        End::Exited(code) => format!("exited with status {code}"),
        End::Signaled { signal, core } => format!(
            "was killed by signal {signal} ({}){}",
            signal_name(signal),
            if core { ", its core dumped" } else { "" }
        ),
    };
    let gib = |bytes: u64| format!("{:.1} GiB", bytes as f64 / f64::from(1u32 << 30));
    let kills = match (before.oom_kills, after.oom_kills) {
        (Some(from), Some(to)) if to > from => {
            let limit = after
                .limit
                .map_or(String::new(), |l| format!("; its limit {}", gib(l)));
            let peak = after
                .peak
                .map_or(String::new(), |p| format!(", its peak {}", gib(p)));
            format!(
                "; the memory cgroup it ran in counted {} OOM kill{} while it ran{limit}{peak}: \
                 the kernel's OOM killer, most likely",
                to - from,
                if to - from == 1 { "" } else { "s" }
            )
        }
        (Some(_), Some(_)) => "; its memory cgroup counted no OOM kill while it ran".into(),
        _ => String::new(),
    };
    let last = last.map_or_else(
        || "; it noted no fire".to_string(),
        |(state, ago_ms)| {
            format!(
                "; its last state, {:.1} s before: {state}",
                ago_ms as f64 / 1e3
            )
        },
    );
    Some(format!("the {name} process (pid {pid}) {how}{kills}{last}"))
}

/// A signal's name, as `kill -l` spells it.
#[must_use]
pub fn signal_name(signal: i32) -> &'static str {
    match signal {
        1 => "SIGHUP",
        2 => "SIGINT",
        3 => "SIGQUIT",
        4 => "SIGILL",
        5 => "SIGTRAP",
        6 => "SIGABRT",
        7 => "SIGBUS",
        8 => "SIGFPE",
        9 => "SIGKILL",
        10 => "SIGUSR1",
        11 => "SIGSEGV",
        12 => "SIGUSR2",
        13 => "SIGPIPE",
        14 => "SIGALRM",
        15 => "SIGTERM",
        _ => "a signal",
    }
}

#[cfg(all(target_os = "linux", feature = "process"))]
mod fork {
    use std::sync::atomic::{AtomicI32, Ordering};

    use super::{End, Memory, PAGE, Page, last_note, now_ms, report};

    /// The signals a watch hands its child: the ones that stop a process.
    const FORWARDED: [libc::c_int; 4] = [libc::SIGINT, libc::SIGTERM, libc::SIGHUP, libc::SIGQUIT];

    static CHILD: AtomicI32 = AtomicI32::new(0);

    extern "C" fn forward(signal: libc::c_int) {
        let child = CHILD.load(Ordering::Relaxed);
        if child > 0 {
            // SAFETY: `kill` is async-signal-safe.
            unsafe {
                libc::kill(child, signal);
            }
        }
    }

    /// The forwarded signals, as a set.
    fn forwarded() -> libc::sigset_t {
        // SAFETY: a zeroed set, emptied and filled by libc.
        unsafe {
            let mut set: libc::sigset_t = std::mem::zeroed();
            libc::sigemptyset(&raw mut set);
            for signal in FORWARDED {
                libc::sigaddset(&raw mut set, signal);
            }
            set
        }
    }

    fn mask(how: libc::c_int, set: &libc::sigset_t) {
        // SAFETY: a set built by `forwarded`.
        unsafe {
            libc::pthread_sigmask(how, set, std::ptr::null_mut());
        }
    }

    /// Forks the process to watch it: in the child (and where the fork
    /// fails, unwatched) `None`, and the process runs on. In the parent,
    /// once the child has ended and the watch has logged why (see the
    /// module), it ends as the child did: the child's signal raised on
    /// itself, else `Some` of how it ended (exit with [`End::code`]).
    /// `memory` reads the memory cgroup's counts, at the start and the end.
    ///
    /// Call it first in `main`, past any one-shot path (`--help`), before
    /// any thread starts: a fork carries the calling thread alone.
    #[must_use]
    pub fn watch(name: &str, memory: fn() -> Memory) -> Option<End> {
        // SAFETY: an anonymous shared mapping of one page, kept for life.
        let page = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                std::mem::size_of::<Page>(),
                libc::PROT_READ | libc::PROT_WRITE,
                libc::MAP_SHARED | libc::MAP_ANONYMOUS,
                -1,
                0,
            )
        };
        if page == libc::MAP_FAILED {
            return None;
        }
        let before = memory();
        // A stop signal between the fork and the watch's handlers waits
        // (blocked), then reaches the child through them.
        let stops = forwarded();
        mask(libc::SIG_BLOCK, &stops);
        // SAFETY: getpid and fork, before any other thread exists.
        let (parent, pid) = unsafe { (libc::getpid(), libc::fork()) };
        match pid {
            -1 => {
                mask(libc::SIG_UNBLOCK, &stops);
                None
            }
            0 => {
                PAGE.store(page.cast(), Ordering::Release);
                // dies with its watch; a watch that died before this line
                // left it to init already
                // SAFETY: prctl with an integer argument.
                unsafe {
                    libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGKILL);
                    if libc::getppid() != parent {
                        libc::_exit(1);
                    }
                }
                mask(libc::SIG_UNBLOCK, &stops);
                None
            }
            child => {
                CHILD.store(child, Ordering::Relaxed);
                for signal in FORWARDED {
                    // SAFETY: a handler that only forwards the signal.
                    unsafe {
                        libc::signal(signal, forward as *const () as libc::sighandler_t);
                    }
                }
                mask(libc::SIG_UNBLOCK, &stops);
                let end = wait(child);
                // SAFETY: the page mapped above; the child is gone.
                let page = unsafe { &*page.cast::<Page>() };
                let last = last_note(page).map(|(state, at)| (state, now_ms().saturating_sub(at)));
                let told = page.told.load(Ordering::Acquire) != 0;
                if !(told && matches!(end, End::Exited(_)))
                    && let Some(said) = report(name, child, end, before, memory(), last)
                {
                    let _ = tracing_subscriber::fmt()
                        .with_writer(std::io::stderr)
                        .try_init();
                    tracing::error!("{said}");
                }
                if let End::Signaled { signal, .. } = end {
                    raise(signal);
                }
                Some(end)
            }
        }
    }

    /// Ends the watch by `signal`, as its child ended: its default action,
    /// unblocked and raised (its core left to the child's, not dumped
    /// again). Returns where the signal does not end the process.
    fn raise(signal: libc::c_int) {
        // SAFETY: setrlimit, signal, sigprocmask and kill on this process.
        unsafe {
            let none = libc::rlimit {
                rlim_cur: 0,
                rlim_max: 0,
            };
            libc::setrlimit(libc::RLIMIT_CORE, &raw const none);
            libc::signal(signal, libc::SIG_DFL);
            let mut set: libc::sigset_t = std::mem::zeroed();
            libc::sigemptyset(&raw mut set);
            libc::sigaddset(&raw mut set, signal);
            libc::pthread_sigmask(libc::SIG_UNBLOCK, &raw const set, std::ptr::null_mut());
            libc::kill(libc::getpid(), signal);
        }
    }

    fn wait(child: i32) -> End {
        let mut status = 0;
        loop {
            // SAFETY: waiting on our own child.
            let got = unsafe { libc::waitpid(child, &raw mut status, 0) };
            if got == child {
                break;
            }
            if got == -1
                && std::io::Error::last_os_error().kind() != std::io::ErrorKind::Interrupted
            {
                return End::Exited(1);
            }
        }
        if libc::WIFSIGNALED(status) {
            End::Signaled {
                signal: libc::WTERMSIG(status),
                core: libc::WCOREDUMP(status),
            }
        } else {
            End::Exited(libc::WEXITSTATUS(status))
        }
    }
}

#[cfg(all(target_os = "linux", feature = "process"))]
pub use fork::watch;

/// Not watched off Linux: the process runs on.
#[cfg(all(not(target_os = "linux"), feature = "process"))]
#[must_use]
pub fn watch(_name: &str, _memory: fn() -> Memory) -> Option<End> {
    None
}
