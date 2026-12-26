//! What the host's memory has available to this process: the least of what
//! the kernel counts available (`MemAvailable` in `/proc/meminfo`) and what
//! each cgroup ancestor of the process with a memory limit leaves under it,
//! v2 or v1's memory controller.
//!
//! `MemAvailable` is the host's. A process in a cgroup whose `memory.max`
//! sits below the host's RAM (a systemd slice, a container) is OOM-killed
//! at that cap however much the host has free. Every ancestor's cap binds,
//! so each from the process's own group (`0::<path>` in
//! `/proc/self/cgroup`) up to the root `/sys/fs/cgroup` is read: where it
//! states a numeric `memory.max`, it leaves `memory.max` less its
//! `memory.current`, less the page cache in that charge the kernel gives
//! back before a charge fails ([`Binding::reclaimable`]). `max` there means
//! no limit, and a group with no `memory.max` (the root, or one without the
//! memory controller) caps nothing. A process with no cgroup v2 path is
//! capped by none. Under cgroup v1 (a container on Docker's cgroupfs
//! driver) the memory controller's group (`<n>:memory:<path>`, mounted at
//! `/sys/fs/cgroup/memory`) binds alike: `memory.limit_in_bytes` less
//! `memory.usage_in_bytes`, less the same page cache by v1's `total_` names.
//!
//! A reading that cannot be taken is refused by name: no `MemAvailable`,
//! or a group whose `memory.max` or `memory.current` cannot be read as a
//! number. `/proc/meminfo` and cgroups are Linux's (and Android's). macOS
//! counts its own pages ([`Available::host`]) and has no cgroups; on another
//! platform the reading is refused by name, and a load states its host
//! budget instead.

#[cfg(any(target_os = "linux", target_os = "android"))]
use std::path::{Path, PathBuf};

/// Where the cgroup v2 hierarchy is mounted.
#[cfg(any(target_os = "linux", target_os = "android"))]
const CGROUP_ROOT: &str = "/sys/fs/cgroup";

/// What the host had available to the process when read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Available {
    /// `MemAvailable` from `/proc/meminfo`, in bytes; macOS's free pages and
    /// those it gives back without writing to swap, its file cache and what
    /// processes marked purgeable.
    pub host: u64,
    /// The least any capped cgroup ancestor leaves (`memory.max` less
    /// `memory.current`), `None` where none is capped.
    pub cgroup: Option<u64>,
    /// The cgroup that leaves [`Self::cgroup`], as it was read.
    pub binding: Option<Binding>,
}

/// A capped cgroup as read: its limit and what is charged to it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Binding {
    /// v1's memory controller, else v2.
    pub v1: bool,
    pub limit: u64,
    /// Its charge (`memory.current`, v1's `memory.usage_in_bytes`).
    pub usage: u64,
    /// Of the charge, its file cache on the active list.
    pub active_file: u64,
    /// Of the charge, its file cache on the inactive list.
    pub inactive_file: u64,
    /// Of the charge, its file pages that are not given back at once:
    /// mapped (v2's `file_mapped`, v1's `total_mapped_file`), dirty
    /// (`file_dirty`, `total_dirty`) and under writeback (`file_writeback`,
    /// `total_writeback`), summed.
    pub held_file: u64,
}

impl Binding {
    /// The page cache in the charge the kernel gives back on demand: the
    /// file pages on its active and inactive lists, less those mapped, dirty
    /// or under writeback. Shmem sits on the anon lists and mlocked pages on
    /// the unevictable list, so neither is in the file lists to subtract
    /// (cgroup-v2.rst, `memory.stat`; cgroup-v1/memory.rst, 5.2). The three
    /// held counters are type-based and may overlap one another, so each is
    /// taken whole. Mapped pages are somebody's working set, this process's
    /// mapped weights among them, so they are never room.
    #[must_use]
    pub fn reclaimable(&self) -> u64 {
        self.active_file
            .saturating_add(self.inactive_file)
            .saturating_sub(self.held_file)
    }
}

/// Whole MiB, as a reading is told.
fn mib(bytes: u64) -> String {
    format!("{} MiB", bytes >> 20)
}

/// What the room is and why: the host's `MemAvailable`, and the cgroup that
/// caps it below, with its limit and what is using it.
impl std::fmt::Display for Available {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{} available", mib(self.bytes()))?;
        match (self.cgroup, self.binding) {
            (Some(room), Some(group)) if room < self.host => write!(
                f,
                " (the host has {}; its memory cgroup{} caps the process at its {} limit, \
                 {} of it in use, {} of that page cache the kernel gives back on demand: \
                 {} active and {} inactive file cache, less {} mapped, dirty or under \
                 writeback, which is not counted)",
                mib(self.host),
                if group.v1 { " (v1)" } else { "" },
                mib(group.limit),
                mib(group.usage),
                mib(group.reclaimable()),
                mib(group.active_file),
                mib(group.inactive_file),
                mib(group.held_file),
            ),
            _ if cfg!(target_os = "macos") => {
                write!(f, " (the host's free, file cache and purgeable pages)")
            }
            _ => write!(
                f,
                " (the host's MemAvailable; no memory cgroup caps it below)"
            ),
        }
    }
}

impl Available {
    /// What the process may take: the least of [`Self::host`] and
    /// [`Self::cgroup`].
    #[must_use]
    pub fn bytes(&self) -> u64 {
        self.cgroup
            .map_or(self.host, |cgroup| cgroup.min(self.host))
    }
}

/// What the host has available to the process now, read as the module doc
/// says.
///
/// # Errors
///
/// Names the reading that could not be taken.
#[cfg(any(target_os = "linux", target_os = "android"))]
pub fn available() -> Result<Available, String> {
    let meminfo =
        std::fs::read_to_string("/proc/meminfo").map_err(|e| format!("/proc/meminfo: {e}"))?;
    // No `/proc/self/cgroup` (a host without cgroups) caps nothing.
    let own = std::fs::read_to_string("/proc/self/cgroup").ok();
    available_of(&meminfo, own.as_deref(), Path::new(CGROUP_ROOT), |path| {
        std::fs::read_to_string(path)
    })
}

/// What the host has available to the process now, read as the module doc
/// says.
///
/// # Errors
///
/// The kernel does not answer.
#[cfg(target_os = "macos")]
#[allow(unsafe_code)]
pub fn available() -> Result<Available, String> {
    use std::mem::size_of;
    // Each call for the port adds a reference to it.
    static HOST: std::sync::OnceLock<libc::mach_port_t> = std::sync::OnceLock::new();
    // SAFETY: no arguments; the call answers this task's host port.
    #[allow(deprecated, reason = "the mach crate is not a dependency for one call")]
    let host = *HOST.get_or_init(|| unsafe { libc::mach_host_self() });
    // SAFETY: a zeroed `vm_statistics64` is valid plain data.
    let mut pages: libc::vm_statistics64 = unsafe { std::mem::zeroed() };
    let mut count = (size_of::<libc::vm_statistics64>() / size_of::<libc::integer_t>()) as u32;
    // SAFETY: `count` states `pages`' size in the kernel's units; the call
    // writes no more. `sysconf` reads a constant of the system.
    let (status, page) = unsafe {
        let pages = (&raw mut pages).cast();
        #[allow(deprecated, reason = "the mach crate is not a dependency for one call")]
        let status = libc::host_statistics64(host, libc::HOST_VM_INFO64, pages, &raw mut count);
        (status, libc::sysconf(libc::_SC_PAGESIZE))
    };
    let page = u64::try_from(page).unwrap_or(0);
    if status != 0 || page == 0 {
        return Err(format!("host_statistics64 answers {status}"));
    }
    // The free pages count those read ahead of a file, which the file cache
    // may count too.
    let free = pages.free_count.saturating_sub(pages.speculative_count);
    let pages = [free, pages.external_page_count, pages.purgeable_count];
    Ok(Available {
        host: pages.into_iter().map(u64::from).sum::<u64>() * page,
        cgroup: None,
        binding: None,
    })
}

/// What the host has available to the process: not read on this platform.
///
/// # Errors
///
/// Always: the reading is `/proc/meminfo`'s and the cgroups', Linux's, or
/// macOS's own.
#[cfg(not(any(target_os = "linux", target_os = "android", target_os = "macos")))]
pub fn available() -> Result<Available, String> {
    Err("host memory isn't read on this platform; state budget_host".to_string())
}

/// What `/proc/meminfo`'s text and the cgroups under `root` leave the
/// process whose `/proc/self/cgroup` reads `own`, each group's files read
/// through `read` (an absent file is a group that states nothing).
///
/// # Errors
///
/// Names the reading that could not be taken.
#[cfg(any(target_os = "linux", target_os = "android"))]
pub fn available_of(
    meminfo: &str,
    own: Option<&str>,
    root: &Path,
    read: impl Fn(&Path) -> std::io::Result<String>,
) -> Result<Available, String> {
    let host =
        mem_available(meminfo).ok_or_else(|| "/proc/meminfo states no MemAvailable".to_string())?;
    let cgroup = cgroup_room(own, root, read)?;
    Ok(Available {
        host,
        cgroup: cgroup.map(|(room, _)| room),
        binding: cgroup.map(|(_, binding)| binding),
    })
}

/// `MemAvailable` in bytes, from `/proc/meminfo`'s text.
#[cfg(any(target_os = "linux", target_os = "android"))]
fn mem_available(meminfo: &str) -> Option<u64> {
    meminfo.lines().find_map(|line| {
        let rest = line.strip_prefix("MemAvailable:")?;
        let kib: u64 = rest.trim().strip_suffix("kB")?.trim().parse().ok()?;
        kib.checked_mul(1024)
    })
}

/// How a cgroup hierarchy names a group's memory: its limits, its charge,
/// and the file pages its `memory.stat` counts ([`Binding::reclaimable`]).
#[cfg(any(target_os = "linux", target_os = "android"))]
struct Hierarchy {
    /// Where the hierarchy is mounted, under the cgroup root.
    mount: &'static str,
    /// The files stating a limit, the tightest binding.
    limits: &'static [&'static str],
    charge: &'static str,
    inactive: &'static str,
    active: &'static str,
    /// The file pages not given back at once: mapped, dirty, writeback.
    held: [&'static str; 3],
}

/// cgroup v2: `memory.max`, where its charges fail, or below it
/// `memory.high`, where the kernel throttles and reclaims the group hard;
/// either reads `max` where unset.
#[cfg(any(target_os = "linux", target_os = "android"))]
const V2: Hierarchy = Hierarchy {
    mount: "",
    limits: &["memory.max", "memory.high"],
    charge: "memory.current",
    inactive: "inactive_file ",
    active: "active_file ",
    held: ["file_mapped ", "file_dirty ", "file_writeback "],
};

/// cgroup v1's memory controller (a container under Docker's cgroupfs
/// driver): `memory.limit_in_bytes`, unset at the page counter's ceiling.
#[cfg(any(target_os = "linux", target_os = "android"))]
const V1: Hierarchy = Hierarchy {
    mount: "memory",
    limits: &["memory.limit_in_bytes"],
    charge: "memory.usage_in_bytes",
    inactive: "total_inactive_file ",
    active: "total_active_file ",
    held: ["total_mapped_file ", "total_dirty ", "total_writeback "],
};

/// A v1 limit at or past this many bytes is the page counter's ceiling: no
/// limit set.
#[cfg(any(target_os = "linux", target_os = "android"))]
const V1_UNLIMITED: u64 = 1 << 62;

/// The least any capped cgroup ancestor leaves, walking from the group
/// `own` names up to its hierarchy's root under `root`: the v2 group
/// (`0::<path>`) and the v1 memory controller's (`<n>:memory:<path>`), each
/// where the process has one. A v1 path names the group as the host mounts
/// it; inside a container the mount's root is the container's own group,
/// so the walk reads the first group up the path that is there.
#[cfg(any(target_os = "linux", target_os = "android"))]
fn cgroup_room(
    own: Option<&str>,
    root: &Path,
    read: impl Fn(&Path) -> std::io::Result<String>,
) -> Result<Option<(u64, Binding)>, String> {
    let Some(own) = own else {
        return Ok(None);
    };
    let (v2, v1) = groups(own);
    let mut least: Option<(u64, Binding)> = None;
    for (hierarchy, path) in [(&V2, v2), (&V1, v1)] {
        let Some(path) = path else {
            continue;
        };
        let base = root.join(hierarchy.mount);
        let mut dir: PathBuf = base.join(path.trim().trim_start_matches('/'));
        loop {
            if let Some(group) = group_room(hierarchy, &dir, &read)?
                && least.is_none_or(|(room, _)| group.0 < room)
            {
                least = Some(group);
            }
            if dir.as_path() == base || !dir.starts_with(&base) || !dir.pop() {
                break;
            }
        }
    }
    Ok(least)
}

/// The process's cgroups as its `/proc/self/cgroup` (`own`) names them:
/// its v2 group's path (`0::<path>`) and its v1 memory controller's
/// (`<n>:memory:<path>`), each where it has one.
#[cfg(any(target_os = "linux", target_os = "android"))]
#[must_use]
pub fn groups(own: &str) -> (Option<&str>, Option<&str>) {
    let v2 = own.lines().find_map(|l| l.strip_prefix("0::"));
    let v1 = own.lines().find_map(|l| {
        let mut fields = l.splitn(3, ':');
        let (_, controllers, path) = (fields.next()?, fields.next()?, fields.next()?);
        controllers
            .split(',')
            .any(|c| c == "memory")
            .then_some(path)
    });
    (v2, v1)
}

/// What the memory cgroup a process runs in has counted: its OOM kills, its
/// limit and its peak charge, each where it states one.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Counted {
    pub oom_kills: Option<u64>,
    pub limit: Option<u64>,
    pub peak: Option<u64>,
}

/// What this process's memory cgroup has counted now ([`counted_of`]).
#[must_use]
pub fn counted() -> Counted {
    #[cfg(any(target_os = "linux", target_os = "android"))]
    {
        let own = std::fs::read_to_string("/proc/self/cgroup").unwrap_or_default();
        counted_of(&own, Path::new(CGROUP_ROOT), |path| {
            std::fs::read_to_string(path).ok()
        })
    }
    #[cfg(not(any(target_os = "linux", target_os = "android")))]
    Counted::default()
}

/// What the memory cgroup of the process whose `/proc/self/cgroup` reads
/// `own` has counted, its files read through `read` under `root`: the v2
/// group's `memory.events` (`oom_kill`), `memory.max` and `memory.peak`,
/// else the v1 memory controller's `memory.oom_control` (`oom_kill`),
/// `memory.limit_in_bytes` and `memory.max_usage_in_bytes`, each read in the
/// nearest group up its path that states it.
#[cfg(any(target_os = "linux", target_os = "android"))]
pub fn counted_of(own: &str, root: &Path, read: impl Fn(&Path) -> Option<String>) -> Counted {
    let (v2, v1) = groups(own);
    // the nearest group up `path` under `base` stating `file`
    let nearest = |base: &Path, path: &str, file: &str| {
        let mut dir = base.join(path.trim().trim_start_matches('/'));
        loop {
            if let Some(text) = read(&dir.join(file)) {
                return Some(text);
            }
            if dir.as_path() == base || !dir.starts_with(base) || !dir.pop() {
                return None;
            }
        }
    };
    let oom_kills = |text: String| {
        text.lines()
            .find_map(|l| l.strip_prefix("oom_kill ")?.trim().parse::<u64>().ok())
    };
    let bytes = |text: String| text.trim().parse::<u64>().ok();
    if let Some(path) = v2
        && let Some(events) = nearest(root, path, "memory.events")
    {
        return Counted {
            oom_kills: oom_kills(events),
            limit: nearest(root, path, "memory.max").and_then(bytes),
            peak: nearest(root, path, "memory.peak").and_then(bytes),
        };
    }
    let Some(path) = v1 else {
        return Counted::default();
    };
    let base = root.join(V1.mount);
    Counted {
        oom_kills: nearest(&base, path, "memory.oom_control").and_then(oom_kills),
        limit: nearest(&base, path, "memory.limit_in_bytes")
            .and_then(bytes)
            .filter(|&limit| limit < V1_UNLIMITED),
        peak: nearest(&base, path, "memory.max_usage_in_bytes").and_then(bytes),
    }
}

/// What the group at `dir` leaves, and the group as read: `None` where it
/// states no limit.
#[cfg(any(target_os = "linux", target_os = "android"))]
fn group_room(
    hierarchy: &Hierarchy,
    dir: &Path,
    read: &impl Fn(&Path) -> std::io::Result<String>,
) -> Result<Option<(u64, Binding)>, String> {
    let file = |name: &str| {
        let path = dir.join(name);
        match read(&path) {
            Ok(text) => Ok(Some(text)),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(format!("{}: {e}", path.display())),
        }
    };
    let number = |name: &str, text: &str| {
        text.parse::<u64>().map_err(|_| {
            format!(
                "{} reads `{text}`, not a number of bytes",
                dir.join(name).display()
            )
        })
    };
    let mut max: Option<u64> = None;
    for &name in hierarchy.limits {
        if let Some(text) = file(name)?
            && text.trim() != "max"
        {
            let limit = number(name, text.trim())?;
            if limit < V1_UNLIMITED {
                max = Some(max.map_or(limit, |max| max.min(limit)));
            }
        }
    }
    let Some(max) = max else {
        return Ok(None);
    };
    let current = file(hierarchy.charge)?.ok_or_else(|| {
        format!(
            "{} states a memory limit and no {}",
            dir.display(),
            hierarchy.charge
        )
    })?;
    let current = number(hierarchy.charge, current.trim())?;
    // The charge counts the group's page cache, which the kernel reclaims
    // before any charge fails, active list or inactive: room, less what is
    // not given back at once ([`Binding::reclaimable`]). A group stating
    // no `memory.stat` reclaims nothing counted here.
    let stat = file("memory.stat")?.unwrap_or_default();
    let counted = |key: &str| {
        stat.lines()
            .find_map(|line| line.strip_prefix(key))
            .map(|n| number("memory.stat", n.trim()))
            .transpose()
            .map(Option::unwrap_or_default)
    };
    let mut held_file = 0u64;
    for key in hierarchy.held {
        held_file = held_file.saturating_add(counted(key)?);
    }
    let binding = Binding {
        v1: hierarchy.mount == V1.mount,
        limit: max,
        usage: current,
        active_file: counted(hierarchy.active)?,
        inactive_file: counted(hierarchy.inactive)?,
        held_file,
    };
    Ok(Some((
        max.saturating_sub(current.saturating_sub(binding.reclaimable())),
        binding,
    )))
}

#[cfg(all(test, any(target_os = "linux", target_os = "android")))]
mod tests {
    use super::*;
    use std::collections::HashMap;

    const GIB: u64 = 1 << 30;
    /// 100 GiB available.
    const MEMINFO: &str = "MemTotal:       172000000 kB\nMemAvailable:   104857600 kB\n";
    const HOST: u64 = 100 * GIB;
    const OWN: &str = "0::/user.slice/user-0.slice/session-1.scope\n";

    /// Reads fake files under `/cg`, absent ones `NotFound`.
    #[allow(clippy::type_complexity)]
    fn files(texts: &[(&str, String)]) -> Box<dyn Fn(&Path) -> std::io::Result<String>> {
        let texts: HashMap<PathBuf, String> = texts
            .iter()
            .map(|(path, text)| (PathBuf::from(path), text.clone()))
            .collect();
        Box::new(move |path| {
            texts
                .get(path)
                .cloned()
                .ok_or_else(|| std::io::ErrorKind::NotFound.into())
        })
    }

    fn read(own: Option<&str>, texts: &[(&str, String)]) -> Result<Available, String> {
        available_of(MEMINFO, own, Path::new("/cg"), files(texts))
    }

    #[test]
    fn no_cgroup_leaves_mem_available() {
        let none = read(None, &[]).unwrap();
        assert_eq!(
            none,
            Available {
                host: HOST,
                cgroup: None,
                binding: None,
            }
        );
        assert_eq!(none.bytes(), HOST);
        // A v1 memory group that states no limit caps nothing.
        let v1 = read(Some("4:memory:/docker/abc\n"), &[]).unwrap();
        assert_eq!(v1.bytes(), HOST);
        // A v2 group with no memory controller caps nothing.
        assert_eq!(read(Some(OWN), &[]).unwrap().cgroup, None);
    }

    #[test]
    fn a_cgroup_max_below_available_caps_it() {
        let texts = [
            ("/cg/user.slice/memory.max", format!("{}\n", 150 * GIB)),
            ("/cg/user.slice/memory.current", format!("{}\n", 90 * GIB)),
        ];
        let got = read(Some(OWN), &texts).unwrap();
        assert_eq!(got.cgroup, Some(60 * GIB));
        assert_eq!(got.bytes(), 60 * GIB);
        // A group over its cap leaves nothing.
        let over = [
            ("/cg/user.slice/memory.max", format!("{}", 10 * GIB)),
            ("/cg/user.slice/memory.current", format!("{}", 11 * GIB)),
        ];
        assert_eq!(read(Some(OWN), &over).unwrap().bytes(), 0);
    }

    /// A container under cgroup v1 (Docker's cgroupfs driver): the memory
    /// controller's mount is the container's own group, its path in
    /// `/proc/self/cgroup` the host's. Its limit caps the room, less its
    /// charge past its file cache (the hierarchical `total_` lines, not the
    /// group's own); one unset (the page counter's ceiling) caps nothing.
    #[test]
    fn a_cgroup_v1_memory_limit_caps_it() {
        let own = "3:memory:/docker/0481\n1:name=systemd:/docker/0481\n0::/docker/0481\n";
        let texts = [
            (
                "/cg/memory/memory.limit_in_bytes",
                format!("{}\n", 94 * GIB),
            ),
            (
                "/cg/memory/memory.usage_in_bytes",
                format!("{}\n", 50 * GIB),
            ),
            (
                "/cg/memory/memory.stat",
                format!(
                    "inactive_file {GIB}\ntotal_inactive_file {}\ntotal_active_file {}\n\
                     mapped_file {GIB}\ntotal_mapped_file {}\ntotal_dirty 0\n\
                     total_writeback 0\n",
                    6 * GIB,
                    40 * GIB,
                    2 * GIB
                ),
            ),
        ];
        let capped = read(Some(own), &texts).unwrap();
        // 94 GiB less 50 charged past 44 of file cache given back
        assert_eq!(capped.cgroup, Some(88 * GIB));
        // told, it names the limit and what uses it, the cache given back apart
        let told = capped.to_string();
        for named in [
            "90112 MiB available",
            "the host has 102400 MiB",
            "its memory cgroup (v1) caps the process at its 96256 MiB limit",
            "51200 MiB of it in use, 45056 MiB of that page cache the kernel gives back",
            "40960 MiB active and 6144 MiB inactive file cache, less 2048 MiB mapped",
        ] {
            assert!(told.contains(named), "{named}: {told}");
        }
        let unset = [
            (
                "/cg/memory/memory.limit_in_bytes",
                "9223372036854771712\n".to_string(),
            ),
            (
                "/cg/memory/memory.usage_in_bytes",
                format!("{}\n", 50 * GIB),
            ),
        ];
        assert_eq!(read(Some(own), &unset).unwrap().bytes(), HOST);
    }

    #[test]
    fn a_cgroup_s_oom_kills_are_read_v2_or_v1() {
        let files = |texts: &'static [(&'static str, &'static str)]| {
            move |path: &Path| {
                texts
                    .iter()
                    .find(|(p, _)| Path::new(p) == path)
                    .map(|(_, t)| (*t).to_string())
            }
        };
        let root = Path::new("/cg");
        let v2 = counted_of(
            "0::/a/b\n",
            root,
            files(&[
                ("/cg/a/b/memory.events", "low 0\nmax 3\noom 1\noom_kill 1\n"),
                ("/cg/a/memory.max", "1073741824\n"),
                ("/cg/a/b/memory.peak", "1000\n"),
            ]),
        );
        assert_eq!(
            v2,
            Counted {
                oom_kills: Some(1),
                limit: Some(GIB),
                peak: Some(1000)
            }
        );
        // a container's v1 group: the mount's root is its own
        let v1 = counted_of(
            "3:memory:/docker/0481\n0::/docker/0481\n",
            root,
            files(&[
                (
                    "/cg/memory/memory.oom_control",
                    "oom_kill_disable 0\noom_kill 3\n",
                ),
                ("/cg/memory/memory.limit_in_bytes", "93999996928\n"),
                ("/cg/memory/memory.max_usage_in_bytes", "94000001024\n"),
            ]),
        );
        assert_eq!(v1.oom_kills, Some(3));
        assert_eq!(v1.limit, Some(93_999_996_928));
        assert_eq!(counted_of("", root, |_| None), Counted::default());
    }

    #[test]
    fn a_cgroups_memory_high_below_its_max_caps_it() {
        // where the kernel throttles the group, below where its charges fail
        let texts = [
            ("/cg/user.slice/memory.max", format!("{}\n", 150 * GIB)),
            ("/cg/user.slice/memory.high", format!("{}\n", 120 * GIB)),
            ("/cg/user.slice/memory.current", format!("{}\n", 90 * GIB)),
        ];
        assert_eq!(read(Some(OWN), &texts).unwrap().cgroup, Some(30 * GIB));
        // a high alone, its max unset
        let high = [
            ("/cg/user.slice/memory.max", "max\n".to_string()),
            ("/cg/user.slice/memory.high", format!("{}\n", 120 * GIB)),
            ("/cg/user.slice/memory.current", format!("{}\n", 90 * GIB)),
        ];
        assert_eq!(read(Some(OWN), &high).unwrap().cgroup, Some(30 * GIB));
    }

    #[test]
    fn a_cgroups_page_cache_is_room_active_or_inactive() {
        // 150 GiB capped, 115 GiB charged of which 96 GiB is file cache,
        // 60 GiB of it inactive: 131 GiB of room, not 35.
        let texts = [
            ("/cg/user.slice/memory.max", format!("{}\n", 150 * GIB)),
            ("/cg/user.slice/memory.current", format!("{}\n", 115 * GIB)),
            (
                "/cg/user.slice/memory.stat",
                format!(
                    "anon {}\nfile {}\ninactive_file {}\nactive_file {}\n",
                    19 * GIB,
                    96 * GIB,
                    60 * GIB,
                    36 * GIB
                ),
            ),
        ];
        assert_eq!(read(Some(OWN), &texts).unwrap().cgroup, Some(131 * GIB));
    }

    /// File pages mapped (a load's own weights among them), dirty or under
    /// writeback are not room; shmem and unevictable pages are on no file
    /// list, so they take nothing more away.
    #[test]
    fn mapped_dirty_and_writeback_pages_are_not_room() {
        let stat = |mapped: u64, dirty: u64, writeback: u64| {
            format!(
                "anon {}\nfile {}\nfile_mapped {}\nfile_dirty {}\nfile_writeback {}\n\
                 shmem {}\ninactive_file {}\nactive_file {}\nunevictable {}\n",
                10 * GIB,
                80 * GIB,
                mapped,
                dirty,
                writeback,
                3 * GIB,
                30 * GIB,
                47 * GIB,
                2 * GIB,
            )
        };
        let room = |stat: String| {
            let texts = [
                ("/cg/user.slice/memory.max", format!("{}\n", 100 * GIB)),
                ("/cg/user.slice/memory.current", format!("{}\n", 92 * GIB)),
                ("/cg/user.slice/memory.stat", stat),
            ];
            read(Some(OWN), &texts).unwrap().cgroup
        };
        // 77 GiB on the file lists, none held: 100 less 15
        assert_eq!(room(stat(0, 0, 0)), Some(85 * GIB));
        // 20 GiB of weights mapped, 4 dirty, 1 under writeback
        assert_eq!(room(stat(20 * GIB, 4 * GIB, GIB)), Some(60 * GIB));
        // more held than the lists hold leaves the charge whole
        assert_eq!(room(stat(90 * GIB, 0, 0)), Some(8 * GIB));
    }

    #[test]
    fn a_cgroup_leaving_more_than_available_leaves_available() {
        let texts = [
            ("/cg/user.slice/memory.max", format!("{}", 400 * GIB)),
            ("/cg/user.slice/memory.current", format!("{}", 10 * GIB)),
        ];
        assert_eq!(read(Some(OWN), &texts).unwrap().bytes(), HOST);
    }

    #[test]
    fn the_tightest_ancestor_binds_inner_or_outer() {
        let scope = "/cg/user.slice/user-0.slice/session-1.scope";
        let slice = "/cg/user.slice";
        let nested = |inner: u64, outer: u64| {
            [
                (format!("{scope}/memory.max"), format!("{}", inner + GIB)),
                (format!("{scope}/memory.current"), format!("{GIB}")),
                (
                    format!("{slice}/memory.max"),
                    format!("{}", outer + 5 * GIB),
                ),
                (format!("{slice}/memory.current"), format!("{}", 5 * GIB)),
            ]
        };
        fn texts(n: &[(String, String); 4]) -> Vec<(&str, String)> {
            n.iter().map(|(p, t)| (p.as_str(), t.clone())).collect()
        }
        // The inner (own) group is tighter.
        let inner = nested(20 * GIB, 60 * GIB);
        assert_eq!(read(Some(OWN), &texts(&inner)).unwrap().bytes(), 20 * GIB);
        // The outer (slice) group is tighter.
        let outer = nested(60 * GIB, 20 * GIB);
        assert_eq!(read(Some(OWN), &texts(&outer)).unwrap().bytes(), 20 * GIB);
    }

    #[test]
    fn max_means_no_limit() {
        let texts = [
            (
                "/cg/user.slice/user-0.slice/session-1.scope/memory.max",
                "max\n".to_string(),
            ),
            (
                "/cg/user.slice/user-0.slice/session-1.scope/memory.current",
                format!("{GIB}"),
            ),
            ("/cg/user.slice/memory.max", "max\n".to_string()),
            ("/cg/user.slice/memory.current", format!("{}", 2 * GIB)),
        ];
        let got = read(Some(OWN), &texts).unwrap();
        assert_eq!(got.cgroup, None);
        assert_eq!(got.bytes(), HOST);
        // An unlimited inner group under a capped outer one: the outer binds.
        let mut capped = texts.to_vec();
        capped[2].1 = format!("{}", 12 * GIB);
        assert_eq!(read(Some(OWN), &capped).unwrap().bytes(), 10 * GIB);
    }

    #[test]
    fn the_root_group_is_read_and_the_walk_stops_there() {
        let texts = [
            ("/cg/memory.max", format!("{}", 8 * GIB)),
            ("/cg/memory.current", format!("{}", 3 * GIB)),
            ("/memory.max", format!("{GIB}")),
            ("/memory.current", "0".to_string()),
        ];
        assert_eq!(read(Some("0::/\n"), &texts).unwrap().bytes(), 5 * GIB);
    }

    #[test]
    fn a_reading_that_cannot_be_taken_is_refused_by_name() {
        let err = available_of("MemTotal: 1 kB\n", None, Path::new("/cg"), files(&[])).unwrap_err();
        assert!(err.contains("MemAvailable"), "{err}");
        let err = read(
            Some(OWN),
            &[("/cg/user.slice/memory.max", "lots\n".to_string())],
        )
        .unwrap_err();
        assert!(err.contains("/cg/user.slice/memory.max"), "{err}");
        let err = read(
            Some(OWN),
            &[("/cg/user.slice/memory.max", format!("{GIB}"))],
        )
        .unwrap_err();
        assert!(err.contains("memory.current"), "{err}");
        let refused = |path: &Path| -> std::io::Result<String> {
            if path.ends_with("memory.max") {
                Err(std::io::ErrorKind::PermissionDenied.into())
            } else {
                Err(std::io::ErrorKind::NotFound.into())
            }
        };
        let err = available_of(MEMINFO, Some(OWN), Path::new("/cg"), refused).unwrap_err();
        assert!(err.contains("memory.max"), "{err}");
    }
}

#[cfg(all(test, target_os = "macos"))]
mod macos_tests {
    /// The reading is some of the host's memory, never more than it has.
    #[test]
    fn a_mac_s_available_memory_is_some_of_it() {
        let host = super::available().expect("the kernel answers").host;
        // SAFETY: `sysconf` reads constants of the system.
        #[allow(unsafe_code)]
        let total =
            unsafe { libc::sysconf(libc::_SC_PHYS_PAGES) * libc::sysconf(libc::_SC_PAGESIZE) };
        assert!(
            (1..=total.unsigned_abs()).contains(&host),
            "{host} of {total}"
        );
    }
}
