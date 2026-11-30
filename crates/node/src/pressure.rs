//! Host RAM, process-tree footprint/RSS, and OS memory pressure reader.
//!
//! - Linux: `/proc/meminfo`, `/proc/<pid>/status` (`VmRSS`), and cgroup v2
//!   (`memory.current`, `memory.max`, PSI `memory.pressure`).
//! - macOS: `sysctlbyname("hw.memsize")` + `kern.memorystatus_level`, and
//!   `proc_listallpids` + `proc_pidinfo(PROC_PIDTBSDINFO)` +
//!   `proc_pid_rusage(RUSAGE_INFO_V2)` summing `ri_phys_footprint` (CPU + GPU
//!   unified memory) across tracked PIDs and all their descendants.
//! - Windows: `GlobalMemoryStatusEx`, a Toolhelp32 process snapshot for the
//!   parent/child graph, and `K32GetProcessMemoryInfo` working sets.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

use fabric::supervisor::HostMemorySnapshot;

/// Reads `/proc/meminfo` (`MemTotal`, `MemAvailable`), Linux cgroup v2
/// (`memory.current`, `memory.max`, PSI `memory.pressure`), and sums RSS of
/// `tracked_pids` (including their descendant processes).
pub fn read_host_memory(tracked_pids: &[u32]) -> HostMemorySnapshot {
    let snap = ProcessTreeSnapshot::capture();
    read_host_memory_with_snapshot(tracked_pids, &snap)
}

/// Same as [`read_host_memory`] but reuses an already-captured
/// [`ProcessTreeSnapshot`] so callers (e.g. `NodeSupervisor::ps`) scan `/proc`
/// or `proc_listallpids` only once per request.
pub fn read_host_memory_with_snapshot(
    tracked_pids: &[u32],
    snap: &ProcessTreeSnapshot,
) -> HostMemorySnapshot {
    let (total_bytes, available_bytes) = read_meminfo().unwrap_or((0, 0));
    let pie_rss_bytes = snap.tree_rss_bytes(tracked_pids);
    let cgroup = read_cgroup_v2_memory();
    HostMemorySnapshot {
        total_bytes,
        available_bytes,
        pie_rss_bytes,
        cgroup_current_bytes: cgroup.current_bytes,
        cgroup_max_bytes: cgroup.max_bytes,
        psi_some_avg10: cgroup.psi_some_avg10,
        psi_full_avg10: cgroup.psi_full_avg10,
    }
}

#[derive(Debug, Default, Clone, Copy, PartialEq)]
pub struct CgroupMemoryStats {
    pub current_bytes: Option<u64>,
    pub max_bytes: Option<u64>,
    pub psi_some_avg10: f32,
    pub psi_full_avg10: f32,
}

#[cfg(not(any(target_os = "macos", windows)))]
fn read_meminfo() -> Option<(u64, u64)> {
    let content = std::fs::read_to_string("/proc/meminfo").ok()?;
    parse_meminfo(&content)
}

#[cfg(windows)]
#[allow(unsafe_code)]
fn read_meminfo() -> Option<(u64, u64)> {
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    // SAFETY: `MEMORYSTATUSEX` is a plain C struct; all-zero is a valid value.
    let mut status: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    status.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
    // SAFETY: `status` is writable and its `dwLength` is set, as the call requires.
    if unsafe { GlobalMemoryStatusEx(&raw mut status) } == 0 || status.ullTotalPhys == 0 {
        return None;
    }
    Some((status.ullTotalPhys, status.ullAvailPhys))
}

#[cfg(target_os = "macos")]
#[allow(unsafe_code)]
fn read_meminfo() -> Option<(u64, u64)> {
    let mut total: u64 = 0;
    let mut size = std::mem::size_of::<u64>();
    // SAFETY: `sysctlbyname("hw.memsize")` writes a single u64 into `total`.
    let rc = unsafe {
        libc::sysctlbyname(
            c"hw.memsize".as_ptr(),
            (&raw mut total).cast(),
            &raw mut size,
            std::ptr::null_mut(),
            0,
        )
    };
    if rc != 0 || size != std::mem::size_of::<u64>() || total == 0 {
        return None;
    }
    let mut level: u32 = 0;
    let mut level_size = std::mem::size_of::<u32>();
    // SAFETY: `sysctlbyname("kern.memorystatus_level")` writes a u32 percentage (0..=100).
    let lrc = unsafe {
        libc::sysctlbyname(
            c"kern.memorystatus_level".as_ptr(),
            (&raw mut level).cast(),
            &raw mut level_size,
            std::ptr::null_mut(),
            0,
        )
    };
    let avail = if lrc == 0 && level_size == std::mem::size_of::<u32>() {
        let pct = u64::from(level.min(100));
        total.saturating_mul(pct) / 100
    } else {
        0
    };
    Some((total, avail))
}

/// Parses Linux `/proc/meminfo` for `(MemTotal, MemAvailable)` in bytes.
pub fn parse_meminfo(content: &str) -> Option<(u64, u64)> {
    let mut total_kib = None;
    let mut avail_kib = None;
    for line in content.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            total_kib = rest.split_whitespace().next()?.parse::<u64>().ok();
        } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
            avail_kib = rest.split_whitespace().next()?.parse::<u64>().ok();
        }
    }
    Some((total_kib? * 1024, avail_kib.unwrap_or(0) * 1024))
}

fn resolve_cgroup_v2_dir() -> Option<PathBuf> {
    let root = Path::new("/sys/fs/cgroup");
    if !root.exists() {
        return None;
    }
    if let Ok(proc_cg) = std::fs::read_to_string("/proc/self/cgroup") {
        for line in proc_cg.lines() {
            if let Some(rel) = line.strip_prefix("0::") {
                let rel = rel.trim_start_matches('/');
                let candidate = if rel.is_empty() {
                    root.to_path_buf()
                } else {
                    root.join(rel)
                };
                if candidate.join("memory.current").exists()
                    || candidate.join("memory.pressure").exists()
                {
                    return Some(candidate);
                }
            }
        }
    }
    Some(root.to_path_buf())
}

/// Reads cgroup v2 `memory.current`, `memory.max`, and PSI `memory.pressure`.
pub fn read_cgroup_v2_memory() -> CgroupMemoryStats {
    let Some(dir) = resolve_cgroup_v2_dir() else {
        return CgroupMemoryStats::default();
    };
    read_cgroup_v2_from_dir(&dir)
}

/// Reads cgroup v2 memory stats from an explicit cgroup directory (testable).
pub fn read_cgroup_v2_from_dir(dir: &Path) -> CgroupMemoryStats {
    let current_bytes = std::fs::read_to_string(dir.join("memory.current"))
        .ok()
        .and_then(|s| s.trim().parse::<u64>().ok());
    let max_bytes = std::fs::read_to_string(dir.join("memory.max"))
        .ok()
        .and_then(|s| parse_cgroup_max(&s));
    let (psi_some_avg10, psi_full_avg10) = std::fs::read_to_string(dir.join("memory.pressure"))
        .ok()
        .map(|s| parse_psi_pressure(&s))
        .unwrap_or((0.0, 0.0));
    CgroupMemoryStats {
        current_bytes,
        max_bytes,
        psi_some_avg10,
        psi_full_avg10,
    }
}

/// Parses cgroup v2 `memory.max` (`"max"` -> `None`, integer -> `Some(bytes)`).
pub fn parse_cgroup_max(raw: &str) -> Option<u64> {
    let trimmed = raw.trim();
    if trimmed.eq_ignore_ascii_case("max") || trimmed.is_empty() {
        return None;
    }
    trimmed.parse::<u64>().ok()
}

/// Parses Linux PSI `memory.pressure` lines into `(some_avg10, full_avg10)`.
///
/// Format:
/// ```text
/// some avg10=1.25 avg60=0.50 avg300=0.10 total=123456
/// full avg10=0.40 avg60=0.10 avg300=0.00 total=45678
/// ```
pub fn parse_psi_pressure(content: &str) -> (f32, f32) {
    let mut some = 0.0f32;
    let mut full = 0.0f32;
    for line in content.lines() {
        let mut parts = line.split_whitespace();
        let kind = match parts.next() {
            Some(k) => k,
            None => continue,
        };
        let avg10 = parts
            .find_map(|tok| tok.strip_prefix("avg10="))
            .and_then(|v| v.parse::<f32>().ok())
            .unwrap_or(0.0);
        match kind {
            "some" => some = avg10,
            "full" => full = avg10,
            _ => {}
        }
    }
    (some, full)
}

/// Reads physical memory footprint in bytes for a single PID:
/// - macOS: `proc_pid_rusage(RUSAGE_INFO_V2)` `ri_phys_footprint` (unified CPU+GPU).
/// - Linux: `/proc/<pid>/status` `VmRSS`.
/// - Windows: the working set (`K32GetProcessMemoryInfo`).
#[cfg(not(any(target_os = "macos", windows)))]
pub fn read_pid_rss_bytes(pid: u32) -> u64 {
    let Ok(status) = std::fs::read_to_string(format!("/proc/{pid}/status")) else {
        return 0;
    };
    parse_status_vm_rss(&status).unwrap_or(0)
}

#[cfg(target_os = "macos")]
#[allow(unsafe_code)]
pub fn read_pid_rss_bytes(pid: u32) -> u64 {
    // SAFETY: `rusage_info_v2` is a plain C struct populated by `proc_pid_rusage`.
    let mut info: libc::rusage_info_v2 = unsafe { std::mem::zeroed() };
    // SAFETY: `info` is a valid writable `rusage_info_v2` matching `RUSAGE_INFO_V2`.
    let rc = unsafe {
        libc::proc_pid_rusage(
            pid as libc::c_int,
            libc::RUSAGE_INFO_V2,
            (&raw mut info).cast(),
        )
    };
    if rc == 0 {
        info.ri_phys_footprint
    } else {
        0
    }
}

#[cfg(windows)]
#[allow(unsafe_code)]
pub fn read_pid_rss_bytes(pid: u32) -> u64 {
    use windows_sys::Win32::Foundation::CloseHandle;
    use windows_sys::Win32::System::ProcessStatus::{
        K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS,
    };
    use windows_sys::Win32::System::Threading::{OpenProcess, PROCESS_QUERY_LIMITED_INFORMATION};
    // SAFETY: opening by PID has no preconditions; a null handle is a refusal.
    let process = unsafe { OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid) };
    if process.is_null() {
        return 0;
    }
    // SAFETY: `PROCESS_MEMORY_COUNTERS` is a plain C struct; all-zero is valid.
    let mut counters: PROCESS_MEMORY_COUNTERS = unsafe { std::mem::zeroed() };
    let size = std::mem::size_of::<PROCESS_MEMORY_COUNTERS>() as u32;
    // SAFETY: `process` is a live handle with query rights and `counters` is
    // writable for `size` bytes.
    let ok = unsafe { K32GetProcessMemoryInfo(process, &raw mut counters, size) };
    // SAFETY: `process` was opened above and is closed once.
    unsafe { CloseHandle(process) };
    if ok == 0 {
        0
    } else {
        counters.WorkingSetSize as u64
    }
}

/// Parses `VmRSS:` in bytes from `/proc/<pid>/status`.
pub fn parse_status_vm_rss(status: &str) -> Option<u64> {
    for line in status.lines() {
        if let Some(rest) = line.strip_prefix("VmRSS:") {
            let kib = rest.split_whitespace().next()?.parse::<u64>().ok()?;
            return Some(kib * 1024);
        }
    }
    None
}

/// Point-in-time snapshot of the host's process parent/child graph (and on Linux,
/// per-PID `VmRSS`), captured once per `ps` call to avoid `1 + N` `/proc` walks.
#[derive(Debug, Default)]
pub struct ProcessTreeSnapshot {
    children_of: HashMap<u32, Vec<u32>>,
    #[cfg(not(target_os = "macos"))]
    rss_of: HashMap<u32, u64>,
}

impl ProcessTreeSnapshot {
    /// Captures the current host process tree once.
    #[cfg(windows)]
    #[allow(unsafe_code)]
    pub fn capture() -> Self {
        use windows_sys::Win32::Foundation::{CloseHandle, INVALID_HANDLE_VALUE};
        use windows_sys::Win32::System::Diagnostics::ToolHelp::{
            CreateToolhelp32Snapshot, PROCESSENTRY32W, Process32FirstW, Process32NextW,
            TH32CS_SNAPPROCESS,
        };
        let mut children_of: HashMap<u32, Vec<u32>> = HashMap::new();
        let mut rss_of: HashMap<u32, u64> = HashMap::new();
        // SAFETY: a process snapshot has no preconditions; failure is
        // `INVALID_HANDLE_VALUE`.
        let snapshot = unsafe { CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0) };
        if snapshot != INVALID_HANDLE_VALUE {
            // SAFETY: `PROCESSENTRY32W` is a plain C struct; all-zero is valid.
            let mut entry: PROCESSENTRY32W = unsafe { std::mem::zeroed() };
            entry.dwSize = std::mem::size_of::<PROCESSENTRY32W>() as u32;
            // SAFETY: `snapshot` is live and `entry` is writable with `dwSize` set.
            let mut more = unsafe { Process32FirstW(snapshot, &raw mut entry) } != 0;
            while more {
                let pid = entry.th32ProcessID;
                if pid != 0 {
                    children_of
                        .entry(entry.th32ParentProcessID)
                        .or_default()
                        .push(pid);
                    rss_of.insert(pid, read_pid_rss_bytes(pid));
                }
                // SAFETY: as for `Process32FirstW`.
                more = unsafe { Process32NextW(snapshot, &raw mut entry) } != 0;
            }
            // SAFETY: `snapshot` was opened above and is closed once.
            unsafe { CloseHandle(snapshot) };
        }
        Self {
            children_of,
            rss_of,
        }
    }

    /// Captures the current host process tree once.
    #[cfg(not(any(target_os = "macos", windows)))]
    pub fn capture() -> Self {
        let mut children_of: HashMap<u32, Vec<u32>> = HashMap::new();
        let mut rss_of: HashMap<u32, u64> = HashMap::new();
        if let Ok(entries) = std::fs::read_dir("/proc") {
            for entry in entries.flatten() {
                let Some(pid) = entry
                    .file_name()
                    .to_str()
                    .and_then(|s| s.parse::<u32>().ok())
                else {
                    continue;
                };
                let Ok(status) = std::fs::read_to_string(entry.path().join("status")) else {
                    continue;
                };
                let mut ppid = None;
                let mut rss = 0u64;
                for line in status.lines() {
                    if let Some(rest) = line.strip_prefix("PPid:") {
                        ppid = rest.split_whitespace().next().and_then(|v| v.parse().ok());
                    } else if let Some(rest) = line.strip_prefix("VmRSS:") {
                        rss = rest
                            .split_whitespace()
                            .next()
                            .and_then(|v| v.parse::<u64>().ok())
                            .unwrap_or(0)
                            * 1024;
                    }
                }
                if let Some(parent) = ppid {
                    children_of.entry(parent).or_default().push(pid);
                }
                rss_of.insert(pid, rss);
            }
        }
        Self {
            children_of,
            rss_of,
        }
    }

    #[cfg(target_os = "macos")]
    #[allow(unsafe_code)]
    pub fn capture() -> Self {
        // SAFETY: `proc_listallpids(null, 0)` returns required buffer size in bytes.
        let needed = unsafe { libc::proc_listallpids(std::ptr::null_mut(), 0) };
        let cap = if needed > 0 {
            (needed as usize / std::mem::size_of::<libc::pid_t>()).saturating_add(256)
        } else {
            4096
        };
        let mut pids = vec![0 as libc::pid_t; cap];
        // SAFETY: `pids` has `cap * size_of::<pid_t>()` writable bytes.
        let written = unsafe {
            libc::proc_listallpids(
                pids.as_mut_ptr().cast(),
                (pids.len() * std::mem::size_of::<libc::pid_t>()) as libc::c_int,
            )
        };
        let count = if written > 0 {
            (written as usize).min(pids.len())
        } else {
            0
        };

        let mut children_of: HashMap<u32, Vec<u32>> = HashMap::new();
        for &raw_pid in &pids[..count] {
            if raw_pid <= 0 {
                continue;
            }
            // SAFETY: `proc_bsdinfo` is a plain C struct populated by `proc_pidinfo`.
            let mut bsd: libc::proc_bsdinfo = unsafe { std::mem::zeroed() };
            // SAFETY: `bsd` is a valid writable `proc_bsdinfo` of the declared byte size.
            let rc = unsafe {
                libc::proc_pidinfo(
                    raw_pid,
                    libc::PROC_PIDTBSDINFO,
                    0,
                    (&raw mut bsd).cast(),
                    std::mem::size_of::<libc::proc_bsdinfo>() as libc::c_int,
                )
            };
            if rc == std::mem::size_of::<libc::proc_bsdinfo>() as libc::c_int {
                children_of
                    .entry(bsd.pbi_ppid)
                    .or_default()
                    .push(raw_pid as u32);
            }
        }
        Self { children_of }
    }

    /// Sums resident/physical memory footprint across `root_pids` and all their
    /// live descendants using this snapshot.
    pub fn tree_rss_bytes(&self, root_pids: &[u32]) -> u64 {
        if root_pids.is_empty() {
            return 0;
        }
        let mut visited = HashSet::new();
        let mut stack: Vec<u32> = root_pids.to_vec();
        let mut total = 0u64;
        while let Some(pid) = stack.pop() {
            if !visited.insert(pid) {
                continue;
            }
            #[cfg(not(target_os = "macos"))]
            let bytes = self.rss_of.get(&pid).copied().unwrap_or(0);
            #[cfg(target_os = "macos")]
            let bytes = read_pid_rss_bytes(pid);
            total = total.saturating_add(bytes);
            if let Some(kids) = self.children_of.get(&pid) {
                stack.extend(kids.iter().copied());
            }
        }
        total
    }
}

/// Sums resident/physical memory footprint across `root_pids` and all their live
/// descendant processes (`ri_phys_footprint` on macOS, `VmRSS` on Linux).
pub fn read_process_tree_rss_bytes(root_pids: &[u32]) -> u64 {
    if root_pids.is_empty() {
        return 0;
    }
    ProcessTreeSnapshot::capture().tree_rss_bytes(root_pids)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_meminfo_cgroup_and_psi() {
        let meminfo = "MemTotal:       32768000 kB\nMemFree:        10000000 kB\nMemAvailable:   24000000 kB\n";
        assert_eq!(
            parse_meminfo(meminfo),
            Some((32_768_000 * 1024, 24_000_000 * 1024))
        );

        assert_eq!(parse_cgroup_max("max\n"), None);
        assert_eq!(parse_cgroup_max("8589934592\n"), Some(8_589_934_592));

        let psi = "some avg10=12.50 avg60=3.10 avg300=0.40 total=999\n\
                   full avg10=2.25 avg60=0.50 avg300=0.00 total=123\n";
        let (some, full) = parse_psi_pressure(psi);
        assert!((some - 12.50).abs() < 1e-4);
        assert!((full - 2.25).abs() < 1e-4);

        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("memory.current"), "1073741824\n").unwrap();
        std::fs::write(dir.path().join("memory.max"), "4294967296\n").unwrap();
        std::fs::write(dir.path().join("memory.pressure"), psi).unwrap();
        let cg = read_cgroup_v2_from_dir(dir.path());
        assert_eq!(cg.current_bytes, Some(1_073_741_824));
        assert_eq!(cg.max_bytes, Some(4_294_967_296));
        assert!((cg.psi_some_avg10 - 12.50).abs() < 1e-4);
        assert!((cg.psi_full_avg10 - 2.25).abs() < 1e-4);
    }

    #[test]
    fn reads_current_process_rss_nonzero() {
        let pid = std::process::id();
        let rss = read_pid_rss_bytes(pid);
        assert!(rss > 0, "expected non-zero RSS for current process");
        let tree = read_process_tree_rss_bytes(&[pid]);
        assert!(tree >= rss);
    }
}
