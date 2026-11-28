//! Host RAM, process-tree RSS, and Linux cgroup v2 memory pressure reader.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

use fabric::node::HostMemorySnapshot;

/// Reads `/proc/meminfo` (`MemTotal`, `MemAvailable`), Linux cgroup v2
/// (`memory.current`, `memory.max`, PSI `memory.pressure`), and sums RSS of
/// `tracked_pids` (including their descendant processes).
pub fn read_host_memory(tracked_pids: &[u32]) -> HostMemorySnapshot {
    let (total_bytes, available_bytes) = read_meminfo().unwrap_or((0, 0));
    let pie_rss_bytes = read_process_tree_rss_bytes(tracked_pids);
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

fn read_meminfo() -> Option<(u64, u64)> {
    let content = std::fs::read_to_string("/proc/meminfo").ok()?;
    parse_meminfo(&content)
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

/// Reads `VmRSS` in bytes for a single Linux PID from `/proc/<pid>/status`.
pub fn read_pid_rss_bytes(pid: u32) -> u64 {
    let Ok(status) = std::fs::read_to_string(format!("/proc/{pid}/status")) else {
        return 0;
    };
    parse_status_vm_rss(&status).unwrap_or(0)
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

/// Sums `VmRSS` across `root_pids` and all their live descendant processes.
pub fn read_process_tree_rss_bytes(root_pids: &[u32]) -> u64 {
    if root_pids.is_empty() {
        return 0;
    }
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

    let mut visited = HashSet::new();
    let mut stack: Vec<u32> = root_pids.to_vec();
    let mut total = 0u64;
    while let Some(pid) = stack.pop() {
        if !visited.insert(pid) {
            continue;
        }
        total = total.saturating_add(rss_of.get(&pid).copied().unwrap_or(0));
        if let Some(kids) = children_of.get(&pid) {
            stack.extend(kids.iter().copied());
        }
    }
    total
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
