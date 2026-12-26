//! TEMP: every op a dry load's kernels refuse.
use std::collections::BTreeMap;
use std::sync::Mutex;
pub static ON: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
pub static ROOM: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
pub static SEEN: Mutex<BTreeMap<(String, String), usize>> = Mutex::new(BTreeMap::new());
pub fn note(
    op: &dyn std::fmt::Debug,
    done: Result<(), poem_exec::KernelError>,
) -> Result<(), poem_exec::KernelError> {
    match done {
        Err(why) if ON.load(std::sync::atomic::Ordering::Relaxed) => {
            *SEEN
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .entry((format!("{op:?}"), format!("{why}")))
                .or_default() += 1;
            Ok(())
        }
        done => done,
    }
}

/// The harness fire under way.
pub static FIRE: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(u32::MAX);
