//! What a deployment's graph bodies took the last time it armed whole,
//! kept beside the kernel cache: a load that finds it holds that for its
//! bodies, not everything past one working set, and arms its lattice as
//! recorded, without the estimates a load that knows nothing prices by.
//!
//! The record is keyed on everything that shapes the bodies: the engine
//! build (its crate version and the binary's own size and time), the
//! deployment's checkpoint, the trace, the device profile and the budgets.
//! A key that differs in any part names another file, so a record never
//! reads across builds or deployments. The file is
//! `<cache_dir>/bodies/<key>`, text:
//!
//! ```text
//! pie-bodies 3
//! bytes <census bytes once every rung armed>
//! bodies <bodies armed>
//! captured <what device memory fell by across each composition's capture, summed>
//! ```

use std::path::{Path, PathBuf};

/// What the bodies took when every rung armed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Measured {
    /// The bodies' census.
    pub bytes: u64,
    pub bodies: u64,
    /// What device memory fell by across each composition's capture,
    /// summed (each clamped at zero): the bodies and what their captures
    /// keep beside them, never under the census.
    pub captured: u64,
}

impl Measured {
    /// What a load holds for its bodies: the recorded figure, exactly. It is
    /// a measurement of the same build and deployment, so no margin.
    #[must_use]
    pub fn hold(&self) -> u64 {
        self.captured
    }
}

/// What a load does with the record it read ([`judge`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Verdict {
    /// The record can be what the bodies took here: the load holds it.
    Hold(Measured),
    /// The record cannot be this device's: more than the card has, or than
    /// the load's ceiling allows. Taken while another process moved what
    /// the card had free across a capture, or written by a wrong build. It
    /// is removed and the load measures the bodies again.
    Discard(String),
    /// The record may be true, but the card has no such room now (another
    /// process holds part of it): this load measures, the record is kept.
    Ignore(String),
}

/// What a load whose `ceiling` (its allowance), card of `total` bytes and
/// `room` on it now (past what others hold) makes of `measured`.
#[must_use]
pub(crate) fn judge(measured: Measured, total: u64, ceiling: u64, room: u64) -> Verdict {
    let mib = |bytes: u64| bytes >> 20;
    let bound = total.min(ceiling);
    if measured.captured > bound {
        return Verdict::Discard(format!(
            "its bodies' captures took {} MiB, more than the {} MiB a load may hold on this \
             device (total {} MiB, ceiling {} MiB)",
            mib(measured.captured),
            mib(bound),
            mib(total),
            mib(ceiling),
        ));
    }
    if measured.captured > room {
        return Verdict::Ignore(format!(
            "its bodies' captures took {} MiB, more than the {} MiB of room the card has now",
            mib(measured.captured),
            mib(room),
        ));
    }
    Verdict::Hold(measured)
}

/// The record at `path`, [`judge`]d: a discarded one is removed (its line
/// says so by name), so neither this load's conclusion nor the next load
/// holds its figure.
pub(crate) fn read_judged(path: &Path, total: u64, ceiling: u64, room: u64) -> Option<Measured> {
    match judge(read(path)?, total, ceiling, room) {
        Verdict::Hold(measured) => Some(measured),
        Verdict::Discard(why) => {
            let removed = match std::fs::remove_file(path) {
                Ok(()) => "removed".to_string(),
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                    "a committed record, left in the build".to_string()
                }
                Err(e) => format!("not removed: {e}"),
            };
            tracing::warn!(
                "backend-cuda: the bodies' record {} is implausible and discarded ({removed}): \
                 {why}; this load measures them again",
                path.display(),
            );
            None
        }
        Verdict::Ignore(why) => {
            tracing::warn!(
                "backend-cuda: the bodies' record {} is not held by this load: {why}; this load \
                 measures them, the record is kept",
                path.display(),
            );
            None
        }
    }
}

const HEADER: &str = "pie-bodies 4";

/// The record's file for a deployment whose bodies `parts` shape, under
/// this build ([`build`]): what the bodies hold moves with the engine's code
/// as much as with its kernels', so the code they were built from keys it.
#[must_use]
pub(crate) fn path(cache_dir: &Path, parts: &str) -> PathBuf {
    let mut key = build().to_le_bytes().to_vec();
    key.extend_from_slice(parts.as_bytes());
    cache_dir
        .join("bodies")
        .join(format!("{:016x}", content_hash(&key)))
}

/// The code that shapes what the bodies hold, as this build was compiled
/// from it (`build.rs`: this crate's sources and its kernel crate's): a pie
/// version that changes none of it keeps every record.
fn build() -> u64 {
    u64::from_str_radix(env!("PIE_BODIES_BUILD"), 16).expect("build.rs writes 16 hex digits")
}

/// What names a checkpoint in a record's key: its artifact's own identity
/// (each object's and shard's digest, from its manifest, a few KB read),
/// so a copied or moved file keeps its records; a file with none is named
/// by its path and size.
pub(crate) fn checkpoint_identity(path: &Path) -> String {
    match checkpoint::file::zt::artifact_identity(path) {
        Ok(Some(identity)) => format!("zt:{:016x}", content_hash(&identity)),
        _ => format!(
            "{}:{:?}",
            path.display(),
            std::fs::metadata(path).map(|meta| meta.len()).ok()
        ),
    }
}

/// A fast 64-bit hash of `bytes`, a word at a time (a multiply and a
/// rotate a word), the length folded in: a key for files, not a defence.
fn content_hash(bytes: &[u8]) -> u64 {
    const K: u64 = 0x517c_c1b7_2722_0a95;
    let mut hash = bytes.len() as u64;
    let (words, rest) = bytes.as_chunks::<8>();
    for word in words {
        let word = u64::from_le_bytes(*word);
        hash = (hash.rotate_left(5) ^ word).wrapping_mul(K);
    }
    for &byte in rest {
        hash = (hash.rotate_left(5) ^ u64::from(byte)).wrapping_mul(K);
    }
    hash
}

/// What shapes a deployment's bodies, beside the engine build [`path`]
/// keys: the checkpoint, the trace, the profile, the pages, context and
/// slots, the stated kv, a test build's weight pin where it sets one
/// (serving's is always the cache's), and whether the load was told its
/// weights are held: a load whose routed banks are staged arms other bodies
/// than one whose banks are resident, and a load told its weights are held
/// (no host copy, armed at the residency) other bodies than one that
/// streams them, so neither holds the other's record. A load stating
/// neither keys as before, its records (and the committed ones) unmoved.
#[must_use]
pub(crate) fn bodies_shape(
    identity: &str,
    trace: &str,
    profile: &dyn std::fmt::Debug,
    (page_size, context, slots): (u32, u32, u32),
    kv_budget: &dyn std::fmt::Debug,
    pin: super::boot::WeightPin,
    weights_held: bool,
) -> String {
    let shape =
        format!("{identity}|{trace}|{profile:?}|{page_size}|{context}|{slots}|{kv_budget:?}");
    let shape = match pin {
        super::boot::WeightPin::Cached => shape,
        pin => format!("{shape}|{pin:?}"),
    };
    if weights_held {
        format!("{shape}|held")
    } else {
        shape
    }
}

/// The record at `path`, else the committed record of the same key
/// ([`COMMITTED`]: a measured profile's bodies, carried by the build); none
/// where neither is there and whole.
#[must_use]
pub(crate) fn read(path: &Path) -> Option<Measured> {
    std::fs::read_to_string(path)
        .ok()
        .and_then(|text| parse(&text))
        .or_else(|| committed(path))
}

/// The committed record keyed as `path` is (its file name), where the build
/// carries one.
fn committed(path: &Path) -> Option<Measured> {
    let name = path.file_name()?.to_str()?;
    let (_, text) = COMMITTED.iter().find(|(key, _)| *key == name)?;
    parse(text)
}

// The committed records (`profiles/bodies/<key>`), by key (`build.rs`).
include!(concat!(env!("OUT_DIR"), "/committed_bodies.rs"));

/// A record's text, read where it is whole and of this build.
fn parse(text: &str) -> Option<Measured> {
    let mut lines = text.lines();
    if lines.next()? != HEADER {
        return None;
    }
    let built = lines.next()?.strip_prefix("build ")?;
    if u64::from_str_radix(built.trim(), 16).ok()? != build() {
        return None;
    }
    let mut field =
        |name: &str| -> Option<u64> { lines.next()?.strip_prefix(name)?.trim().parse().ok() };
    let bytes = field("bytes ")?;
    let bodies = field("bodies ")?;
    let captured = field("captured ")?;
    (bodies > 0 && captured >= bytes).then_some(Measured {
        bytes,
        bodies,
        captured,
    })
}

/// Writes `measured` at `path`, through a file beside it so a reader never
/// sees half a record.
pub(crate) fn write(path: &Path, measured: Measured) -> std::io::Result<()> {
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir)?;
    }
    // One a process and thread: two writers of one record never share it.
    let partial = path.with_extension(format!(
        "{}.{:?}.partial",
        std::process::id(),
        std::thread::current().id()
    ));
    std::fs::write(
        &partial,
        format!(
            "{HEADER}\nbuild {:016x}\nbytes {}\nbodies {}\ncaptured {}\n",
            build(),
            measured.bytes,
            measured.bodies,
            measured.captured
        ),
    )?;
    std::fs::rename(partial, path)
}

/// What a load's arming ends with for the record at `path`: armed whole,
/// what the bodies took is written; short of whole (`armed` of `wanted`)
/// after holding a record's figure, the record under-held, and it is
/// dropped, so the next load measures them and records again. The
/// line to say, where there is one.
///
/// Armed whole, the record never shrinks: the key fixes the build and the
/// deployment, so the bound is what a cold process's captures cost, and a
/// load in a process that already holds what an earlier load of it built
/// (its modules, its graph resources), or a re-arm within one load, costs
/// less. The larger of the stored and the measured figure is kept, and a
/// measurement whose captures came to nothing, or to less than the bodies'
/// own census, measured nothing or something reused, and is not written.
/// A stored figure past the card's `total` is no measurement of this card,
/// and is not kept.
pub(crate) fn conclude(
    path: &Path,
    total: u64,
    held_from_record: bool,
    whole: bool,
    measured: Measured,
    armed: usize,
    wanted: usize,
) -> std::io::Result<Option<String>> {
    if whole {
        if measured.bodies == 0 || measured.captured == 0 || measured.captured < measured.bytes {
            return Ok(None);
        }
        let stored = read(path)
            .map(|stored| stored.captured)
            .filter(|&captured| captured <= total)
            .unwrap_or(0);
        write(
            path,
            Measured {
                captured: measured.captured.max(stored),
                ..measured
            },
        )?;
        return Ok(None);
    }
    if !held_from_record {
        return Ok(None);
    }
    match std::fs::remove_file(path) {
        Ok(()) => {}
        Err(why) if why.kind() == std::io::ErrorKind::NotFound => {}
        Err(why) => return Err(why),
    }
    Ok(Some(format!(
        "backend-cuda: the bodies' record under-held: {armed} of {wanted} compositions armed; \
         the record is dropped and the next load measures them again"
    )))
}

/// The records under `cache_dir` (`$PIE_HOME/cache`) this build made,
/// copied into `out`'s `bodies/` for a build to carry (`pie tune export
/// --engine cuda`): the names copied. A record another build made keys no
/// load of this one, and is left.
pub(crate) fn export(cache_dir: &Path, out: &Path) -> std::io::Result<Vec<String>> {
    let from = cache_dir.join("bodies");
    let to = out.join("bodies");
    let mut copied = Vec::new();
    let Ok(entries) = std::fs::read_dir(&from) else {
        return Ok(copied);
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let Some(name) = path
            .file_name()
            .and_then(|n| n.to_str())
            .map(str::to_string)
        else {
            continue;
        };
        if path.extension().is_some() {
            continue;
        }
        let Ok(text) = std::fs::read_to_string(&path) else {
            continue;
        };
        if parse(&text).is_none() {
            continue;
        }
        std::fs::create_dir_all(&to)?;
        std::fs::write(to.join(&name), text)?;
        copied.push(name);
    }
    copied.sort();
    Ok(copied)
}

#[cfg(test)]
mod tests {
    use super::{Measured, Verdict, bodies_shape, conclude, judge, path, read, read_judged, write};
    use crate::serve::boot::WeightPin;

    #[test]
    fn loads_differing_only_by_the_weight_pin_key_their_own_records() {
        let dir = std::env::temp_dir().join(format!("pie-bodies-pin-{}", std::process::id()));
        let at = |pin| {
            let shape = bodies_shape(
                "zt:1",
                "trace",
                &"profile",
                (16, 4096, 8),
                &None::<u32>,
                pin,
                false,
            );
            path(&dir, &shape)
        };
        let resident = at(WeightPin::Cached);
        let staged = at(WeightPin::UntabledExperts);
        assert_ne!(resident, staged, "the pin is in the key");
        // The resident load armed whole and recorded; the staged one finds
        // no record of its own, so it holds the ceiling and measures.
        let measured = Measured {
            bytes: 404 << 20,
            bodies: 161,
            captured: 500 << 20,
        };
        write(&resident, measured).expect("the record is written");
        assert_eq!(
            read(&staged),
            None,
            "the staged load reads no resident record"
        );
        assert_eq!(read(&resident), Some(measured));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A load told its weights are held (no host copy, armed at the
    /// residency) and one that streams them, alike in all else, key records
    /// of their own: golden_experts' told-held load held the streaming
    /// load's figure and armed 23 of 25 compositions.
    #[test]
    fn loads_differing_only_by_weights_held_key_their_own_records() {
        let dir = std::env::temp_dir().join(format!("pie-bodies-held-{}", std::process::id()));
        let at = |held| {
            let shape = bodies_shape(
                "zt:1",
                "trace",
                &"profile",
                (16, 4096, 8),
                &None::<u32>,
                WeightPin::Cached,
                held,
            );
            path(&dir, &shape)
        };
        let streaming = at(false);
        let held = at(true);
        assert_ne!(streaming, held, "weights_held is in the key");
        let measured = Measured {
            bytes: 404 << 20,
            bodies: 161,
            captured: 500 << 20,
        };
        write(&streaming, measured).expect("the record is written");
        assert_eq!(
            read(&held),
            None,
            "the held load reads no streaming load's record"
        );
        assert_eq!(read(&streaming), Some(measured));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A record measured while another process used the card claimed 54.8
    /// GB of graph bodies on a 46 GB L40S, and every later load held that
    /// figure and refused for want of room. A record past the card's total
    /// is discarded by name and removed: the load holds no record, so it
    /// measures, and its conclusion does not keep the poisoned figure.
    #[test]
    fn a_record_past_the_cards_total_is_discarded_and_measured_again() {
        const GIB: u64 = 1 << 30;
        let dir = std::env::temp_dir().join(format!("pie-bodies-poison-{}", std::process::id()));
        let record = path(&dir, "zt:1|trace|poisoned");
        let poisoned = Measured {
            bytes: 6_362_759_168,
            bodies: 200,
            captured: 54_825_844_736,
        };
        write(&record, poisoned).expect("the record is written");
        assert_eq!(read(&record), Some(poisoned), "the record parses whole");
        let (total, ceiling, room) = (46 * GIB, 45 * GIB, 44 * GIB);
        assert!(matches!(
            judge(poisoned, total, ceiling, room),
            Verdict::Discard(_)
        ));
        assert_eq!(
            read_judged(&record, total, ceiling, room),
            None,
            "the load holds no poisoned figure: it measures"
        );
        assert!(!record.exists(), "the poisoned record is removed");
        // The load measured 600 MiB armed whole: that is what is recorded,
        // not the poisoned figure, even were it written back meanwhile.
        write(&record, poisoned).expect("the record is written again");
        let measured = Measured {
            bytes: 500 << 20,
            bodies: 200,
            captured: 600 << 20,
        };
        conclude(&record, total, false, true, measured, 200, 200).expect("concluded");
        assert_eq!(read(&record), Some(measured));
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// A record past the load's ceiling is discarded like one past the
    /// card; one that fits the card but not the room it has now (another
    /// process holds part of it) is only not held, and is kept; a plausible
    /// one is held.
    #[test]
    fn a_record_is_judged_against_the_ceiling_and_the_room() {
        const GIB: u64 = 1 << 30;
        let at = |captured| Measured {
            bytes: captured / 2,
            bodies: 100,
            captured,
        };
        let (total, ceiling, room) = (46 * GIB, 20 * GIB, 10 * GIB);
        assert!(matches!(
            judge(at(30 * GIB), total, ceiling, room),
            Verdict::Discard(_)
        ));
        assert!(matches!(
            judge(at(15 * GIB), total, ceiling, room),
            Verdict::Ignore(_)
        ));
        assert_eq!(
            judge(at(2 * GIB), total, ceiling, room),
            Verdict::Hold(at(2 * GIB))
        );
        let dir = std::env::temp_dir().join(format!("pie-bodies-room-{}", std::process::id()));
        let record = path(&dir, "zt:1|trace|room");
        write(&record, at(15 * GIB)).expect("the record is written");
        assert_eq!(read_judged(&record, total, ceiling, room), None);
        assert!(record.exists(), "a record past the room alone is kept");
        let _ = std::fs::remove_dir_all(&dir);
    }
}
