use std::path::PathBuf;
use std::sync::OnceLock;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Profile {
    #[default]
    Off,
    On,
    Shaped,
}

impl Profile {
    #[must_use]
    pub fn on(self) -> bool {
        !matches!(self, Profile::Off)
    }

    #[must_use]
    pub fn shaped(self) -> bool {
        matches!(self, Profile::Shaped)
    }

    #[must_use]
    pub fn rows(self) -> usize {
        match self {
            Profile::Shaped => 60,
            Profile::Off | Profile::On => 10,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StreamedKind {
    Wide,
    Partial,
    Single,
    Reduce,
    Argmax,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Diagnostics {
    pub tier_trace: bool,
    pub rs_trace: bool,
    pub fire_trace: bool,
    pub alloc_trace: bool,
    pub region_trace: bool,
    pub streamed_trace: bool,
    pub route_trace: bool,
    pub kernel_profile: Profile,
    pub kernel_dump: Option<PathBuf>,
    pub keepalive: bool,
    pub host_rows: bool,
    pub nan_check: bool,

    pub nan_limit: f32,
    pub prefault: bool,
    pub copy_resident: bool,
    pub keepalive_iters: Option<u32>,
    pub window_ceiling: Option<u64>,
    pub streamed_groups: Option<u32>,
    pub streamed_repeat: usize,
    pub streamed_repeat_kind: Option<StreamedKind>,
    pub streamed_limit: Option<usize>,
    pub streamed_nop: usize,
}

impl Default for Diagnostics {
    fn default() -> Diagnostics {
        Diagnostics {
            tier_trace: false,
            rs_trace: false,
            fire_trace: false,
            alloc_trace: false,
            region_trace: false,
            streamed_trace: false,
            route_trace: false,
            kernel_profile: Profile::Off,
            kernel_dump: None,
            keepalive: true,
            host_rows: false,
            nan_check: false,
            nan_limit: 3.0e38,
            // The warm road's zero-copy weights fault in page by page as the
            // GPU first touches them (~1 GB/s); read ahead by many threads at
            // load they land at the disk's rate (Gemma 4 E4B on the M1, 14.2
            // GiB: ready 21-26 s -> 15.3 s). `prefault=off` keeps the lazy road.
            prefault: true,
            copy_resident: true,
            keepalive_iters: None,
            window_ceiling: None,
            streamed_groups: None,
            streamed_repeat: 1,
            streamed_repeat_kind: None,
            streamed_limit: None,
            streamed_nop: 0,
        }
    }
}

impl Diagnostics {
    #[must_use]
    pub fn any(&self) -> bool {
        *self != Diagnostics::default()
    }
}

fn switch(word: &str, value: &str) -> std::result::Result<bool, String> {
    match value {
        "" | "on" | "1" | "true" | "yes" => Ok(true),
        "off" | "0" | "false" | "no" => Ok(false),
        other => Err(format!(
            "`{word}={other}` is not a switch; write `{word}` or `{word}=off`"
        )),
    }
}

fn number<T: std::str::FromStr>(word: &str, value: &str) -> std::result::Result<T, String> {
    value
        .parse::<T>()
        .map_err(|_| format!("`{word}` takes a number; `{value}` is not one"))
}

const WORDS: &str = "`tier-trace`, `rs-trace`, `fire-trace`, `alloc-trace`, \
     `region-trace`, `streamed-trace`, `route-trace`, `kernel-profile[=1|2]`, \
     `nan-check`, `nan-limit=<float>`, `kernel-dump=<dir>`, \
     `keepalive=off`, `host-rows`, `prefault`, `copy-resident`, \
     `keepalive-iters=<n>`, \
     `window-ceiling=<bytes>`, `streamed-groups=<n>`, `streamed-repeat=<n>`, \
     `streamed-repeat-kind=<wide|partial|single|reduce|argmax>`, \
     `streamed-limit=<n>`, `streamed-nop=<n>`";

impl std::str::FromStr for Diagnostics {
    type Err = String;

    fn from_str(list: &str) -> std::result::Result<Diagnostics, String> {
        let mut diag = Diagnostics::default();
        for term in list.split(',') {
            let term = term.trim();
            if term.is_empty() {
                continue;
            }
            let (word, value) = match term.split_once('=') {
                Some((word, value)) => (word.trim(), value.trim()),
                None => (term, ""),
            };
            match word {
                "tier-trace" => diag.tier_trace = switch(word, value)?,
                "rs-trace" => diag.rs_trace = switch(word, value)?,
                "fire-trace" => diag.fire_trace = switch(word, value)?,
                "alloc-trace" => diag.alloc_trace = switch(word, value)?,
                "region-trace" => diag.region_trace = switch(word, value)?,
                "streamed-trace" => diag.streamed_trace = switch(word, value)?,
                "route-trace" => diag.route_trace = switch(word, value)?,
                "keepalive" => diag.keepalive = switch(word, value)?,
                "host-rows" => diag.host_rows = switch(word, value)?,
                "nan-check" => diag.nan_check = switch(word, value)?,
                "nan-limit" => {
                    diag.nan_limit = value.parse::<f32>().map_err(|_| {
                        format!("`nan-limit` takes a float magnitude; `{value}` is not one")
                    })?;
                }
                "prefault" => diag.prefault = switch(word, value)?,
                "copy-resident" => diag.copy_resident = switch(word, value)?,
                "kernel-profile" => {
                    diag.kernel_profile = match value {
                        "" | "1" | "on" | "true" | "yes" => Profile::On,
                        "2" | "shaped" => Profile::Shaped,
                        "off" | "0" | "false" | "no" => Profile::Off,
                        other => {
                            return Err(format!(
                                "`kernel-profile={other}` is not a mode; write \
                                 `kernel-profile` (per entrypoint), \
                                 `kernel-profile=2` (per entrypoint and shape), \
                                 or `kernel-profile=off`"
                            ));
                        }
                    };
                }
                "streamed-repeat-kind" => {
                    diag.streamed_repeat_kind = Some(match value {
                        "wide" => StreamedKind::Wide,
                        "partial" => StreamedKind::Partial,
                        "single" => StreamedKind::Single,
                        "reduce" => StreamedKind::Reduce,
                        "argmax" => StreamedKind::Argmax,
                        other => {
                            return Err(format!(
                                "`streamed-repeat-kind={other}` does not name a step \
                                 kind; the spellings are `wide`, `partial`, \
                                 `single`, `reduce`, `argmax`"
                            ));
                        }
                    });
                }
                "kernel-dump" => {
                    if value.is_empty() {
                        return Err(format!("`{word}` takes a path: `{word}=<path>`"));
                    }
                    diag.kernel_dump = Some(PathBuf::from(value));
                }
                "keepalive-iters" => diag.keepalive_iters = Some(number(word, value)?),
                "window-ceiling" => {
                    let bytes: u64 = number(word, value)?;
                    if bytes == 0 {
                        return Err(
                            "`window-ceiling` must be > 0; omit it for the device's own \
                             `maxBufferLength`"
                                .to_string(),
                        );
                    }
                    diag.window_ceiling = Some(bytes);
                }
                "streamed-groups" => {
                    let groups: u32 = number(word, value)?;
                    if groups == 0 {
                        return Err("`streamed-groups` must be > 0".to_string());
                    }
                    diag.streamed_groups = Some(groups);
                }
                "streamed-repeat" => diag.streamed_repeat = number::<usize>(word, value)?.max(1),
                "streamed-limit" => diag.streamed_limit = Some(number(word, value)?),
                "streamed-nop" => diag.streamed_nop = number(word, value)?,
                other => {
                    return Err(format!(
                        "`{other}` does not name a diagnostic; the words are {WORDS}"
                    ));
                }
            }
        }
        Ok(diag)
    }
}

static PUBLISHED: OnceLock<Diagnostics> = OnceLock::new();

pub(crate) fn publish(stated: &Diagnostics) {
    let published = PUBLISHED.get_or_init(|| stated.clone());
    if published != stated {
        tracing::warn!(
            "backend-metal: this process already published a diagnostics record, \
             so the different one this boot states is ignored"
        );
    }
}

#[must_use]
pub fn on() -> &'static Diagnostics {
    static OFF: OnceLock<Diagnostics> = OnceLock::new();
    PUBLISHED
        .get()
        .unwrap_or_else(|| OFF.get_or_init(Diagnostics::default))
}

/// `alloc-trace`: one stderr line per Metal object the engine makes (a
/// buffer, a heap, a library, a pipeline state), with the wall clock in
/// microseconds since the epoch (to set against the server's ready line),
/// what was made, its bytes, and the backend-metal frames that asked. What a
/// serve makes after its load is in the lines past ready.
pub fn made(what: &str, bytes: u64) {
    if !on().alloc_trace {
        return;
    }
    let t_us = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_micros());
    let trace = std::backtrace::Backtrace::force_capture().to_string();
    let frames: Vec<&str> = trace
        .lines()
        .map(str::trim)
        .filter_map(|line| line.split_once(": ").map(|(_, name)| name))
        .filter(|name| {
            (name.starts_with("backend_metal::") || name.starts_with("<backend_metal::"))
                && !name.contains("diag::made")
        })
        .take(6)
        .collect();
    eprintln!(
        "[made t_us={t_us} what={what} bytes={bytes} at={}]",
        frames.join(" < ")
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn diag_every_case() {
        an_empty_list_turns_nothing_on();
        a_word_list_names_each_knob();
        an_unknown_word_refuses_by_name();
        a_number_that_is_not_one_refuses();
        the_streamed_kind_takes_one_of_five_words();
    }

    fn an_empty_list_turns_nothing_on() {
        let diag: Diagnostics = "".parse().expect("silence parses");
        assert_eq!(diag, Diagnostics::default());
        assert!(!diag.any());
    }

    fn a_word_list_names_each_knob() {
        let diag: Diagnostics = "tier-trace, kernel-profile=2 ,keepalive=off,streamed-nop=3"
            .parse()
            .expect("the four words parse");
        assert!(diag.tier_trace);
        assert_eq!(diag.kernel_profile, Profile::Shaped);
        assert!(diag.kernel_profile.shaped());
        assert_eq!(diag.kernel_profile.rows(), 60);
        assert_eq!(diag.streamed_nop, 3);
        assert!(!diag.keepalive);
        let diag: Diagnostics = "alloc-trace".parse().expect("alloc-trace parses");
        assert!(diag.alloc_trace && diag.any());
        assert!(
            !"alloc-trace=off"
                .parse::<Diagnostics>()
                .expect("parses")
                .alloc_trace
        );
    }

    fn an_unknown_word_refuses_by_name() {
        let why = "tier-traces".parse::<Diagnostics>().expect_err("refused");
        assert!(why.contains("tier-traces"), "{why}");
        assert!(
            why.contains("tier-trace`"),
            "and lists the vocabulary: {why}"
        );
    }

    fn a_number_that_is_not_one_refuses() {
        assert!("window-ceiling=0".parse::<Diagnostics>().is_err());
    }

    fn the_streamed_kind_takes_one_of_five_words() {
        let diag: Diagnostics = "streamed-repeat=4,streamed-repeat-kind=reduce"
            .parse()
            .expect("parses");
        assert_eq!(diag.streamed_repeat, 4);
        assert_eq!(diag.streamed_repeat_kind, Some(StreamedKind::Reduce));
        assert!(
            "streamed-repeat-kind=narrow"
                .parse::<Diagnostics>()
                .is_err()
        );
    }
}

/// Where a fire's wall time goes, for `fire-trace`: nanoseconds and counts
/// of the host waits a decode makes (queue drains for the host, routed
/// fills from the serving file, collectives), reset at each fire's start.
pub mod clock {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    pub static SYNC_NS: AtomicU64 = AtomicU64::new(0);
    pub static SYNC_N: AtomicU64 = AtomicU64::new(0);
    pub static FILL_NS: AtomicU64 = AtomicU64::new(0);
    pub static FILL_N: AtomicU64 = AtomicU64::new(0);
    pub static COLL_NS: AtomicU64 = AtomicU64::new(0);
    pub static COLL_N: AtomicU64 = AtomicU64::new(0);
    pub static ROWS_NS: AtomicU64 = AtomicU64::new(0);
    pub static ROWS_N: AtomicU64 = AtomicU64::new(0);
    /// The host-bridged collective's network call alone (inside `coll`).
    pub static NET_NS: AtomicU64 = AtomicU64::new(0);
    pub static NET_N: AtomicU64 = AtomicU64::new(0);
    /// A ring fill's bookkeeping (slots picked, tables written), its copy
    /// from the serving file, and the bytes copied.
    pub static BOOK_NS: AtomicU64 = AtomicU64::new(0);
    pub static COPY_NS: AtomicU64 = AtomicU64::new(0);
    pub static COPY_BYTES: AtomicU64 = AtomicU64::new(0);
    /// The file reads inside the copy (summed over fill threads), and the
    /// bytes they read.
    pub static READ_NS: AtomicU64 = AtomicU64::new(0);
    pub static READ_BYTES: AtomicU64 = AtomicU64::new(0);
    pub static PP_NS: AtomicU64 = AtomicU64::new(0);
    pub static PP_N: AtomicU64 = AtomicU64::new(0);
    /// Sparse mapping operations issued, and mapping-queue flushes (with
    /// the host's wait in them).
    pub static MAP_N: AtomicU64 = AtomicU64::new(0);
    pub static MAPF_NS: AtomicU64 = AtomicU64::new(0);
    pub static MAPF_N: AtomicU64 = AtomicU64::new(0);
    pub fn add(ns: &AtomicU64, n: &AtomicU64, since: std::time::Instant) {
        ns.fetch_add(since.elapsed().as_nanos() as u64, Relaxed);
        n.fetch_add(1, Relaxed);
    }
    pub fn reset() {
        for a in [
            &SYNC_NS,
            &SYNC_N,
            &FILL_NS,
            &FILL_N,
            &COLL_NS,
            &COLL_N,
            &ROWS_NS,
            &ROWS_N,
            &PP_NS,
            &PP_N,
            &NET_NS,
            &NET_N,
            &BOOK_NS,
            &COPY_NS,
            &COPY_BYTES,
            &READ_NS,
            &READ_BYTES,
            &MAP_N,
            &MAPF_NS,
            &MAPF_N,
        ] {
            a.store(0, Relaxed);
        }
    }
    pub fn line() -> String {
        let ms = |a: &AtomicU64| a.load(Relaxed) as f64 / 1e6;
        format!(
            "clock sync={:.1}ms/{} fill={:.1}ms/{} coll={:.1}ms/{} net={:.1}ms/{} book={:.1}ms copy={:.1}ms/{}MB read={:.1}ms/{}MB rows={:.1}ms/{} pp={:.1}ms/{} map={} mapflush={:.1}ms/{}",
            ms(&SYNC_NS),
            SYNC_N.load(Relaxed),
            ms(&FILL_NS),
            FILL_N.load(Relaxed),
            ms(&COLL_NS),
            COLL_N.load(Relaxed),
            ms(&NET_NS),
            NET_N.load(Relaxed),
            ms(&BOOK_NS),
            ms(&COPY_NS),
            COPY_BYTES.load(Relaxed) >> 20,
            ms(&READ_NS),
            READ_BYTES.load(Relaxed) >> 20,
            ms(&ROWS_NS),
            ROWS_N.load(Relaxed),
            ms(&PP_NS),
            PP_N.load(Relaxed),
            MAP_N.load(Relaxed),
            ms(&MAPF_NS),
            MAPF_N.load(Relaxed)
        )
    }
}
