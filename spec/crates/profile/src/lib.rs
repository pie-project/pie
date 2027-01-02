//! Optional performance data. The application resolves files and freezes one snapshot.
//! Optimizers own estimates and choices. This crate never opens a device or measures work.
#![forbid(unsafe_code)]

mod platform;
pub use platform::Platform;
use spec_macros::spec;
use std::{
    num::{NonZeroU32, NonZeroU64},
    time::Duration,
};
use target::{Revision, Target};

pub const SCHEMA: u32 = 1;

pub struct Provenance {
    pub schema: u32,
    /// Identity of the resolved contents, including any fitted data.
    pub revision: Revision,
    pub source: String,
    /// Calibration scope checked by the application before attaching this snapshot.
    pub machine: Revision,
}

/// In particular, replacing one GEMM and replaying a decoder times the whole decoder.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Scope {
    Primitive,
    Transfer,
    Kernel,
    Fragment,
    Program,
    Serving,
    Comparison {
        context: Revision,
        baseline: Revision,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[spec(
    "Match shape, encoding, layout, active work and measurement conditions in the signature. Include all relevant code, options and the measuring protocol in the revisions. A comparison also fixes the surrounding computation and other choices."
)]
pub struct Key {
    pub scope: Scope,
    pub signature: String,
    pub implementation: Revision,
    pub method: Revision,
}

pub struct Observation {
    pub key: Key,
    pub repetitions: NonZeroU32,
    pub median: Duration,
    pub spread: Duration,
    pub build_time: Option<Duration>,
    /// Diagnostic only. This cannot establish a safe allocation bound.
    pub observed_peak_bytes: Option<u64>,
}

/// A fitted coefficient or cached choice also depends on its producing model and objective.
pub struct Fit<T> {
    pub key: Key,
    pub objective: Revision,
    pub value: T,
}

/// The key distinguishes operations, transfer paths and measurement methods.
pub struct Rate<T> {
    pub key: Key,
    pub value: T,
}

#[derive(Default)]
pub struct Common {
    pub launch_latency: Option<Rate<Duration>>,
    pub memory_bytes_per_second: Option<Rate<NonZeroU64>>,
    pub transfers: Vec<Rate<NonZeroU64>>,
    pub observations: Vec<Observation>,
}

#[spec(
    "The application checks the calibration scope against the deployment separately from Target equality. It resolves per-source precedence and provenance, rejects malformed inputs and drops stale entries. Carry compatible rates, fits and search results independently. Never infer a missing measurement from a different device.",
    "An empty or incompatible snapshot has the same authority as no snapshot. Preserve the untuned path. No rights, safety constraints, operator overrides, private schedules or live state."
)]
pub struct Profile {
    pub target: Target,
    pub provenance: Provenance,
    pub common: Common,
    pub platform: Platform,
}

impl Profile {
    /// A conservative baseline for compatibility, including toolchain and installed revisions.
    pub fn for_target(&self, target: &Target) -> Option<&Self> {
        (self.provenance.schema == SCHEMA
            && &self.target == target
            && self.platform.matches(&target.architecture))
        .then_some(self)
    }

    /// Never let source order resolve conflicting measurements.
    pub fn lookup(&self, target: &Target, key: &Key) -> Option<&Observation> {
        let mut matches = self
            .for_target(target)?
            .common
            .observations
            .iter()
            .filter(|o| &o.key == key);
        let first = matches.next()?;
        matches.next().is_none().then_some(first)
    }
}

impl<T> Fit<T> {
    pub fn matching(&self, key: &Key, objective: &Revision) -> Option<&T> {
        (&self.key == key && &self.objective == objective).then_some(&self.value)
    }
}
