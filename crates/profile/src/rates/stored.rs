//! A stored measurement's key: what it was measured by and on, and
//! whether this build on this device still takes it.

use super::{DENSE_SETTLED, KERNEL_CURVES, KEYED, MEASURED_ON, Rates};

/// What one stored measurement was measured by, beside the device it was
/// measured on ([`Rates::measured_on`]): the version of its measuring method
/// (bumped only when the method changes, stated beside the measuring code)
/// and each kernel it fired with its code's fingerprint in the build that
/// measured it ([`Now::code`]). A measurement whose method or any of whose
/// kernels' code differs from this build's is measured again; nothing else
/// of the build (its version, its commit, the day) keys it.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct MeasuredBy {
    pub method: u32,
    pub kernels: Vec<(String, u32)>,
}

/// The method a rate timed on a device busy with other work is stored under
/// ([`Rates::as_slowed`]): no build's, so a later load takes it as an estimate.
pub const BUSY: u32 = 0;

/// The methods a rate or a curve timed on a device under its clock, or beside
/// other work, is stored under ([`MeasuredBy::as_slowed`]): no build's, so a later
/// load takes it as an estimate, and times it again once
/// ([`SLOWED_TWICE`]: it was). The low bits hold how much slower the device
/// ran, in hundredths.
const SLOWED: u32 = 1 << 30;
const SLOWED_TWICE: u32 = 1 << 31;

impl MeasuredBy {
    /// Keyed as timed on a device `ratio` times slower than at its fastest,
    /// `twice` where no later load is to time it again.
    #[must_use]
    pub fn as_slowed(mut self, ratio: f64, twice: bool) -> MeasuredBy {
        let hundredths = (ratio.clamp(1.0, 1e6) * 100.0).round() as u32;
        self.method = hundredths | if twice { SLOWED_TWICE } else { SLOWED };
        self
    }

    /// How much slower than at its fastest the device ran as this was timed,
    /// and whether a second time was no cleaner; `None` for any other key.
    #[must_use]
    pub fn slowed(&self) -> Option<(f64, bool)> {
        let ratio = f64::from(self.method & (SLOWED - 1)) / 100.0;
        (self.method >= SLOWED).then_some((ratio, self.method >= SLOWED_TWICE))
    }

    /// Why a measurement by `self` is not valid under `now`, `None` where
    /// it is: its method's version moved, or a kernel's code changed or left
    /// the build.
    #[must_use]
    pub fn stale(&self, what: &str, now: &dyn Now) -> Option<String> {
        if self.method == BUSY {
            return Some("it was timed on a busy device".to_string());
        }
        if let Some((ratio, _)) = self.slowed() {
            return Some(format!(
                "it was timed on a device running {ratio:.2}x slower than at its fastest"
            ));
        }
        match now.method(what) {
            None => return Some(format!("`{what}` is measured by no method of this build")),
            Some(method) if method != self.method => {
                return Some(format!(
                    "its measuring method is version {method} now, {} when stored",
                    self.method
                ));
            }
            Some(_) => {}
        }
        for (kernel, code) in &self.kernels {
            match now.code(kernel) {
                None => return Some(format!("kernel `{kernel}` is not in this build")),
                Some(now) if now != *code => {
                    return Some(format!(
                        "kernel `{kernel}`'s code changed ({code:#010x} stored, {now:#010x} now)"
                    ));
                }
                Some(_) => {}
            }
        }
        None
    }

    /// Whether a kernel the measurement timed changed its code or left the
    /// build under `now`: its figures then describe other code, and a choice
    /// between kernels made by them would rank the new code by the old.
    #[must_use]
    pub fn code_moved(&self, now: &dyn Now) -> bool {
        self.kernels
            .iter()
            .any(|(kernel, code)| now.code(kernel) != Some(*code))
    }

    /// The key as the load log states it: `method v<n>, <kernel> <code>, ...`.
    #[must_use]
    pub fn said(&self) -> String {
        let kernels: Vec<String> = self
            .kernels
            .iter()
            .map(|(k, c)| format!("{k} {c:#010x}"))
            .collect();
        format!("method v{}, kernels [{}]", self.method, kernels.join(", "))
    }
}

/// What a stored measurement's key is checked against: this build on this
/// device. A backend that stores measurements states it.
pub trait Now {
    /// The device as its measurements depend on it: vendor, device id and
    /// driver version.
    fn on(&self) -> String;
    /// The id the committed measured profile of `device` is filed under
    /// ([`crate::measured_name`]): the device's own, and what else tells two
    /// devices of one name apart.
    fn filed(&self, device: &str) -> String {
        crate::id_of(device)
    }
    /// The version of the method that measures `what` (a `[rates]` key), or
    /// `None` where this build measures no such thing.
    fn method(&self, what: &str) -> Option<u32>;
    /// The fingerprint of `kernel`'s compiled code in this build, `None`
    /// where the build carries no such kernel.
    fn code(&self, kernel: &str) -> Option<u32>;
}

/// The fingerprint of `bytes` a stored key holds: FNV-1a folded to 32 bits,
/// the same on every build and toolchain (std's hasher is not).
#[must_use]
pub fn fingerprint(bytes: &[u8]) -> u32 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    for byte in bytes {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    (hash ^ (hash >> 32)) as u32
}

impl Rates {
    /// The key `key` was stored under, where the file states one.
    #[must_use]
    pub fn key_of(&self, key: &str) -> Option<&MeasuredBy> {
        self.measured_by
            .iter()
            .flatten()
            .find(|(rate, _)| rate == key)
            .map(|(_, by)| by)
    }

    /// A user's file's measurements (`self`, its `[rates]` alone) checked
    /// against `now`, this build on this device ([`Rates::sift_as`], said as
    /// `stored`).
    pub fn sift(&mut self, now: &dyn Now) -> Vec<String> {
        self.sift_as(now, "stored")
    }

    /// Stored measurements (`self`, a file's `[rates]` alone: the user's,
    /// `what` "stored", or a committed measured profile's, "committed")
    /// checked against `now`, this build on this device: each whose key
    /// matches is kept, to be taken with no measurement; each whose key
    /// does not (or that states none) is dropped, by itself. Measured on
    /// another device (or driver; for a committed file, another branch of
    /// it: [`crate::vendor::driver_branch`]), every one is dropped. Each drop is said,
    /// a line each, with why; what is kept is said once the layers are
    /// joined ([`Rates::whence`]), by the layer that decides it. A figure
    /// dropped for its key alone (this device's) is kept as an estimate
    /// ([`Rates::stale`]).
    pub fn sift_as(&mut self, now: &dyn Now, what: &str) -> Vec<String> {
        let mut said = Vec::new();
        let on = now.on();
        let stored = KEYED.iter().any(|key| self.states(key))
            || self.kernel_curves.is_some()
            || !self.dense_settled.is_empty();
        if !stored {
            said.push(format!("{what} measurements: none for `{on}`"));
            *self = Rates::default();
            return said;
        }
        // A committed file serves every driver of its branch: its figures
        // outlive a patch, and its kernels' code is keyed below.
        let taken = self.measured_on.as_deref();
        let branch = |on: &str| crate::vendor::driver_branch(on);
        let same = taken == Some(on.as_str())
            || (what == "committed"
                && taken
                    .and_then(branch)
                    .is_some_and(|b| Some(b) == branch(&on)));
        if !same {
            said.push(format!(
                "{what} measurements: taken on `{}`, this device is `{on}`: none is taken",
                self.measured_on.as_deref().unwrap_or("no device stated")
            ));
            *self = Rates::default();
            return said;
        }
        let mut stale = Rates::default();
        for key in KEYED {
            if !self.states(key) {
                continue;
            }
            let why = match self.key_of(key) {
                None => Some("stored without a key".to_string()),
                Some(by) => by.stale(key, now),
            };
            if let Some(why) = why {
                said.push(format!(
                    "{what} `{key}`: not taken as measured, {why}; kept as an estimate"
                ));
                let figure = self.only(&[key]);
                stale = figure.over(stale);
                self.unstate(key);
            }
        }
        // A key whose rate is not stated keys nothing.
        let stated: Vec<&str> = KEYED.into_iter().filter(|key| self.states(key)).collect();
        self.measured_by = self
            .measured_by
            .take()
            .map(|by| {
                by.into_iter()
                    .filter(|(rate, _)| stated.contains(&rate.as_str()))
                    .collect::<Vec<_>>()
            })
            .filter(|by| !by.is_empty());
        if let Some(curves) = self.kernel_curves.take() {
            let mut kept = Vec::with_capacity(curves.len());
            let mut estimates = Vec::new();
            for curve in curves {
                match curve.by.stale(KERNEL_CURVES, now) {
                    None => kept.push(curve),
                    // A curve of code that changed ranks the new code by the
                    // old: not kept even as an estimate, so the shape is timed
                    // again before ready.
                    Some(why) if curve.by.code_moved(now) => {
                        said.push(format!(
                            "{what} curve {}: dropped, {why}; timed again",
                            curve.name()
                        ));
                    }
                    Some(why) => {
                        said.push(format!(
                            "{what} curve {}: not taken as measured, {why}; kept as an estimate",
                            curve.name()
                        ));
                        estimates.push(curve);
                    }
                }
            }
            self.kernel_curves = (!kept.is_empty()).then_some(kept);
            if !estimates.is_empty() {
                stale = Rates {
                    kernel_curves: Some(estimates),
                    ..Rates::default()
                }
                .over(stale);
            }
        }
        for settled in std::mem::take(&mut self.dense_settled) {
            match now.method(DENSE_SETTLED) {
                Some(method) if method == settled.method => {
                    self.dense_settled.push(settled);
                }
                now => said.push(format!(
                    "{what} dense settle {:#010x}: not taken, its method is version {} now, {} \
                     when stored",
                    settled.of,
                    now.map_or_else(|| "none".to_string(), |m| m.to_string()),
                    settled.method
                )),
            }
        }
        stale.measured_on = None;
        // (only that a figure is a busy or a slowed device's)
        stale.measured_by = stale
            .measured_by
            .take()
            .map(|by| {
                by.into_iter()
                    .filter(|(_, by)| by.method == BUSY || by.slowed().is_some())
                    .collect::<Vec<_>>()
            })
            .filter(|by| !by.is_empty());
        self.stale = (stale != Rates::default()).then(|| Box::new(stale));
        said
    }

    /// Each entry `self` (the rates a load takes, the user's stored over a
    /// committed profile's, each sifted: [`Rates::sift_as`]) states by its
    /// key, said once by the layer that decides it: `stored` (`user`, the
    /// user's sifted `[rates]`, from `user_from`) where the user's file
    /// states it, else `committed` (from `committed_from`). The dense
    /// settle's key is checked by the settle itself, which says which it
    /// takes.
    #[must_use]
    pub fn whence(&self, user: &Rates, user_from: &str, committed_from: &str) -> Vec<String> {
        let mut said = Vec::new();
        for key in KEYED {
            if !self.states(key) {
                continue;
            }
            let Some(by) = self.key_of(key) else {
                continue;
            };
            let from = if user.states(key) {
                format!("stored ({user_from})")
            } else {
                format!("committed ({committed_from})")
            };
            said.push(format!("`{key}`: {from}, its key matches: {}", by.said()));
        }
        for curve in self.kernel_curves.iter().flatten() {
            let mine = user
                .kernel_curves
                .iter()
                .flatten()
                .any(|c| c.id() == curve.id());
            let from = if mine {
                format!("stored ({user_from})")
            } else {
                format!("committed ({committed_from})")
            };
            said.push(format!(
                "curve {}: {from}, its key matches: {}",
                curve.name(),
                curve.by.said()
            ));
        }
        said
    }

    /// Each rate keyed as timed on a device `ratio` times slower than at its
    /// fastest (`None`: on a busy one). Of one `before` holds as such already,
    /// the cleaner of the two, which no later load times again.
    #[must_use]
    pub fn as_slowed(mut self, ratio: Option<f64>, before: &Rates) -> Rates {
        let mut cleaner: Vec<String> = Vec::new();
        for (key, by) in self.measured_by.iter_mut().flatten() {
            let was = before.key_of(key);
            *by = match (was.and_then(MeasuredBy::slowed), ratio) {
                (Some((less, _)), _) if ratio.is_none_or(|ratio| less <= ratio) => {
                    cleaner.push(key.clone());
                    by.clone().as_slowed(less, true)
                }
                (_, Some(ratio)) => by.clone().as_slowed(ratio, was.is_some()),
                (_, None) => MeasuredBy {
                    method: BUSY,
                    ..by.clone()
                },
            };
        }
        let cleaner: Vec<&str> = cleaner.iter().map(String::as_str).collect();
        let figures = Rates {
            measured_by: None,
            ..before.only(&cleaner)
        };
        figures.over(self)
    }

    /// Whether `key` was timed on a slowed device, and once alone: the next
    /// load times it again.
    #[must_use]
    pub fn slowed_once(&self, key: &str) -> bool {
        let slowed = self.key_of(key).and_then(MeasuredBy::slowed);
        slowed.is_some_and(|(_, twice)| !twice)
    }

    /// Whether a rate of `self` was timed on a busy device.
    #[must_use]
    pub fn busy(&self) -> bool {
        (self.measured_by.iter().flatten()).any(|(_, by)| by.method == BUSY)
    }

    /// The first entry of `self` a committed measured profile could not
    /// take ([`crate::Strict::Measured`]): no device stated, or a rate (one
    /// of [`KEYED`]) stored without a key. `None` where every entry is keyed.
    #[must_use]
    pub fn unkeyed(&self) -> Option<String> {
        if self.measured_on.is_none() {
            return Some(format!("`rates.{MEASURED_ON}` names no device"));
        }
        KEYED
            .iter()
            .find(|key| self.states(key) && self.key_of(key).is_none())
            .map(|key| format!("`rates.{key}` is stored without a key"))
    }
}
