//! A decode product's kernel timed in the body the lattice armed at its
//! bucket.

#[allow(clippy::wildcard_imports)]
use super::*;

impl Shell {
    /// The decode products `wanted` names, each timed in its real
    /// neighbourhood: for each shape (by rows, ascending), its bucket's
    /// bodies armed with that bank on each of its candidate kernels in turn
    /// (the other buckets' kept armed)
    /// (every bank decided before it as decided), and the decode body of its
    /// rows (that many one-row lanes) replayed [`BODY_ROUNDS`] rounds of
    /// [`BODY_FIRES`] fires under each. The fastest past the rounds'
    /// interquartile spread is kept for the shapes after it; equal within
    /// it, the stated candidate (`profile::routes`). The table the bodies end armed under is laid
    /// on the context. What it measured: each shape under each kernel, the
    /// step's median ns and spread.
    pub(in super::super) fn routes_by_body(
        &mut self,
        base: std::sync::Arc<crate::kernels_cuda::linear::routes::Routes>,
        wanted: &std::collections::BTreeMap<
            crate::kernels_cuda::linear::routes::Shape,
            crate::kernels_cuda::linear::routes::Wanted,
        >,
    ) -> Result<crate::rates::ProductTimes> {
        // A load that decodes nothing chooses no decode product's kernel.
        if self.decoding.iter().next().is_none() {
            return Ok(Vec::new());
        }
        // A shape is timed by the decode body of its rows: one at rows no
        // decode body carries (a prefill's or a mixed fire's), or that the
        // decode body there does not hold (a vision tower's product over as
        // many patch rows: timed by a body that never runs it, its choice is
        // the step's noise), keeps its stated kernel, unmeasured.
        let targets = self
            .lattice_targets()
            .map_or_else(Vec::new, |lattice| lattice.targets);
        let timable = |m: u32| {
            timing_target(
                targets
                    .iter()
                    .map(|(bucket, target, treatment)| (*bucket, target, treatment.rs)),
                m,
            )
            .is_some()
        };
        let held = |s: &crate::kernels_cuda::linear::routes::Shape| {
            self.timing_held
                .get(&s.m)
                .is_none_or(|banks| banks.contains(&(s.rows, s.k, s.m)))
        };
        let mut shapes: Vec<_> = wanted
            .keys()
            .copied()
            .filter(|s| timable(s.m) && held(s))
            .collect();
        shapes.sort_by_key(|s| (s.m, s.rows, s.k));
        let mut decided = std::sync::Arc::clone(&base);
        let mut measured = Vec::new();
        let mut buckets: Vec<u32> = shapes.iter().map(|s| s.m).collect();
        buckets.sort_unstable();
        buckets.dedup();
        for shape in shapes {
            let raced = raced(&wanted[&shape]);
            if raced.len() < 2 {
                continue;
            }
            let mut times = Vec::new();
            for kernel in raced {
                self.device
                    .set_routes(std::sync::Arc::new(decided.forcing(shape, kernel)));
                // Re-arm only the single decode body being timed for this
                // candidate; every unique timed bucket (or the whole lattice
                // when any winning pick changed) is re-armed under `decided`
                // below.
                self.rearm_timing_bucket(shape.m)?;
                let (ns, spread) = self.time_decode_body(shape.m)?;
                times.push((kernel, ns, spread));
            }
            let entries: Vec<_> = times
                .iter()
                .map(|&(kernel, ns, spread)| (shape, kernel, ns, spread))
                .collect();
            decided = std::sync::Arc::new(decided.with(&entries));
            measured.extend(entries);
        }
        let pick_changed = routes_pick_changed(&base, &decided, wanted);
        self.device.set_routes(decided);
        if pick_changed && !self.measuring {
            // A winning decode/readout kernel changed (e.g. `lm_head` at `m=1`,
            // which also runs inside higher prefill and mixed buckets): re-arm
            // the whole lattice so cold boot #1 executes the exact same graphs
            // as subsequent warm boots that load the saved profile.
            self.cache.forget_bodies();
            self.rearming = true;
            let armed = self.arm_bodies();
            self.rearming = false;
            armed?;
        } else {
            for bucket in buckets {
                self.rearm_bucket(bucket)?;
            }
        }
        Ok(measured)
    }

    /// The body the lattice armed at bucket `m` that carries `m` rows
    /// ([`timing_target`]: the decode step's `m` one-row lanes where it
    /// armed one), replayed: its median ns a fire over [`BODY_ROUNDS`]
    /// rounds and their interquartile spread. Every timed fire must replay
    /// the body (none walks eagerly).
    pub(super) fn time_decode_body(&mut self, m: u32) -> Result<(f64, f64)> {
        let targets = self
            .lattice_targets()
            .map_or_else(Vec::new, |lattice| lattice.targets);
        let (target, treatment) = timing_target(
            targets
                .iter()
                .map(|(bucket, target, treatment)| (*bucket, target, treatment.rs)),
            m,
        )
        .ok_or_else(|| {
            Fault::Card(format!(
                "timing a product of {m} rows: no body the lattice arms at bucket {m} \
                 carries them"
            ))
        })?;
        self.arm_rs = treatment;
        let (lanes, media) = target.lanes();
        let owned = self.synthetic_lanes_with(&lanes, &media);
        for _ in 0..BODY_FIRES {
            self.fire_synthetic(&owned)?;
            self.device.synchronize()?;
        }
        let before = self.cache.body_stats().tally.hits;
        let mut rounds = Vec::with_capacity(BODY_ROUNDS);
        for _ in 0..BODY_ROUNDS {
            let began = std::time::Instant::now();
            for _ in 0..BODY_FIRES {
                self.fire_synthetic(&owned)?;
                self.device.synchronize()?;
            }
            rounds.push(began.elapsed().as_secs_f64() * 1e9 / BODY_FIRES as f64);
        }
        let replayed = self.cache.body_stats().tally.hits - before;
        if replayed < (BODY_ROUNDS * BODY_FIRES) as u64 {
            return Err(Fault::Card(format!(
                "timing the decode body of {m} lanes: {replayed} of {} fires replayed it; a \
                 product's kernel is chosen by its body's time, never an eager walk's",
                BODY_ROUNDS * BODY_FIRES
            )));
        }
        rounds.sort_by(f64::total_cmp);
        Ok((
            rounds[BODY_ROUNDS / 2],
            rounds[3 * BODY_ROUNDS / 4] - rounds[BODY_ROUNDS / 4],
        ))
    }
}

/// The composition a product of `m` rows is timed in
/// (`Shell::routes_by_body`), with what rides it (its recurrent rows'
/// treatment): a body the lattice armed at bucket `m` that carries `m`
/// rows, the decode step's (`m` one-row lanes) where the lattice armed one,
/// else the first that does (where a fire carries fewer lanes than `m`, an
/// artifact baked for fewer, its rows are a prompt's). `None` where no
/// armed body carries them.
pub(super) fn timing_target<'a, R: Copy>(
    targets: impl IntoIterator<Item = (u32, &'a BodySynth, R)>,
    m: u32,
) -> Option<(&'a BodySynth, R)> {
    let rows = |target: &BodySynth| target.lanes().0.iter().map(|&(_, rows)| rows).sum::<u32>();
    let at: Vec<(&BodySynth, R)> = targets
        .into_iter()
        .filter(|&(bucket, target, _)| bucket == m && rows(target) == m)
        .map(|(_, target, ride)| (target, ride))
        .collect();
    at.iter()
        .copied()
        .find(|(target, _)| matches!(target, BodySynth::Decode { .. }))
        .or_else(|| at.first().copied())
}

/// Rounds a decode body is timed in (`Shell::routes_by_body`): the median
/// kept, the interquartile range the spread a choice must clear. A rates
/// step's on CUDA; ROCm's own.
pub(super) const BODY_ROUNDS: usize = if cfg!(feature = "rocm") {
    9
} else {
    engine::rates::ROUNDS
};

/// Fires a round of a decode body's timing: each replayed and waited on, as
/// a serving step is.
pub(super) const BODY_FIRES: usize = if cfg!(feature = "rocm") { 20 } else { 10 };

/// The kernels a shape's decode body is timed under (`Shell::routes_by_body`):
/// its stated kernel, first, and the candidates that sum in its order
/// ([`Candidate::rivals`]). A time chooses only between kernels that land
/// the same bits, so one of another order is never raced, whatever the
/// notes hold.
///
/// [`Candidate::rivals`]: crate::kernels_cuda::linear::routes::Candidate::rivals
fn raced(noted: &crate::kernels_cuda::linear::routes::Wanted) -> Vec<u32> {
    let Some(stated) = noted.candidates.first() else {
        return Vec::new();
    };
    noted
        .candidates
        .iter()
        .filter(|c| c.rivals(stated))
        .map(|c| c.code)
        .collect()
}

/// Whether `decided` chooses a different winning kernel than `base` for any
/// measured shape in `wanted`. Uses read-only [`Routes::peek`] so inspecting
/// the picks never mutates `picked` or `wanted`.
fn routes_pick_changed(
    base: &crate::kernels_cuda::linear::routes::Routes,
    decided: &crate::kernels_cuda::linear::routes::Routes,
    wanted: &std::collections::BTreeMap<
        crate::kernels_cuda::linear::routes::Shape,
        crate::kernels_cuda::linear::routes::Wanted,
    >,
) -> bool {
    wanted.iter().any(|(&shape, noted)| {
        base.peek(shape, &noted.candidates) != decided.peek(shape, &noted.candidates)
    })
}

#[cfg(test)]
mod tests {
    use super::{raced, routes_pick_changed};
    use crate::kernels_cuda::linear::routes::{Candidate, Kind, Reduction, Routes, Shape, Wanted};
    use std::collections::BTreeMap;

    /// Two kernels of different orders are never raced: only the stated
    /// kernel and those of its order are timed, and an opaque one rivals
    /// none but itself.
    #[test]
    fn a_body_is_timed_only_under_kernels_of_the_stated_order() {
        let of = |code, reduction| Candidate { code, reduction };
        let wanted = |candidates: Vec<Candidate>| Wanted {
            candidates,
            weights: Vec::new(),
        };
        let mixed = wanted(vec![
            of(1, Reduction::Stated("skinny")),
            of(2, Reduction::Opaque),
            of(3, Reduction::Stated("rows")),
            of(4, Reduction::Stated("skinny")),
        ]);
        assert_eq!(raced(&mixed), vec![1, 4]);
        let opaque = wanted(vec![
            of(2, Reduction::Opaque),
            of(5, Reduction::Opaque),
            of(1, Reduction::Stated("skinny")),
        ]);
        assert_eq!(raced(&opaque), vec![2]);
        assert!(raced(&wanted(Vec::new())).is_empty());
    }

    #[test]
    fn detects_when_measured_routes_change_any_winning_kernel() {
        let shape = Shape {
            kind: Kind::Plain,
            rows: 248_320,
            k: 1024,
            m: 1,
        };
        let mut wanted = BTreeMap::new();
        wanted.insert(
            shape,
            Wanted {
                candidates: [11, 22]
                    .map(|code| Candidate {
                        code,
                        reduction: Reduction::Stated("rows"),
                    })
                    .to_vec(),
                weights: Vec::new(),
            },
        );
        let base = Routes::default();
        let fp_before = base.fingerprint();
        let same = base.with(&[(shape, 11, 1000.0, 5.0), (shape, 22, 1200.0, 5.0)]);
        assert!(!routes_pick_changed(&base, &same, &wanted));
        assert_eq!(base.fingerprint(), fp_before);
        assert_eq!(same.fingerprint(), fp_before);
        assert!(base.wanted().is_empty());

        let flipped = base.with(&[(shape, 11, 1200.0, 5.0), (shape, 22, 900.0, 5.0)]);
        assert!(routes_pick_changed(&base, &flipped, &wanted));
        assert_eq!(base.fingerprint(), fp_before);
        assert_eq!(flipped.fingerprint(), fp_before);
        assert!(base.wanted().is_empty());
    }
}
