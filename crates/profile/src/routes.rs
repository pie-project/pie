//! The choice between the kernels that can serve a decode product, by their
//! times measured in place (`[rates] product_ns`): no threshold stands
//! where the device can be asked. Shared by every backend that measures its
//! products in their bodies; a backend names its kernels by codes
//! (`[rates] product_ns`'s `kernel`) and its candidates for a product.
//!
//! A product takes its stated kernel (the first candidate) unless another
//! candidate is measured faster than it by more than the two measurements'
//! spread: equal within that noise, or unmeasured, the stated kernel serves.
//! Only candidates that sum in the stated kernel's own order compete
//! ([`Reduction`]): a time, measured or saved, never changes a product's
//! bits, so two loads land the same numbers whatever their clocks read.
//! The choice is a bank's at its rows and K, whatever the product does
//! around it: a plain projection and its fused epilogue take the same
//! kernel, so they land the same bits; the time is the kind a body serves
//! (the first a load met). An unmeasured shape is noted with the weight it
//! met and its candidates ([`Routes::wanted`]), so a load can measure
//! exactly the shapes its bodies hold, over the weights they read, save
//! them, and arm again.

use std::collections::{BTreeMap, HashMap};
use std::sync::Mutex;

/// What a product does around its weight: the product's kind in
/// `[rates] product_ns`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Kind {
    /// `y = act · wᵀ`, landed bf16.
    Plain = 0,
    /// A packed `[gate | up]` bank, its gated activation landed.
    Gated = 1,
    /// Rows normed (a residual add and RMS norm) where the kernel stages them.
    Normed = 2,
    /// [`Kind::Normed`] over a packed `[gate | up]` bank.
    NormedGated = 3,
    /// `y = act · wᵀ`, landed f32 (unrounded).
    PlainF32 = 4,
}

impl Kind {
    pub const ALL: [Kind; 5] = [
        Kind::Plain,
        Kind::Gated,
        Kind::Normed,
        Kind::NormedGated,
        Kind::PlainF32,
    ];
}

/// A product's shape as the table keys it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Shape {
    pub kind: Kind,
    /// Bank rows: `2n` for a packed `[gate | up]` bank.
    pub rows: u32,
    pub k: u32,
    pub m: u32,
}

/// The order a kernel sums a product's K in: two kernels that state the
/// same order land the same bits, so time alone may choose between them.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub enum Reduction {
    /// The order the kernel's own code states, named.
    Stated(&'static str),
    /// An order the kernel does not state (a library's algorithm): it
    /// equals no other kernel's.
    Opaque,
}

/// A kernel that can serve a product: its code in `[rates] product_ns` and
/// the order it sums in.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct Candidate {
    pub code: u32,
    pub reduction: Reduction,
}

impl Candidate {
    /// Whether `self` sums in `stated`'s order: may be timed against it.
    #[must_use]
    pub fn rivals(&self, stated: &Candidate) -> bool {
        self.code == stated.code
            || (self.reduction == stated.reduction && self.reduction != Reduction::Opaque)
    }
}

/// A shape no measurement answered: the weights it met, in the order it met
/// them (a body's layers), and the candidates that compete to serve it (the
/// stated one first, then those of its order): what a load measures it
/// over and under.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Wanted {
    pub weights: Vec<u64>,
    pub candidates: Vec<Candidate>,
}

/// A bank: a product's `(rows, k, m)` as the table keys it.
type Bank = (u32, u32, u32);

/// A device's measured product times and the shapes they lacked.
#[derive(Debug, Default)]
pub struct Routes {
    times: HashMap<(Bank, u32), (Kind, f64, f64)>,
    wanted: Mutex<BTreeMap<Shape, Wanted>>,
    /// Every shape answered by one kernel: a test's table ([`Routes::all`]).
    all: Option<u32>,
    /// Banks answered by one kernel whatever is measured: a probe's table
    /// while it times a body under each choice ([`Routes::forcing`]).
    forced: HashMap<Bank, u32>,
    /// The entries of `times` that are estimates: figures stored under a
    /// stale key (`profile::rates::Rates::stale`), served as they stand
    /// ([`Routes::estimating`]).
    estimated: std::collections::HashSet<(Bank, u32)>,
    /// The shapes [`Routes::pick`] answered by an estimate since the last
    /// call of [`Routes::behind`].
    behind: Mutex<BTreeMap<Shape, Wanted>>,
    /// Each bank's kernel as [`Routes::pick`] last answered it, shared with
    /// the tables a load's measuring lays over this one ([`Routes::with`]),
    /// not with a probe's ([`Routes::forcing`]): what the load's bodies
    /// were armed under ([`Routes::fingerprint`]).
    picked: std::sync::Arc<Mutex<BTreeMap<Bank, u32>>>,
    /// The banks [`Routes::pick`] met since [`Routes::meet`] opened the
    /// note, shared as `picked` is: which products one body's capture holds
    /// ([`Routes::met`]).
    met: std::sync::Arc<Mutex<Option<std::collections::BTreeSet<Bank>>>>,
}

impl Routes {
    /// The table `[rates] product_ns` states (entries of a kind this crate
    /// does not know are not read).
    #[must_use]
    pub fn of(times: &[crate::rates::ProductTime]) -> Self {
        let mut table = HashMap::new();
        for t in times {
            if let Some(kind) = Kind::ALL.into_iter().find(|k| *k as u32 == t.kind) {
                table
                    .entry(((t.rows, t.k, t.m), t.kernel))
                    .or_insert((kind, t.ns, t.spread));
            }
        }
        Self {
            times: table,
            ..Self::default()
        }
    }

    /// The table `measured` states, each entry it lacks answered by
    /// `estimates` (figures stored under a stale key): served as they
    /// stand, and noted where a pick reads one ([`Routes::behind`]) so the
    /// load says which banks serve by them.
    #[must_use]
    pub fn estimating(
        measured: &[crate::rates::ProductTime],
        estimates: &[crate::rates::ProductTime],
    ) -> Self {
        let mut routes = Self::of(measured);
        for (at, time) in Self::of(estimates).times {
            if let std::collections::hash_map::Entry::Vacant(entry) = routes.times.entry(at) {
                entry.insert(time);
                routes.estimated.insert(at);
            }
        }
        routes
    }

    /// How many entries of the table are estimates.
    #[must_use]
    pub fn estimates(&self) -> usize {
        self.estimated.len()
    }

    /// The table that answers `kernel` for every shape: what a probe (or a
    /// test) runs a product under to time (or check) it on that kernel,
    /// through the path a body takes.
    #[must_use]
    pub fn all(kernel: u32) -> Self {
        Self {
            all: Some(kernel),
            ..Self::default()
        }
    }

    /// The kernel for `shape` among `candidates` (the stated kernel first):
    /// of those that sum in the stated kernel's order ([`Candidate::rivals`]),
    /// the one measured fastest where it beats the stated kernel by more
    /// than either measurement's spread, else the stated kernel; a shape
    /// the stated kernel alone can serve in its order is noted nowhere. Where
    /// a candidate is unmeasured, `weight` is noted for [`Routes::wanted`]
    /// and the stated kernel serves; unless the bank holds an estimate
    /// ([`Routes::estimating`]): then the candidates stated serve by the
    /// same rule, and `weight` is noted for [`Routes::behind`]. A forced or
    /// test table answers its
    /// kernel where it is a candidate.
    pub fn pick(&self, shape: Shape, weight: u64, candidates: &[Candidate]) -> u32 {
        let kernel = self.choose(shape, weight, candidates);
        let bank = (shape.rows, shape.k, shape.m);
        self.picked
            .lock()
            .expect("routes lock poisoned")
            .insert(bank, kernel);
        if let Some(met) = self.met.lock().expect("routes lock poisoned").as_mut() {
            met.insert(bank);
        }
        kernel
    }

    /// Opens a note of the banks [`Routes::pick`] meets from here on: what
    /// a body's capture holds, taken by [`Routes::met`].
    pub fn meet(&self) {
        *self.met.lock().expect("routes lock poisoned") = Some(Default::default());
    }

    /// The banks `(rows, k, m)` [`Routes::pick`] met since [`Routes::meet`];
    /// the note is closed.
    pub fn met(&self) -> std::collections::BTreeSet<(u32, u32, u32)> {
        self.met
            .lock()
            .expect("routes lock poisoned")
            .take()
            .unwrap_or_default()
    }

    /// The kernel for `shape` among `candidates` without recording the call in
    /// `picked`, `wanted`, or `behind`: used for read-only inspection and
    /// logging so diagnostics never perturb [`Routes::fingerprint`].
    #[must_use]
    pub fn peek(&self, shape: Shape, candidates: &[Candidate]) -> u32 {
        self.choose_inner(shape, 0, candidates, false)
    }

    fn choose(&self, shape: Shape, weight: u64, candidates: &[Candidate]) -> u32 {
        self.choose_inner(shape, weight, candidates, true)
    }

    fn choose_inner(
        &self,
        shape: Shape,
        weight: u64,
        candidates: &[Candidate],
        record: bool,
    ) -> u32 {
        let Some(first) = candidates.first() else {
            return 0;
        };
        let stated = first.code;
        let serves = |k: &u32| candidates.iter().any(|c| c.code == *k);
        if let Some(kernel) = self.all.filter(serves) {
            return kernel;
        }
        if let Some(&kernel) = self
            .forced
            .get(&(shape.rows, shape.k, shape.m))
            .filter(|k| serves(k))
        {
            return kernel;
        }
        let rivals: Vec<Candidate> = candidates
            .iter()
            .filter(|c| c.rivals(first))
            .copied()
            .collect();
        if rivals.len() < 2 {
            return stated;
        }
        let candidates = &rivals[..];
        let bank = (shape.rows, shape.k, shape.m);
        let time = |kernel| self.times.get(&(bank, kernel)).copied();
        let known: Vec<(u32, f64, f64)> = candidates
            .iter()
            .filter_map(|c| time(c.code).map(|(_, ns, spread)| (c.code, ns, spread)))
            .collect();
        let estimated = candidates
            .iter()
            .any(|c| self.estimated.contains(&(bank, c.code)));
        if known.len() < candidates.len() && !estimated {
            if record {
                note(&self.wanted, shape, weight, candidates);
            }
            return stated;
        }
        // Every candidate measured; or the bank has estimates (figures
        // stored under a stale key), which serve as they stand, a candidate
        // none states (its code changed) not taken, and the bank is noted
        // as served by stale figures.
        if estimated && record {
            note(&self.behind, shape, weight, candidates);
        }
        let Some(&(_, stated_ns, stated_spread)) =
            known.iter().find(|&&(kernel, ..)| kernel == stated)
        else {
            return stated;
        };
        known
            .iter()
            .filter(|&&(kernel, ns, spread)| {
                kernel != stated && stated_ns - ns > spread.max(stated_spread)
            })
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map_or(stated, |&(kernel, ..)| kernel)
    }

    /// A fingerprint of the kernel each bank was picked (the last
    /// [`Routes::pick`] of each, over this table and the tables it was laid
    /// over by measuring), with the one kernel a test's table answers: two
    /// loads that armed their bodies under the same picks share it, whatever
    /// figures (measured or estimated) chose them.
    #[must_use]
    pub fn fingerprint(&self) -> u32 {
        let picked = self.picked.lock().expect("routes lock poisoned").clone();
        crate::rates::fingerprint(format!("{picked:?}|{:?}", self.all).as_bytes())
    }

    /// The shapes [`Routes::pick`] met unmeasured since the last call, with
    /// their weights and candidates; the notes are cleared.
    pub fn wanted(&self) -> BTreeMap<Shape, Wanted> {
        std::mem::take(&mut *self.wanted.lock().expect("routes lock poisoned"))
    }

    /// The shapes [`Routes::pick`] answered by an estimate since the last
    /// call, with their weights and candidates: the banks a load serves by
    /// stale figures. The notes are cleared.
    pub fn behind(&self) -> BTreeMap<Shape, Wanted> {
        std::mem::take(&mut *self.behind.lock().expect("routes lock poisoned"))
    }

    /// The table with `measured` laid over it (each measured entry no
    /// longer an estimate).
    #[must_use]
    pub fn with(&self, measured: &[(Shape, u32, f64, f64)]) -> Self {
        let mut times = self.times.clone();
        let mut estimated = self.estimated.clone();
        for &(shape, kernel, ns, spread) in measured {
            let at = ((shape.rows, shape.k, shape.m), kernel);
            times.insert(at, (shape.kind, ns, spread));
            estimated.remove(&at);
        }
        Self {
            times,
            estimated,
            picked: self.picked.clone(),
            met: self.met.clone(),
            ..Self::default()
        }
    }

    /// The table with `shape`'s bank answered by `kernel`, whatever is
    /// measured: what a probe arms a body under to time that choice.
    #[must_use]
    pub fn forcing(&self, shape: Shape, kernel: u32) -> Self {
        let mut forced = self.forced.clone();
        forced.insert((shape.rows, shape.k, shape.m), kernel);
        Self {
            times: self.times.clone(),
            forced,
            estimated: self.estimated.clone(),
            ..Self::default()
        }
    }
}

/// `shape` met with `weight` under `candidates`, noted in `notes` once a
/// bank shape, under the kind first met.
fn note(
    notes: &Mutex<BTreeMap<Shape, Wanted>>,
    shape: Shape,
    weight: u64,
    candidates: &[Candidate],
) {
    let mut notes = notes.lock().expect("routes lock poisoned");
    let at = notes
        .keys()
        .find(|s| (s.rows, s.k, s.m) == (shape.rows, shape.k, shape.m))
        .copied()
        .unwrap_or(shape);
    let noted = notes.entry(at).or_default();
    if !noted.weights.contains(&weight) {
        noted.weights.push(weight);
    }
    if noted.candidates.is_empty() {
        noted.candidates = candidates.to_vec();
    }
}

/// `measured` as `[rates] product_ns` entries.
#[must_use]
pub fn product_times(measured: &[(Shape, u32, f64, f64)]) -> Vec<crate::rates::ProductTime> {
    measured
        .iter()
        .map(|&(s, kernel, ns, spread)| crate::rates::ProductTime {
            kind: s.kind as u32,
            rows: s.rows,
            k: s.k,
            m: s.m,
            kernel,
            ns,
            spread,
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn named(code: u32, order: &'static str) -> Candidate {
        Candidate {
            code,
            reduction: Reduction::Stated(order),
        }
    }

    const PAIR: [Candidate; 2] = [
        Candidate {
            code: 10,
            reduction: Reduction::Stated("rows"),
        },
        Candidate {
            code: 20,
            reduction: Reduction::Stated("rows"),
        },
    ];

    #[test]
    fn met_holds_the_banks_picked_since_meet_only() {
        let shape = |rows, m| Shape {
            kind: Kind::Plain,
            rows,
            k: 1024,
            m,
        };
        let routes = Routes::default();
        routes.pick(shape(768, 64), 0, &PAIR);
        assert!(routes.met().is_empty(), "nothing is noted before `meet`");
        routes.meet();
        let laid = routes.with(&[]);
        laid.pick(shape(3584, 64), 0, &PAIR);
        assert_eq!(
            routes.met().into_iter().collect::<Vec<_>>(),
            vec![(3584, 1024, 64)],
            "a table laid over this one notes into the same `met`"
        );
        routes.pick(shape(1024, 64), 0, &PAIR);
        assert!(routes.met().is_empty(), "`met` closes the note");
    }

    #[test]
    fn a_time_never_chooses_a_kernel_of_another_order() {
        let shape = Shape {
            kind: Kind::Plain,
            rows: 2560,
            k: 9728,
            m: 32,
        };
        let opaque = |code| Candidate {
            code,
            reduction: Reduction::Opaque,
        };
        let stated = named(1, "skinny");
        let candidates = [stated, opaque(2), named(3, "tiles"), opaque(4)];
        let routes = Routes::default();
        assert_eq!(routes.pick(shape, 0, &candidates), 1);
        assert!(
            routes.wanted().is_empty(),
            "a stated kernel with no rival of its order wants no time"
        );
        // Every other candidate measured far faster: the stated kernel serves.
        let timed = routes.with(&[
            (shape, 1, 9000.0, 1.0),
            (shape, 2, 10.0, 1.0),
            (shape, 3, 10.0, 1.0),
            (shape, 4, 10.0, 1.0),
        ]);
        assert_eq!(timed.pick(shape, 0, &candidates), 1);
        // An opaque stated kernel is never displaced, not even by another opaque one.
        let library = [opaque(2), opaque(4), stated];
        assert_eq!(timed.pick(shape, 0, &library), 2);
        // A rival of the same stated order still wins on time.
        let rival = [stated, named(5, "skinny")];
        let raced = routes.with(&[(shape, 1, 9000.0, 1.0), (shape, 5, 10.0, 1.0)]);
        assert_eq!(raced.pick(shape, 0, &rival), 5);
        assert_eq!(routes.pick(shape, 0, &rival), 1);
        assert_eq!(routes.wanted()[&shape].candidates, rival.to_vec());
    }
}
