//! The top rung a load lays its fires up to ([`engine::load::top_rung`]):
//! the rungs the requested fire size offers, each infeasible whose span
//! passes one binding, every fire timed by the estimate
//! ([`engine::load::FireEstimate`]) over the device's rates (the profile's
//! `[rates]`) and the model's counts ([`engine::load::Counts`]).

use engine::load::{FireEstimate, Kept, Refused, RungFacts, TopRung};
use poem_ir::Trace;

use crate::error::{Fault, Result};

pub use engine::load::{Counts, estimate, line_of};

pub use crate::store::pool::{PAST_ONE_BINDING, PAST_THE_POOL};

/// The counts of `trace` over the planes this device keeps.
pub fn counts(trace: &Trace) -> Result<Counts> {
    let planes = crate::weights::plane_bytes(trace)?;
    let tables = crate::store::rows::streamed(trace);
    let banks = crate::store::experts::streamed(trace);
    let attention = poem_exec::store::kv::attention_counts(trace)?;
    Ok(Counts::of(
        trace,
        Kept {
            plane_bytes: &planes,
            tables: &tables,
            banks: &banks,
        },
        attention,
    ))
}

/// The rungs `(tokens, span bytes)` offers as the fire-top rule
/// weighs them: a lane a token up to `max_lanes`, a row attending its
/// fire's tokens, `launches` kernels a fire, a matmul's rows padded by
/// `padded`, and infeasible for the reason `why` states of its tokens (the
/// pool's, `store::pool::infeasible`).
#[must_use]
pub fn rung_facts(
    spans: &[(u32, u64)],
    max_lanes: u32,
    why: &dyn Fn(u32) -> Option<&'static str>,
    launches: u32,
    padded: &dyn Fn(u32) -> u32,
) -> Vec<RungFacts> {
    spans
        .iter()
        .map(|&(tokens, span_bytes)| RungFacts {
            tokens,
            lanes: tokens.min(max_lanes),
            keys: tokens,
            launches,
            padded_rows: padded(tokens),
            span_bytes,
            infeasible: why(tokens),
            // One fire carries every lane the budget seats.
            fire_lanes: max_lanes,
        })
        .collect()
}

/// The top rung of `rungs` for `device` (the fire top, `engine::load::fire_top`,
/// over those a prompt of `context` holds), whose profile is `profile`, over a
/// live range of `live` bytes, each matmul's rows padded to the row tile of
/// the kernel the backend picks at its shape (`row_tile`,
/// [`engine::load::choose_tiled`]); a refusal for no feasible rung names the
/// binding.
#[allow(clippy::too_many_arguments)]
pub fn choose(
    rungs: &[RungFacts],
    live: u64,
    context: u32,
    profile: &profile::Profile,
    row_tile: engine::roofline::RowTile,
    device: &str,
    counts: &Counts,
    binding: u64,
) -> Result<(TopRung, FireEstimate)> {
    engine::load::choose_tiled(
        rungs,
        live,
        context,
        &profile.rates(),
        Some(row_tile),
        device,
        counts,
    )
    .map_err(|refused| {
        Fault::Residency(match refused {
            Refused::NoRung(no) => {
                format!("{no}; this device binds no more than {} MiB", binding >> 20)
            }
            refused @ Refused::NoRates { .. } => refused.to_string(),
        })
    })
}

/// A search for the highest voxel ceiling, under one a load was refused at,
/// that it is laid with: down to `least`, what the model's default sizes need,
/// and no further.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LowerCeiling {
    /// The most rows known to do (0: none yet) and the fewest known not to.
    held: u32,
    past: u32,
    tried: u32,
    least: u32,
}

impl LowerCeiling {
    /// How near the highest it stops: one part in this of it.
    const CLOSE: u32 = 16;

    /// A search under `past` rows, at which the load was refused; none where
    /// they are the least already.
    #[must_use]
    pub fn new(past: u32, least: u32) -> Option<LowerCeiling> {
        let least = least.max(1);
        (least < past).then_some(LowerCeiling {
            held: 0,
            past,
            tried: past,
            least,
        })
    }

    /// The rows to try next, told whether the load was laid at the ones last
    /// tried: the least first (where not even they do, they stay, and what
    /// gives way next does so beside them), then the middle of what is open;
    /// `None` where the ones last tried are the answer.
    pub fn step(&mut self, did: bool) -> Option<u32> {
        if did {
            self.held = self.tried;
        } else {
            self.past = self.tried;
        }
        let next = if self.held == 0 {
            self.least
        } else if self.past - self.held > (self.past / Self::CLOSE).max(1) {
            // (from far off by its ratio, near by its middle)
            if self.held < self.past / 4 {
                (f64::from(self.held) * f64::from(self.past)).sqrt() as u32
            } else {
                u32::midpoint(self.held, self.past)
            }
        } else {
            self.held
        };
        (next != std::mem::replace(&mut self.tried, next)).then_some(next)
    }
}

/// A search for the longest context, past one that costs a load nothing and
/// under one that does, that costs it nothing either: near the longest there
/// is, in a few tries, each a naming of the load.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LongerContext {
    /// The longest context known to cost nothing, and the shortest known to.
    held: u32,
    past: u32,
    tried: u32,
    page: u32,
    left: u32,
}

impl LongerContext {
    /// The tries it takes at most past the first.
    pub const TRIES: u32 = 5;
    /// How near the longest it stops: one part in this of it.
    const CLOSE: u32 = 16;

    /// A search over whole pages of `page` tokens that tries `first`, past
    /// `held`, which costs nothing.
    #[must_use]
    pub fn new(held: u32, first: u32, page: u32) -> LongerContext {
        LongerContext {
            held,
            past: u32::MAX,
            tried: first,
            page: page.max(1),
            left: Self::TRIES,
        }
    }

    /// The context to try next, told whether the one last tried cost nothing,
    /// and where it did cost, the one a guess says would not (`near`): `None`
    /// where the longest known to cost nothing ([`Self::held`]) is the answer.
    pub fn step(&mut self, free: bool, near: Option<u32>) -> Option<u32> {
        if free {
            self.held = self.tried;
        } else {
            self.past = self.tried;
        }
        let close = self.past - self.held <= (self.past / Self::CLOSE).max(self.page);
        if self.past == u32::MAX || close || self.left == 0 {
            return None;
        }
        self.left -= 1;
        let between = |at: &u32| self.held < *at && *at < self.past;
        let half = u32::midpoint(self.held, self.past) / self.page * self.page;
        self.tried = near.filter(between).unwrap_or(half);
        between(&self.tried).then_some(self.tried)
    }

    /// The longest context known to cost nothing.
    #[must_use]
    pub fn held(&self) -> u32 {
        self.held
    }

    /// The shortest known to cost the load something, where one is.
    #[must_use]
    pub fn refused(&self) -> Option<u32> {
        (self.past < u32::MAX).then_some(self.past)
    }
}

/// A search for the most lanes a load carries in one fire, fewer than the
/// ones asked, at which some rung holds what the model must fire whole: each
/// step reads whether one did at the lanes last tried.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FewerLanes {
    /// The most lanes known to do (0: none yet) and the fewest known not to.
    held: u32,
    past: u32,
    tried: u32,
    asked: u32,
}

impl FewerLanes {
    /// A search under `asked` lanes, at which no rung did.
    #[must_use]
    pub fn new(asked: u32) -> FewerLanes {
        FewerLanes {
            held: 0,
            past: asked,
            tried: asked,
            asked,
        }
    }

    /// Whether not one lane did.
    #[must_use]
    pub fn none(&self) -> bool {
        self.held == 0 && self.past <= 1
    }

    /// The lanes to try next: the middle of what is open; once none is, the
    /// most that did, or where none did the asked; `None` where those were
    /// the last tried.
    pub fn lanes(&mut self) -> Option<u32> {
        let lanes = if self.past - self.held > 1 {
            // (one lane first: where not even one does, no search helps)
            if self.held == 0 && self.tried == self.asked {
                1
            } else {
                self.held + (self.past - self.held) / 2
            }
        } else if self.held > 0 {
            self.held
        } else {
            self.asked
        };
        (lanes != std::mem::replace(&mut self.tried, lanes)).then_some(lanes)
    }

    /// [`FewerLanes::lanes`], told whether a rung did at the lanes last tried.
    pub fn step(&mut self, did: bool) -> Option<u32> {
        if did {
            self.held = self.held.max(self.tried);
        } else {
            self.past = self.past.min(self.tried);
        }
        self.lanes()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIB: u64 = 1 << 20;

    fn facts(spans: &[(u32, u64)], binding: u64) -> Vec<RungFacts> {
        let past = |tokens: u32| {
            spans
                .iter()
                .any(|&(at, bytes)| at == tokens && bytes > binding)
                .then_some(PAST_ONE_BINDING)
        };
        rung_facts(spans, 256, &past, 100, &|r| r)
    }

    /// The longest a search from `declared` keeps where one of up to `free`
    /// tokens costs nothing, told `near` of each that does, and its namings.
    fn longest(declared: u32, free: u32, near: Option<u32>) -> (u32, u32) {
        let (mut search, mut at) = (LongerContext::new(4096, declared, 16), declared);
        for named in 1.. {
            match search.step(at <= free, near) {
                Some(next) => {
                    assert!(next % 16 == 0 && (4096..declared).contains(&next), "{next}");
                    at = next;
                }
                None => return (search.held(), named),
            }
        }
        unreachable!()
    }

    #[test]
    fn a_longer_context_that_costs_a_load_gives_way_to_one_close_below() {
        assert_eq!(longest(32_768, 1 << 20, None), (32_768, 1));
        for free in (4096..32_768).step_by(16) {
            let (held, named) = longest(32_768, free, None);
            assert!(held <= free && free - held <= 32_768 / 16, "{free}: {held}");
            assert!(named <= 1 + LongerContext::TRIES, "{free}: {named}");
        }
        // one a right guess names is found at once, a wrong one costs a try
        assert_eq!(longest(32_768, 32_000, Some(32_000)), (32_000, 2));
        let (held, _) = longest(32_768, 20_000, Some(32_000));
        assert!((17_000..=20_000).contains(&held), "{held}");
        // of a long one what a few tries find, never the default where half is free
        assert!(longest(1 << 20, 1 << 19, None).0 >= 1 << 18);
    }

    fn counts() -> Counts {
        Counts {
            weight_bytes: 1 << 30,
            expert_bytes: 0,
            experts: None,
            gemm_shapes: vec![engine::load::GemmShape::dense(4096, 4096, 1 << 30, 1 << 30)],
            head_bytes: 0,
            attn_flops_per_row_key: 1 << 10,
            kv_bytes_per_key: 1 << 10,
            attn_head_dim: 128,
            readout_flops: 0,
            readout_depth: 4096,
            state_elements_per_row: 0,
            elementwise_ops: vec![0],
            attn_dispatches: 28,
            scan_dispatches: 0,
            width: 4096,
        }
    }

    fn profile(text: &str) -> profile::Profile {
        let registry = profile::Registry::new("test", &[], &[]);
        registry.load_user(text, "test").unwrap()
    }

    /// The ceiling found lies, within a sixteenth of the highest that does;
    /// under the least nothing is tried.
    #[test]
    fn a_ceiling_is_lowered_to_what_the_defaults_need_and_no_further() {
        let found = |past: u32, least: u32, lies: u32| {
            let mut search = LowerCeiling::new(past, least)?;
            let (mut rows, mut tried) = (past, Vec::new());
            while let Some(next) = search.step(rows <= lies) {
                rows = next;
                tried.push(rows);
            }
            assert!(tried.iter().all(|&rows| rows >= least), "{tried:?}");
            assert!(tried.len() <= 10, "{tried:?}");
            Some(rows)
        };
        for lies in [16_384, 100_000, 300_000, 757_650] {
            let rows = found(757_651, 16_384, lies).expect("a search");
            assert!(rows <= lies && rows >= lies - lies / 8, "{rows} of {lies}");
        }
        // not even the least: they stay
        assert_eq!(found(757_651, 16_384, 1000), Some(16_384));
        // nothing to give up
        assert_eq!(found(16_384, 16_384, 1000), None);
    }

    #[test]
    fn without_rates_the_load_is_refused_by_name() {
        let rungs = facts(&[(1024, 100 * MIB), (2048, 150 * MIB)], 200 * MIB);
        let bare = profile("api = 1\n");
        let err = choose(
            &rungs,
            1 << 33,
            1 << 20,
            &bare,
            std::sync::Arc::new(|_, _, _| 1),
            "Card X",
            &counts(),
            200 * MIB,
        )
        .unwrap_err();
        assert!(
            err.to_string()
                .contains("device Card X has no rates in its profile"),
            "{err}"
        );
        // No feasible rung at all: the fire-top rule's refusal, with the binding.
        let none = facts(&[(1024, 300 * MIB)], 200 * MIB);
        let rated = profile(
            "api = 1\n[rates]\ngemm_tflops_by_rows = [[4096, [[4096, 1.0]]]]\nattn_tflops_by_keys = \
                 [[2048, 1.0]]\nhbm_gbps = 1.0\nelementwise_gbps = 1.0\n",
        );
        let err = choose(
            &none,
            1 << 33,
            1 << 20,
            &rated,
            std::sync::Arc::new(|_, _, _| 1),
            "Card X",
            &counts(),
            200 * MIB,
        )
        .unwrap_err();
        assert!(
            err.to_string().contains(
                "1024 tokens (span 300 MiB): past one binding; this device binds no more than \
                 200 MiB"
            ),
            "{err}"
        );
    }

    /// The most lanes that do, in the steps of a bisection; the asked back
    /// where not one does.
    #[test]
    fn fewer_lanes_are_the_most_that_do() {
        let found = |asked: u32, most: u32| {
            let mut search = FewerLanes::new(asked);
            let (mut at, mut tries) = (asked, 0);
            let mut next = search.lanes();
            while let Some(lanes) = next {
                (at, tries) = (lanes, tries + 1);
                next = search.step(lanes <= most);
            }
            assert!(tries <= 11, "{tries} tries");
            assert_eq!(search.none(), most == 0, "of {asked}, {most} do");
            at
        };
        for (asked, most) in [(512, 257), (512, 511), (512, 1), (2, 1), (256, 93)] {
            assert_eq!(found(asked, most), most, "of {asked}");
        }
        assert_eq!(found(512, 0), 512);
        assert_eq!(found(1, 0), 1);
    }
}
