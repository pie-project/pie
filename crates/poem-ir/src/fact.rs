use serde::{Deserialize, Serialize};

use crate::{Guard, Request};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum Builtin {
    /// The lane states an attention mask. A model reads it only where its
    /// own rows differ for such a lane; attention never parts lanes by it
    /// (`attn.attend` reads each lane's mask as data, [`crate::RuntimeInput::Mask`]),
    /// so a trace that does not read it gives it no bit and no class.
    Masked,
    Adapted,
    Media,
    SingleToken,
    Drafts,
    Scores,
    /// Set by a backend on the leading prompt rows it replays through an encoder.
    Encode,
    /// Cursor 0: this fire starts the recurrent state from zeros.
    Fresh,
}

impl Builtin {
    pub const ALL: [Builtin; 8] = [
        Builtin::Masked,
        Builtin::Adapted,
        Builtin::Media,
        Builtin::SingleToken,
        Builtin::Drafts,
        Builtin::Scores,
        Builtin::Encode,
        Builtin::Fresh,
    ];

    #[must_use]
    pub fn holds(self, request: &Request) -> bool {
        match self {
            Builtin::Masked => request.has_custom_mask(),
            Builtin::Adapted => request.has_adapter(),
            Builtin::Media => request.has_media(),
            Builtin::SingleToken => request.query_len() == 1,
            Builtin::Drafts => request.drafts(),
            Builtin::Scores => request.captures_scores(),
            Builtin::Encode => request.encodes(),
            Builtin::Fresh => request.fresh(),
        }
    }
}

/// Hard cap on distinct partitioned intervals per scalar regime axis across all
/// active `.piepack`s (bounds `ClassTable` cardinality well below `MAX_CLASSES = 256`).
pub const MAX_SCALAR_INTERVALS: usize = 4;

/// Pass-entry scalar query geometry field partitionable by a `.piepack`
/// `RegimeSplit` (`kv_len` is intentionally excluded so mixed-`kv_len` decode
/// batches never trigger `sealed_declines` CUDA Graph misses).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ScalarField {
    /// Number of query tokens carried by this lane in the current fire.
    LaneTokens,
}

impl ScalarField {
    #[must_use]
    pub fn value(self, request: &Request) -> u32 {
        match self {
            ScalarField::LaneTokens => request.query_len(),
        }
    }
}

/// Partitioned scalar axis over `cutpoints` (strictly ascending, `len < MAX_SCALAR_INTERVALS`):
/// defines `cutpoints.len() + 1` mutually-exclusive intervals:
/// - interval `0`: `val <= cutpoints[0]`
/// - interval `i`: `cutpoints[i - 1] < val <= cutpoints[i]`
/// - interval `K`: `val > cutpoints[K - 1]`
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ScalarAxis {
    pub field: ScalarField,
    pub cutpoints: Vec<u32>,
}

impl ScalarAxis {
    #[must_use]
    pub fn intervals(&self) -> usize {
        self.cutpoints.len() + 1
    }

    #[must_use]
    pub fn interval_of(&self, value: u32) -> u8 {
        for (i, &cut) in self.cutpoints.iter().enumerate() {
            if value <= cut {
                return i as u8;
            }
        }
        self.cutpoints.len() as u8
    }
}

/// One fact a trace branches on, holding one bit of a request's word.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum Fact {
    Builtin(Builtin),
    /// Each value of a switch is its own bit.
    Switch {
        name: String,
        value: String,
    },
    /// Mutually-exclusive interval `index` of a partitioned [`ScalarAxis`].
    ScalarInterval {
        field: ScalarField,
        index: u8,
    },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SwitchDecl {
    pub name: String,
    pub values: Vec<String>,
}

impl SwitchDecl {
    #[must_use]
    pub fn default_value(&self) -> &str {
        &self.values[0]
    }
}

/// The fact at `k` is bit `k` of a request's word.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Facts {
    pub table: Vec<Fact>,
    #[serde(default)]
    pub switches: Vec<SwitchDecl>,
    /// The side of a square patch block merged into one picture token.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub image_block: Option<u32>,
    /// The model's trunk may take one picture across several fires.
    #[serde(default)]
    pub split_picture_rows: bool,
    /// The model's pictures read their own rows ahead
    /// (`inputs.picture_ends()`): an engine whose attention cannot is
    /// refused them.
    #[serde(default)]
    pub picture_ceilings: bool,
    /// Its load takes rows back from every state, short convolutions' alone
    /// too: their rows wait in a buffer until they are folded, where a load
    /// that takes none back folds them as they run.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub retracts: bool,
    /// The token rows of the largest still the model reads in one fire,
    /// where it states one: what a fire top holds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub picture_rows: Option<u32>,
    /// The rows of the largest fire the model's guests cannot cut, where it
    /// states them: a memory beside the decoder's tokens.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub fire_rows: Option<u32>,
    /// The rows of that fire at the model's default sizes (its default picture
    /// beside its longest text; a clip's, which a guest cuts to what a load
    /// seats, its shortest at its default size), below [`Self::fire_rows`];
    /// what its inputs state (0: nothing) where only its position table goes
    /// past it, an encoder's longest document; `None` where its one size is
    /// its default. Read through [`Self::default_pass`].
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_rows: Option<u32>,
    /// The rows of that fire at each length a guest may cut it to (a clip's
    /// frames, on its program's grid), ascending, [`Self::fire_rows`] the
    /// last; empty where no guest cuts it to a length.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub cut_rows: Vec<u32>,
    /// What a request naming nothing but its prompt fires; `None` where the
    /// model states no default size.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default_fire: Option<DefaultFire>,
    /// The state the model keeps is its prompt encoders' alone, which a guest
    /// lets go of with the pass that fills it: no lane holds any between its
    /// fires.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub prompt_state: bool,
    /// The model draws: it publishes a latent space, a picture's, a clip's or a
    /// sound's, or fires a default size of its own ([`Self::default_fire`]). A load seats what it holds of the clips such a model reads,
    /// which it reads again in pieces or draws smaller.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub draws: bool,
    /// Every clip the model hears is padded to the whole of one pass of its
    /// ear: a load that seats less of it hears none.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub whole_clips: bool,
    /// The model speaks, and hears nothing: its clips are of the sound it makes
    /// of a text, which is spoken in as many as a load's seats ask.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub speaks: bool,
    /// The voxel inputs the model hears or speaks a clip by, each one's id and
    /// its voxels a second of sound: what a load says a seat in.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub seconds: Vec<(u32, u32)>,
    /// Partitioned pass-entry scalar axes registered by `.piepack` `RegimeSplit`s.
    #[serde(default)]
    pub scalar_axes: Vec<ScalarAxis>,
}

/// What a still or a clip at its default size fires together
/// ([`Facts::default_fire`]): the denoiser's lanes, a decode of the same
/// request being one. A clip's length is the whole its release states, not
/// the shortest a load may cut it to ([`Facts::default_rows`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct DefaultFire {
    /// Its lanes: two where it is guided, its prompt's beside its negative's
    /// (which fire apart where they do not fit together), else one.
    pub lanes: u32,
    /// A lane's picture, in tokens.
    pub patches: u32,
    /// The same in voxels of the input those tokens are patches of.
    pub voxels: u32,
    /// A lane's text, in every stream that reads it.
    pub text: u32,
    /// A lane's other streams (a clip's sound).
    pub streams: u32,
    /// What its decode reads and makes; none where it states no latent space.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub decode: Option<Decode>,
}

fn is_none(bytes: &u64) -> bool {
    *bytes == 0
}

/// What the decode of a request at its default size holds beside its
/// decoder's own state ([`DefaultFire::decode`]), one that carries state read
/// a period of frames a pass.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct Decode {
    /// A frame, in pixels.
    pub frame: u32,
    /// The whole latent, in bytes as a program holds it.
    pub latent: u64,
    /// What its widest pass is fed beside the latent (the noise it draws
    /// from), in bytes as a program holds it.
    #[serde(default, skip_serializing_if = "is_none")]
    pub beside: u64,
    /// The frames its first pass makes, and each one after (none: the first
    /// makes them all).
    pub frames: [u32; 2],
}

/// Its `Debug` text leaves out a `beside` of nothing, so a trace stating none
/// reads, and is digested, as before the field was.
impl std::fmt::Debug for Decode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let Decode {
            frame,
            latent,
            beside,
            frames,
        } = self;
        let mut s = f.debug_struct("Decode");
        s.field("frame", frame).field("latent", latent);
        if *beside > 0 {
            s.field("beside", beside);
        }
        s.field("frames", frames).finish()
    }
}

impl Decode {
    /// Whether one pass makes a clip's every frame.
    #[must_use]
    pub fn in_one_pass(&self) -> bool {
        self.frames[0] > 1 && self.frames[1] == 0
    }
}

impl DefaultFire {
    /// The rows of one lane.
    #[must_use]
    pub fn lane(&self) -> u32 {
        (self.patches.saturating_add(self.text)).saturating_add(self.streams)
    }
}

impl Facts {
    /// The rows of the widest pass no guest cuts at the model's default
    /// sizes: what a fire top must hold ([`Self::default_rows`], else
    /// [`Self::fire_rows`]); past it, `fire_rows` is held where a rung can.
    #[must_use]
    pub fn default_pass(&self) -> Option<u32> {
        self.default_rows.or(self.fire_rows)
    }

    /// The guard over the rows `builtin` holds for, giving it a bit if the
    /// trace has not read it yet.
    pub fn builtin(&mut self, builtin: Builtin) -> Guard {
        self.bit_of(Fact::Builtin(builtin))
    }

    pub fn declare(&mut self, name: &str, values: &[&str]) -> Result<(), String> {
        if name.is_empty() {
            return Err("a switch is named".to_string());
        }
        if values.is_empty() {
            return Err(format!("the switch `{name}` declares no value"));
        }
        if let Some((at, value)) = values
            .iter()
            .enumerate()
            .find(|(at, value)| value.is_empty() || values[..*at].contains(value))
        {
            return Err(format!(
                "the switch `{name}` declares {} at {at}",
                if value.is_empty() {
                    "an empty value".to_string()
                } else {
                    format!("`{value}` twice")
                }
            ));
        }
        let decl = SwitchDecl {
            name: name.to_string(),
            values: values.iter().map(|v| (*v).to_string()).collect(),
        };
        match self.declared(name) {
            Some(prior) if *prior == decl => Ok(()),
            Some(prior) => Err(format!(
                "the switch `{name}` is declared over {:?} and then over {:?}",
                prior.values, decl.values
            )),
            None => {
                self.switches.push(decl);
                Ok(())
            }
        }
    }

    #[must_use]
    pub fn declared(&self, name: &str) -> Option<&SwitchDecl> {
        self.switches.iter().find(|decl| decl.name == name)
    }

    pub fn switch(&mut self, name: &str, value: &str) -> Guard {
        let Some(decl) = self.declared(name) else {
            panic!("the switch `{name}` is read but not declared");
        };
        assert!(
            decl.values.iter().any(|v| v == value),
            "the switch `{name}` declares no value `{value}`; it declares {:?}",
            decl.values
        );
        self.bit_of(Fact::Switch {
            name: name.to_string(),
            value: value.to_string(),
        })
    }

    pub fn check(&self, name: &str, value: &str) -> Result<(), String> {
        let decl = self
            .declared(name)
            .ok_or_else(|| format!("this model declares no switch `{name}`"))?;
        if decl.values.iter().any(|v| v == value) {
            Ok(())
        } else {
            Err(format!(
                "the switch `{name}` takes {}, not `{value}`",
                decl.values
                    .iter()
                    .map(|v| format!("`{v}`"))
                    .collect::<Vec<_>>()
                    .join(", ")
            ))
        }
    }

    fn bit_of(&mut self, fact: Fact) -> Guard {
        let bit = match self.table.iter().position(|f| *f == fact) {
            Some(bit) => bit,
            None => {
                self.table.push(fact);
                self.table.len() - 1
            }
        };
        Guard::Fact(u8::try_from(bit).expect("a trace reads fewer than 256 facts"))
    }

    /// Whether every row `guard` holds for is one `builtin` holds for.
    #[must_use]
    pub fn implies(&self, guard: &Guard, builtin: Builtin) -> bool {
        let Some(bit) = self
            .table
            .iter()
            .position(|fact| *fact == Fact::Builtin(builtin))
        else {
            return false;
        };
        let mut bits = guard.referenced_bits();
        bits.push(bit as u8);
        bits.sort_unstable();
        bits.dedup();
        (0..1u64 << bits.len()).all(|pick| {
            let word = bits
                .iter()
                .enumerate()
                .filter(|(k, _)| pick & (1 << k) != 0)
                .fold(0u64, |word, (_, b)| word | (1 << b));
            !guard.holds(word) || word & (1 << bit) != 0
        })
    }

    fn value_of<'a>(&'a self, request: &'a Request, name: &str) -> Option<&'a str> {
        request
            .switch(name)
            .or_else(|| self.declared(name).map(SwitchDecl::default_value))
    }

    /// Register ordered cutpoints for a partitioned [`ScalarAxis`], returning
    /// one mutually-exclusive [`Guard`] per interval (`cutpoints.len() + 1 <= MAX_SCALAR_INTERVALS`).
    pub fn register_scalar_cutpoints(
        &mut self,
        field: ScalarField,
        cutpoints: &[u32],
    ) -> Result<Vec<Guard>, String> {
        let mut sorted: Vec<u32> = cutpoints.to_vec();
        sorted.sort_unstable();
        sorted.dedup();
        let intervals = sorted.len() + 1;
        if intervals > MAX_SCALAR_INTERVALS {
            return Err(format!(
                "scalar axis {field:?} requests {intervals} intervals (cutpoints {sorted:?}), \
                 exceeding MAX_SCALAR_INTERVALS = {MAX_SCALAR_INTERVALS}"
            ));
        }
        if let Some(existing) = self.scalar_axes.iter_mut().find(|a| a.field == field) {
            existing.cutpoints.extend(sorted);
            existing.cutpoints.sort_unstable();
            existing.cutpoints.dedup();
            if existing.intervals() > MAX_SCALAR_INTERVALS {
                return Err(format!(
                    "merged scalar axis {field:?} has {} intervals, exceeding {MAX_SCALAR_INTERVALS}",
                    existing.intervals()
                ));
            }
        } else {
            self.scalar_axes.push(ScalarAxis {
                field,
                cutpoints: sorted,
            });
        }
        let n = self
            .scalar_axes
            .iter()
            .find(|a| a.field == field)
            .map_or(1, ScalarAxis::intervals);
        let mut guards = Vec::with_capacity(n);
        for index in 0..n as u8 {
            guards.push(self.bit_of(Fact::ScalarInterval { field, index }));
        }
        Ok(guards)
    }

    /// The word a request's rows are classified by.
    #[must_use]
    pub fn word(&self, request: &Request) -> u64 {
        self.table.iter().enumerate().fold(0, |word, (bit, fact)| {
            let holds = match fact {
                Fact::Builtin(builtin) => builtin.holds(request),
                Fact::Switch { name, value } => self.value_of(request, name) == Some(value),
                Fact::ScalarInterval { field, index } => self
                    .scalar_axes
                    .iter()
                    .find(|a| a.field == *field)
                    .is_some_and(|a| a.interval_of(field.value(request)) == *index),
            };
            word | (u64::from(holds) << bit)
        })
    }

    #[must_use]
    pub fn plain(&self, word: u64) -> bool {
        self.defaults(word)
            && Builtin::ALL
                .into_iter()
                .all(|builtin| builtin == Builtin::SingleToken || !self.holds(word, builtin))
    }

    #[must_use]
    pub fn defaults(&self, word: u64) -> bool {
        self.table.iter().enumerate().all(|(bit, fact)| match fact {
            Fact::Builtin(_) | Fact::ScalarInterval { .. } => true,
            Fact::Switch { name, value } => {
                (word & (1 << bit) != 0)
                    == (self.declared(name).map(SwitchDecl::default_value) == Some(value))
            }
        })
    }

    #[must_use]
    pub fn holds(&self, word: u64, builtin: Builtin) -> bool {
        self.table
            .iter()
            .position(|fact| *fact == Fact::Builtin(builtin))
            .is_some_and(|bit| word & (1 << bit) != 0)
    }

    /// `word` with `builtin`'s bit set to `on`, where the trace gives it a
    /// bit; as it was where it gives none.
    #[must_use]
    pub fn with(&self, word: u64, builtin: Builtin, on: bool) -> u64 {
        match self
            .table
            .iter()
            .position(|fact| *fact == Fact::Builtin(builtin))
        {
            Some(bit) if on => word | (1 << bit),
            Some(bit) => word & !(1 << bit),
            None => word,
        }
    }

    /// A request per reachable word, plainest first; each switch also at one value never read.
    #[must_use]
    pub fn requests(&self) -> Vec<Request> {
        let mut guests: Vec<Vec<(&str, &str)>> = vec![Vec::new()];
        for decl in &self.switches {
            let read = |value: &str| {
                self.table.iter().any(|fact| {
                    matches!(fact, Fact::Switch { name, value: v } if *name == decl.name && v == value)
                })
            };
            let others = &decl.values[1..];
            let picks: Vec<&str> = others
                .iter()
                .filter(|v| read(v))
                .chain(others.iter().find(|v| !read(v)))
                .map(String::as_str)
                .collect();
            guests = guests
                .into_iter()
                .flat_map(|set| {
                    std::iter::once(set.clone()).chain(picks.iter().map(move |&pick| {
                        let mut set = set.clone();
                        set.push((decl.name.as_str(), pick));
                        set
                    }))
                })
                .collect();
        }
        let mut requests = Vec::with_capacity(guests.len() << 8);
        for guest in &guests {
            for bits in 0..1u32 << 8 {
                let request = Request::new(if bits & 1 == 0 { 1 } else { 2 }, bits & 2 != 0)
                    .adapted(bits & 4 != 0)
                    .drafting(bits & 8 != 0)
                    .capturing_scores(bits & 16 != 0)
                    .with_media(bits & 32 != 0)
                    .encoding(bits & 64 != 0)
                    .starting(bits & 128 != 0);
                requests.push(
                    guest
                        .iter()
                        .fold(request, |r, (name, value)| r.switched(name, value)),
                );
            }
        }
        requests.sort_by_key(Request::departures);
        requests
    }
}

#[cfg(test)]
mod tests {
    use super::{Builtin, Facts};
    use crate::Request;

    fn facts() -> Facts {
        let mut facts = Facts::default();
        facts
            .declare("stream", &["text", "image", "video"])
            .unwrap();
        facts
    }

    #[test]
    fn fact_every_case() {
        a_switch_reads_its_default_where_a_lane_leaves_it_unset();
        every_word_a_lane_can_take_is_requested();
    }

    fn a_switch_reads_its_default_where_a_lane_leaves_it_unset() {
        let mut facts = facts();
        let _ = facts.switch("stream", "text");
        let _ = facts.builtin(Builtin::SingleToken);
        assert_eq!(facts.word(&Request::new(1, false)), 0b11);
        assert_eq!(
            facts.word(&Request::new(2, false).switched("stream", "image")),
            0
        );
        assert!(facts.plain(0b11));
        assert!(facts.plain(0b01));
        assert!(!facts.plain(0b10), "an image lane is no plain one");
        assert!(facts.check("stream", "audio").is_err());
        assert!(facts.check("reading", "text").is_err());
    }

    fn every_word_a_lane_can_take_is_requested() {
        let mut facts = facts();
        let _ = facts.switch("stream", "image");
        let words: std::collections::BTreeSet<u64> =
            facts.requests().iter().map(|r| facts.word(r)).collect();
        assert_eq!(words.into_iter().collect::<Vec<_>>(), vec![0, 1]);
        let requests = facts.requests();
        assert!(requests[0].plain());
        assert_eq!(
            requests.len(),
            3 << 8,
            "default, `image`, and `video` unread"
        );
    }
}
