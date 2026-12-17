//! What a program's deployment states of its model (its parts, drafters,
//! tokenizer contract, depth and vocabulary), its deployment's name, and the
//! older `tokenizer(...)` builtin.

use std::collections::BTreeMap;
use std::fmt;

use allocative::Allocative;
use starlark::any::ProvidesStaticType;
use starlark::environment::GlobalsBuilder;
use starlark::starlark_simple_value;
use starlark::values::dict::UnpackDictEntries;
use starlark::values::list::UnpackList;
use starlark::values::{NoSerialize, StarlarkValue};
use starlark_derive::{starlark_module, starlark_value};

use crate::star::run::Deploy;
use crate::star::values::{precision_word, word};
use crate::{Dtype, Precision};

/// What a model asks of its tokenizer: markers the vocabulary holds, markers
/// pinned at an id, and the markers each part adds when served.
#[derive(Clone, Debug, Default, PartialEq, Eq, ProvidesStaticType, NoSerialize, Allocative)]
pub struct Tokenizer {
    pub markers: Vec<Vec<String>>,
    pub pinned: Vec<(String, u32)>,
    /// Roles the model gives single tokens (`"pad"` → `"<|endoftext|>"`),
    /// resolved to ids at load and answered to a guest by `tokenizer.role`.
    pub roles: Vec<(String, String)>,
    pub parts: BTreeMap<String, Vec<Vec<String>>>,
}

starlark_simple_value!(Tokenizer);

impl fmt::Display for Tokenizer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "tokenizer({} marker groups)", self.markers.len())
    }
}

#[starlark_value(type = "tokenizer")]
impl<'v> StarlarkValue<'v> for Tokenizer {}

impl Tokenizer {
    #[must_use]
    pub fn markers_for(&self, parts: &[String]) -> Vec<Vec<String>> {
        let mut markers = self.markers.clone();
        for part in parts {
            if let Some(groups) = self.parts.get(part) {
                markers.extend(groups.iter().cloned());
            }
        }
        markers
    }
}

/// What a program's deployment states of its model: its parts, drafters,
/// tokenizer contract, depth and vocabulary.
#[derive(Clone, Debug, ProvidesStaticType, NoSerialize, Allocative)]
pub struct Model {
    pub id: String,
    /// A miniature: a published model's widths at fewer layers or experts,
    /// which reads a prefix of its whole model's checkpoint.
    pub mini: bool,
    /// The parts its checkpoint may carry besides the text trunk, in the
    /// order a deployment's name spells them.
    pub parts: Vec<String>,
    /// The drafters it pairs with.
    pub drafters: Vec<String>,
    /// Whether a deployment may tap it: end its forward at a named
    /// intermediate and read that out instead (`-tap.{key}`).
    pub taps: bool,
    pub tokenizer: Tokenizer,
    /// The architecture its media front-ends are chosen by.
    pub arch: String,
    /// Its depth and vocabulary, as the runtime states them to an inferlet.
    pub layers: u32,
    pub vocab: u32,
    /// Serving schemas attached directly to this model via `schema(...)`
    /// (defaults to a single `bf16` weights / `bf16` KV entry when omitted).
    #[allocative(skip)]
    pub configs: Vec<Deploy>,
}

impl PartialEq for Model {
    fn eq(&self, other: &Self) -> bool {
        self.id == other.id
            && self.mini == other.mini
            && self.parts == other.parts
            && self.drafters == other.drafters
            && self.taps == other.taps
            && self.tokenizer == other.tokenizer
            && self.arch == other.arch
            && self.layers == other.layers
            && self.vocab == other.vocab
            && self.configs == other.configs
    }
}

impl Eq for Model {}

starlark_simple_value!(Model);

impl fmt::Display for Model {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "spec({:?})", self.id)
    }
}

#[starlark_value(type = "model")]
impl<'v> StarlarkValue<'v> for Model {}

impl Model {
    /// Whether the model has the parts and the drafter `deploy` serves.
    pub fn admits(&self, deploy: &Deploy) -> anyhow::Result<()> {
        if let Some(part) = deploy.parts.iter().find(|p| !self.parts.contains(p)) {
            anyhow::bail!("`{}` carries no {part} part", self.id);
        }
        if let Some(drafter) = &deploy.drafter
            && !self.drafters.contains(drafter)
        {
            anyhow::bail!("`{}` pairs with no {drafter} drafter", self.id);
        }
        if let Some(tap) = &deploy.tap
            && !self.taps
        {
            anyhow::bail!(
                "`{}` reads out no intermediate; it takes no tap {tap}",
                self.id
            );
        }
        if deploy.tp == 0 || deploy.ep == 0 {
            anyhow::bail!("a deployment runs on at least one rank");
        }
        if deploy.tp > 1 && deploy.ep > 1 {
            anyhow::bail!("a deployment splits its ranks by tensor or by expert, not both yet");
        }
        if deploy.weights.is_empty() {
            anyhow::bail!("a deployment of `{}` states no weight precision", self.id);
        }
        Ok(())
    }

    /// The name a deployment of this model is served under:
    /// `{id}[-{part}…][-{drafter}]-{weights…}-kv-{kv}[-l{n}][-e{n}][-yarn{f}][-tap.{key}][-tp{n}][-ep{n}]`, its parts in
    /// the order the model states them.
    #[must_use]
    pub fn name(&self, deploy: &Deploy) -> String {
        let ordered = Deploy {
            parts: self
                .parts
                .iter()
                .filter(|p| deploy.parts.contains(p))
                .cloned()
                .collect(),
            ..deploy.clone()
        };
        format!("{}-{ordered}", self.id)
    }

    /// The deployment `rest` names, `rest` being a name with this model's id
    /// and its dash taken off the front.
    pub fn parse(&self, rest: &str) -> Option<Deploy> {
        let mut words = rest.split('-').peekable();
        let mut parts = Vec::new();
        while let Some(part) = words.peek().filter(|w| self.parts.iter().any(|p| p == *w)) {
            parts.push((*part).to_string());
            words.next();
        }
        let drafter = words
            .peek()
            .filter(|w| self.drafters.iter().any(|d| d == *w))
            .map(|w| (*w).to_string());
        if drafter.is_some() {
            words.next();
        }
        let mut weights = Vec::new();
        loop {
            let word = words.next()?;
            if word == "kv" {
                break;
            }
            weights.push(precision_of(word)?);
        }
        let kv = dtype_of(words.next()?)?;
        let mut count = |prefix: char| {
            let n = words
                .peek()
                .and_then(|w| w.strip_prefix(prefix))
                .and_then(|n| n.parse().ok())
                .filter(|n| *n > 0)?;
            words.next();
            Some(n)
        };
        let layers = count('l');
        let experts = count('e');
        let yarn = match words.peek().and_then(|w| w.strip_prefix("yarn")) {
            Some(factor) => {
                let factor = factor.parse().ok().filter(|f| *f > 1)?;
                words.next();
                Some(factor)
            }
            None => None,
        };
        let tap = match words.peek().and_then(|w| w.strip_prefix("tap.")) {
            Some(key) => {
                let key = Some(key.to_string()).filter(|k| !k.is_empty())?;
                words.next();
                Some(key)
            }
            None => None,
        };
        let mut ranks = |prefix: &str| match words.peek().and_then(|w| w.strip_prefix(prefix)) {
            Some(n) => {
                let n = n.parse().ok().filter(|n| *n > 1)?;
                words.next();
                Some(n)
            }
            None => Some(1),
        };
        let tp = ranks("tp")?;
        let ep = ranks("ep")?;
        if words.next().is_some() || weights.is_empty() {
            return None;
        }
        Some(Deploy {
            weights,
            kv,
            tp,
            ep,
            parts,
            drafter,
            yarn,
            tap,
            layers,
            experts,
        })
    }
}

/// A deployment's spelling past its model's id, the grammar
/// [`Model::name`] and [`Model::parse`] share:
/// `[{part}-…][{drafter}-]{weights-…}-kv-{kv}[-l{n}][-e{n}][-yarn{f}][-tap.{key}][-tp{n}][-ep{n}]`,
/// its parts in the order given.
impl std::fmt::Display for Deploy {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        for part in &self.parts {
            write!(f, "{part}-")?;
        }
        if let Some(drafter) = &self.drafter {
            write!(f, "{drafter}-")?;
        }
        for stated in &self.weights {
            write!(f, "{}-", precision_word(*stated))?;
        }
        write!(f, "kv-{}", word(self.kv))?;
        if let Some(layers) = self.layers {
            write!(f, "-l{layers}")?;
        }
        if let Some(experts) = self.experts {
            write!(f, "-e{experts}")?;
        }
        if let Some(factor) = self.yarn {
            write!(f, "-yarn{factor}")?;
        }
        if let Some(tap) = &self.tap {
            write!(f, "-tap.{tap}")?;
        }
        if self.tp > 1 {
            write!(f, "-tp{}", self.tp)?;
        }
        if self.ep > 1 {
            write!(f, "-ep{}", self.ep)?;
        }
        Ok(())
    }
}

#[must_use]
pub fn dtype_of(spelled: &str) -> Option<Dtype> {
    Dtype::ALL.iter().copied().find(|d| word(*d) == spelled)
}

/// The precision `spelled` names: a dtype, or a dtype whose products quantize
/// their activations (`nvfp4a4`).
#[must_use]
pub fn precision_of(spelled: &str) -> Option<Precision> {
    dtype_of(spelled).map(Precision::of).or_else(|| {
        Precision::ACTED
            .into_iter()
            .find(|p| precision_word(*p) == spelled)
    })
}

/// The older `tokenizer(markers = ..., pinned = ..., parts = ...)`, which the
/// `tokenizer` global still answers when called.
#[starlark_module]
pub(crate) fn legacy_tokenizer(builder: &mut GlobalsBuilder) {
    /// `markers` the vocabulary must hold, `pinned` at the id given, the
    /// marker groups each of `parts` adds when served, and the `roles` the
    /// model gives single tokens (an open set: `{"pad": "<|endoftext|>"}`).
    fn tokenizer<'v>(
        #[starlark(require = named, default = UnpackList::default())] markers: UnpackList<
            UnpackList<String>,
        >,
        #[starlark(require = named, default = UnpackDictEntries::default())]
        pinned: UnpackDictEntries<String, u32>,
        #[starlark(require = named, default = UnpackDictEntries::default())]
        parts: UnpackDictEntries<String, UnpackList<UnpackList<String>>>,
        #[starlark(require = named, default = UnpackDictEntries::default())]
        roles: UnpackDictEntries<String, String>,
    ) -> anyhow::Result<Tokenizer> {
        Ok(Tokenizer {
            markers: markers.items.into_iter().map(|g| g.items).collect(),
            pinned: pinned.entries,
            roles: roles.entries,
            parts: parts
                .entries
                .into_iter()
                .map(|(part, groups)| (part, groups.items.into_iter().map(|g| g.items).collect()))
                .collect(),
        })
    }
}
