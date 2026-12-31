//! What a program's deployment states of its model (its parts, drafters,
//! tokenizer contract, depth and vocabulary) and its deployment's name.

use crate::star::run::Deploy;
use crate::star::values::{precision_word, word};
use crate::{Dtype, Precision};

/// What a program's deployment states of its model: its parts, drafters,
/// tokenizer contract, depth and vocabulary.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Model {
    pub id: String,
    /// The parts its checkpoint may carry besides the text trunk, in the
    /// order a deployment's name spells them.
    pub parts: Vec<String>,
    /// The drafters it pairs with.
    pub drafters: Vec<String>,
    /// Markers its tokenizer holds pinned at an id.
    pub pinned: Vec<(String, u32)>,
    /// Roles the model gives single tokens (`"pad"` → `"<|endoftext|>"`),
    /// resolved to ids at load and answered to a guest by `tokenizer.role`.
    pub roles: Vec<(String, String)>,
    /// Its depth and vocabulary, as the runtime states them to an inferlet.
    pub layers: u32,
    pub vocab: u32,
}

impl Model {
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
            weights.push(dtype_of(word)?.into());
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
