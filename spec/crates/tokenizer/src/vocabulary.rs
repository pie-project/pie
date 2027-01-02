use super::Error;
use spec_macros::spec;
use std::collections::BTreeMap;

#[derive(Debug)]
pub struct Token {
    pub id: u32,
    /// The stored piece, including any literal space marker.
    pub piece: Vec<u8>,
    /// Bytes for lookup, logprobs and prefix search. May be incomplete UTF-8.
    pub text: Vec<u8>,
    pub special: bool,
    pub added: bool,
}

#[derive(Debug)]
#[spec(
    "Iteration visits valid entries in ID order. Holes and reserved IDs are absent. An empty piece is a real entry. A role such as pad need not be special.",
    "The declared ID span includes reserved slots. It says nothing about a particular embedding row count or output width."
)]
pub struct Vocabulary {
    span: u64,
    entries: BTreeMap<u32, Token>,
    inverse: BTreeMap<Vec<u8>, u32>,
    roles: BTreeMap<String, u32>,
}

impl Vocabulary {
    pub fn id_span(&self) -> u64 {
        self.span
    }
    pub fn tokens(&self) -> impl ExactSizeIterator<Item = &Token> {
        self.entries.values()
    }
    pub fn token(&self, id: u32) -> Option<&Token> {
        self.entries.get(&id)
    }
    pub fn role(&self, name: &str) -> Option<u32> {
        self.roles.get(name).copied()
    }
    pub fn specials(&self) -> impl Iterator<Item = &Token> {
        self.tokens().filter(|t| t.special)
    }

    #[spec(
        "Look up a stored literal without tokenizing it. Use the canonical encoding map for aliases or duplicate spellings."
    )]
    pub fn token_id(&self, literal: &[u8]) -> Option<u32> {
        self.inverse.get(literal).copied()
    }

    /// The empty prefix matches all valid IDs. Never concatenate these bytes to implement decode.
    pub fn with_prefix<'a>(&'a self, prefix: &'a [u8]) -> impl Iterator<Item = u32> + 'a {
        self.tokens()
            .filter(move |t| t.text.starts_with(prefix))
            .map(|t| t.id)
    }

    pub fn require(&self, literal: &[u8], expected: u32) -> Result<(), Error> {
        if self.token_id(literal) != Some(expected) {
            return Err(Error::Invalid(format!("expected token at {expected}")));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gaps_empty_pieces_and_roles_are_distinct() {
        let entries = [
            (0, "", "", false),
            (4, "▁re", " re", false),
            (6, "</s>", "</s>", true),
        ]
        .into_iter()
        .map(|(id, raw, text, special)| {
            (
                id,
                Token {
                    id,
                    piece: raw.as_bytes().to_vec(),
                    text: text.as_bytes().to_vec(),
                    special,
                    added: special,
                },
            )
        })
        .collect();
        let v = Vocabulary {
            span: 8,
            inverse: BTreeMap::from([
                (vec![], 0),
                ("▁re".as_bytes().to_vec(), 4),
                (b"</s>".to_vec(), 6),
            ]),
            entries,
            roles: BTreeMap::from([("pad".into(), 0)]),
        };
        assert_eq!(v.id_span(), 8);
        v.require(b"</s>", 6).unwrap();
        assert!(v.require(b"</s>", 4).is_err());
        assert_eq!(v.tokens().len(), 3);
        assert!(v.token(0).unwrap().text.is_empty());
        assert!(v.token(1).is_none());
        assert_eq!(v.role("pad"), Some(0));
        assert_eq!(v.role("eos"), None);
        assert_eq!(v.specials().next().unwrap().id, 6);
        assert_eq!(v.with_prefix(b"").collect::<Vec<_>>(), [0, 4, 6]);
        assert_eq!(v.with_prefix(b" ").collect::<Vec<_>>(), [4]);
    }
}
