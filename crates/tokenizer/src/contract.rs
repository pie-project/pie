use crate::Tokenizer;

/// Marker tokens the vocabulary must hold, and markers pinned at an id.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Contract {
    pub markers: Vec<Vec<String>>,
    pub pinned: Vec<(String, u32)>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Fault {
    Missing {
        marker: String,
    },
    Displaced {
        marker: String,
        want: u32,
        found: u32,
    },
    Role {
        role: String,
        token: String,
    },
}

impl std::fmt::Display for Fault {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Missing { marker } => write!(
                f,
                "the serving row reads a `{marker}` token and this artifact's \
                 tokenizer spells no such token; the row and the checkpoint \
                 are not each other's"
            ),
            Self::Displaced {
                marker,
                want,
                found,
            } => write!(
                f,
                "the serving row pins `{marker}` at id {want} and this \
                 artifact's tokenizer holds it at {found}; a pinned marker \
                 selects a reading of the artifact, and this artifact answers \
                 a different one"
            ),
            Self::Role { role, token } => write!(
                f,
                "the model gives the role `{role}` to `{token}`, which this \
                 artifact's tokenizer does not hold as one token"
            ),
        }
    }
}

impl std::error::Error for Fault {}

/// Each role's id: the one token its string spells in `tokenizer`'s
/// vocabulary. A role whose string is not a single token is refused, by
/// role, rather than answered with an id a guest would trust.
pub fn roles<'a>(
    roles: impl IntoIterator<Item = (&'a String, &'a String)>,
    tokenizer: &Tokenizer,
) -> Result<std::collections::BTreeMap<String, u32>, Fault> {
    roles
        .into_iter()
        .map(|(role, token)| {
            tokenizer
                .token_to_id(token)
                .map(|id| (role.clone(), id))
                .ok_or_else(|| Fault::Role {
                    role: role.clone(),
                    token: token.clone(),
                })
        })
        .collect()
}

impl Contract {
    pub fn verify(&self, tokenizer: &Tokenizer) -> Result<(), Fault> {
        for group in &self.markers {
            for marker in group {
                if tokenizer.token_to_id(marker).is_none() {
                    return Err(Fault::Missing {
                        marker: marker.clone(),
                    });
                }
            }
        }
        for (marker, want) in &self.pinned {
            match tokenizer.token_to_id(marker) {
                None => {
                    return Err(Fault::Missing {
                        marker: marker.clone(),
                    });
                }
                Some(found) if found != *want => {
                    return Err(Fault::Displaced {
                        marker: marker.clone(),
                        want: *want,
                        found,
                    });
                }
                Some(_) => {}
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn roles_of(pairs: &[(&str, &str)]) -> Vec<(String, String)> {
        pairs
            .iter()
            .map(|(r, t)| (r.to_string(), t.to_string()))
            .collect()
    }

    #[test]
    fn a_role_resolves_to_the_one_token_its_string_spells() {
        let tok = Tokenizer::from_vocab(&["a".into(), "<pad>".into(), "b".into()]);
        let stated = roles_of(&[("pad", "<pad>")]);
        let ids = roles(stated.iter().map(|(r, t)| (r, t)), &tok).unwrap();
        assert_eq!(ids.get("pad"), Some(&1));
    }

    #[test]
    fn a_role_whose_string_is_no_token_is_refused_by_role() {
        let tok = Tokenizer::from_vocab(&["a".into(), "b".into()]);
        let stated = roles_of(&[("pad", "ab")]);
        let fault = roles(stated.iter().map(|(r, t)| (r, t)), &tok).unwrap_err();
        assert_eq!(
            fault,
            Fault::Role {
                role: "pad".into(),
                token: "ab".into()
            }
        );
        assert!(fault.to_string().contains("`pad`"));
    }
}
