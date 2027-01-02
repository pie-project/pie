//! Bind names once. No source resolution or payload reads during lookup.
use crate::{Container, Error, Reader};
use spec_macros::spec;
use std::collections::BTreeMap;
use tensor::{TensorType, parameter::Parameter};
use ztensor::{Header, wire::Content};

#[spec(
    "Use exact names. Filter by omission and express prefixes or renames through exposed. A single original may be selected under several names. The root index refers to this call only."
)]
pub struct Selection {
    pub root: usize,
    pub original: String,
    pub exposed: String,
    pub supplemental: bool,
}

pub(super) struct Bindings {
    parameters: Vec<Parameter>,
    by_name: BTreeMap<String, Entry>,
}

enum Entry {
    Bound {
        root: usize,
        header: usize,
        parameter: usize,
    },
    Ambiguous(Vec<usize>),
}

#[spec(
    "Use the standard dtype unchanged. Reject an uninterpreted extension before binding a parameter. A valid type alone grants no layout support."
)]
pub fn parameter_from_header(header: &Header, version: u64) -> Result<Parameter, Error> {
    header
        .ty
        .validate(header.layout.as_ref())
        .map_err(Error::Source)?;
    let element = match &header.ty {
        ztensor::Type::Standard(t) => t.clone(),
        ztensor::Type::Extension(id) => return Err(Error::UnknownType(id.clone())),
    };
    let tensor = TensorType {
        element,
        shape: header.shape.clone(),
    };
    tensor.validate().map_err(|e| match e {
        tensor::Invalid::Overflow => Error::Overflow,
        _ => Error::Mismatch(header.name.clone()),
    })?;
    Ok(Parameter {
        name: header.name.clone(),
        version,
        tensor,
    })
}

impl Bindings {
    fn select(roots: &[&[Header]], selections: &[Selection], version: u64) -> Result<Self, Error> {
        let mut groups = BTreeMap::<&str, Vec<&Selection>>::new();
        let mut indices = BTreeMap::new();
        for s in selections {
            if s.exposed.is_empty() || s.exposed.contains('\0') {
                return Err(Error::InvalidName(s.exposed.clone()));
            }
            groups.entry(&s.exposed).or_default().push(s);
        }

        let mut parameters = Vec::new();
        let mut by_name = BTreeMap::new();
        for (name, mut choices) in groups {
            if choices.iter().any(|s| !s.supplemental) {
                choices.retain(|s| !s.supplemental);
                if choices.len() > 1 {
                    return Err(Error::Duplicate(name.into()));
                }
            }
            let mut candidates = Vec::new();
            for s in choices {
                let headers = roots.get(s.root).ok_or(Error::InvalidRoot(s.root))?;
                let names = indices.entry(s.root).or_insert_with(|| {
                    headers
                        .iter()
                        .enumerate()
                        .map(|(i, h)| (h.name.as_str(), i))
                        .collect::<BTreeMap<_, _>>()
                });
                let &index = names.get(s.original.as_str()).ok_or_else(|| {
                    Error::Source(ztensor::Error::MissingTensor(s.original.clone()))
                })?;
                candidates.push((s.root, index));
            }
            let entry = match candidates.as_slice() {
                &[(root, header)] => {
                    let mut value = parameter_from_header(&roots[root][header], version)?;
                    value.name = name.into();
                    let parameter = parameters.len();
                    parameters.push(value);
                    Entry::Bound {
                        root,
                        header,
                        parameter,
                    }
                }
                _ => {
                    let mut ids: Vec<_> = candidates.iter().map(|c| c.0).collect();
                    ids.sort_unstable();
                    Entry::Ambiguous(ids)
                }
            };
            by_name.insert(name.into(), entry);
        }
        Ok(Self {
            parameters,
            by_name,
        })
    }

    fn resolve(&self, name: &str) -> Result<(&Parameter, usize, usize), Error> {
        match self.by_name.get(name) {
            Some(Entry::Bound {
                root,
                header,
                parameter,
            }) => Ok((&self.parameters[*parameter], *root, *header)),
            Some(Entry::Ambiguous(ids)) => Err(Error::Ambiguous {
                name: name.into(),
                roots: ids.clone(),
            }),
            None => Err(Error::Missing(name.into())),
        }
    }
}

impl Reader {
    #[spec(
        "Expose every header under its original name. Use compose to exclude assets or unrelated entries. Check selected parameter types without resolving shards."
    )]
    pub fn open(container: Container, snapshot: crate::Snapshot) -> Result<Self, Error> {
        let selections: Vec<_> = container
            .headers()
            .iter()
            .map(|h| Selection {
                root: 0,
                original: h.name.clone(),
                exposed: h.name.clone(),
                supplemental: false,
            })
            .collect();
        Self::compose(vec![container], &selections, snapshot)
    }

    #[spec(
        "Bind only the supplied selections. Reject duplicate primary names after renaming. A primary shadows all supplements. A broken primary never falls back to a supplement.",
        "Check each surviving root and original. Several supplements for a missing primary stay ambiguous until requested. Keep them out of enumeration. Never choose by input order.",
        "Preserve each original header and root independently, even across equal names, shard IDs, byte offsets or checksums."
    )]
    pub fn compose(
        roots: Vec<Container>,
        selections: &[Selection],
        snapshot: crate::Snapshot,
    ) -> Result<Self, Error> {
        let headers: Vec<_> = roots.iter().map(Container::headers).collect();
        let bindings = Bindings::select(&headers, selections, snapshot.generation)?;
        Ok(Self {
            snapshot,
            roots,
            bindings,
            cache: None,
        })
    }

    #[spec("Return unambiguous parameters in ascending exposed name order.")]
    pub fn parameters(&self) -> &[Parameter] {
        &self.bindings.parameters
    }

    #[spec(
        "Resolve the exposed name exactly. A collision cannot become an implicit optional parameter."
    )]
    pub fn parameter(&self, name: &str) -> Result<&Parameter, Error> {
        self.bindings.resolve(name).map(|entry| entry.0)
    }

    pub(super) fn source(&self, name: &str) -> Result<(&Container, &Header), Error> {
        let (_, root, header) = self.bindings.resolve(name)?;
        let container = &self.roots[root];
        Ok((container, &container.headers()[header]))
    }

    #[spec(
        "Return the original root's opaque metadata after selection. Metadata cannot reinterpret a parameter."
    )]
    pub fn metadata(&self, name: &str) -> Result<Option<&[u8]>, Error> {
        let (root, _) = self.source(name)?;
        Ok(root.manifest().metadata.as_deref())
    }

    #[spec(
        "Expose the original typed content declaration for model binding. A checksum alone cannot distinguish reshapes. This declaration proves neither payload integrity nor compatibility of cached state."
    )]
    pub fn content(&self, name: &str) -> Result<Content<'_>, Error> {
        let (_, h) = self.source(name)?;
        Ok(Content {
            shape: &h.shape,
            ty: &h.ty,
            layout: h.layout.as_ref(),
            decoded_bytes: h.decoded_bytes().map_err(Error::Source)?,
            xxh3: h.xxh3,
        })
    }
}

#[cfg(test)]
mod tests;
