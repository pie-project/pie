use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use ztensor::format::cbor::{self, Value};
use ztensor::{Leaf, Plane, Term};

use crate::error::Error;
use crate::file::serve::Pointers;
use crate::layout::Records;
use crate::term::{blob_planes, gguf_name, term_of};
use crate::types::{Encoding, TensorDecl};

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Described {
    pub term: Option<Term>,
    pub layout: Option<String>,
    pub attributes: Option<Value>,
}

pub(crate) fn object_of(decl: &TensorDecl) -> Result<Described, Error> {
    let name = &decl.name;
    if let Encoding::Quant(spec) = &decl.encoding
        && let Some(kind) = gguf_name(spec.scheme)
    {
        let row = ztensor::vocab::gguf::row_of(kind)
            .ok_or_else(|| Error::Internal(format!("gguf type {kind:?} has no registry row")))?;
        return Ok(Described {
            term: row.term(),
            layout: Some(row.layout_id()),
            attributes: Some(cbor::map([
                ("elems_per_block", row.elems_per_block),
                ("block_bytes", row.block_bytes),
            ])),
        });
    }
    let Some(term) = term_of(&decl.encoding) else {
        return Err(Error::Checkpoint(format!(
            "tensor {name}: {:?} has no type this container can state",
            decl.encoding
        )));
    };
    Ok(Described {
        term: Some(term),
        layout: None,
        attributes: None,
    })
}

pub struct Writer {
    writer: Option<ztensor::Writer>,
    open: Option<Open>,
    groups: BTreeMap<String, Group>,
    member_of: BTreeMap<String, String>,
    /// The objects read a few rows here and there.
    by_rows: BTreeSet<String>,
    pointers: Pointers,
    serving: Option<Records>,
}

struct Group {
    planes: Vec<String>,
    /// The object's term where its codes' own type does not state it: a
    /// format whose codes are plain elements, its scales a plane beside
    /// them (block FP8).
    term: Option<ztensor::Term>,
}

struct Open {
    name: String,
    sink: ztensor::Sink,
    planes: Vec<(String, Plane)>,
    cursor: u64,
    at: At,
}

enum At {
    Between { next: usize },
    Inside { plane: usize, written: u64 },
}

fn text_map(entries: &BTreeMap<String, String>) -> Value {
    Value::Map(
        entries
            .iter()
            .map(|(k, v)| (Value::Text(k.clone()), Value::Text(v.clone())))
            .collect(),
    )
}

impl Writer {
    pub fn create(path: &Path, metadata: &BTreeMap<String, String>) -> Result<Self, Error> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).map_err(|err| {
                Error::Checkpoint(format!("cannot create {}: {err}", parent.display()))
            })?;
        }
        Self::opened(path, metadata, None)
    }

    /// An artifact at `path`, naming what `pointers` names.
    pub fn create_serving(
        path: &Path,
        pointers: &Pointers,
        records: Records,
    ) -> Result<Self, Error> {
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent).map_err(|err| {
                Error::Checkpoint(format!("cannot create {}: {err}", parent.display()))
            })?;
        }
        let mut writer = Self::opened(path, &BTreeMap::new(), Some(records))?;
        writer.pointers = pointers.clone();
        Ok(writer)
    }

    fn opened(
        path: &Path,
        metadata: &BTreeMap<String, String>,
        records: Option<Records>,
    ) -> Result<Self, Error> {
        let mut writer = match &records {
            // An artifact's planes sit at the page floor: a backend maps one
            // where it serves the plane as stored.
            Some(_) => ztensor::Writer::options()
                .canonical(false)
                .align(ztensor::format::ALIGN_FLOOR)
                .blocks(crate::BLOCK_BYTES)
                .publish(path)
                .map_err(Error::from)?,
            None => ztensor::Writer::publish(path).map_err(Error::from)?,
        };
        if !metadata.is_empty() {
            writer.set_attributes(text_map(metadata));
        }
        Ok(Self {
            writer: Some(writer),
            open: None,
            groups: BTreeMap::new(),
            member_of: BTreeMap::new(),
            by_rows: BTreeSet::new(),
            pointers: Pointers::default(),
            serving: records,
        })
    }

    pub fn group(
        &mut self,
        object: impl Into<String>,
        planes: impl IntoIterator<Item = String>,
    ) -> Result<(), Error> {
        self.group_as(object, planes, None)
    }

    /// [`Writer::group`], the object typed `term` where its codes' type
    /// does not state its format.
    pub fn group_as(
        &mut self,
        object: impl Into<String>,
        planes: impl IntoIterator<Item = String>,
        term: Option<ztensor::Term>,
    ) -> Result<(), Error> {
        let object = object.into();
        let planes: Vec<String> = planes.into_iter().collect();
        if self.groups.contains_key(&object) {
            return Err(Error::Checkpoint(format!(
                "object {object} was grouped twice"
            )));
        }
        if planes.first() != Some(&object) {
            return Err(Error::Checkpoint(format!(
                "object {object}: the first plane is the object's own codes and must carry \
                 its name, got {:?}",
                planes.first()
            )));
        }
        for plane in &planes {
            if let Some(other) = self.member_of.get(plane) {
                return Err(Error::Checkpoint(format!(
                    "plane {plane} is already a plane of {other}"
                )));
            }
            self.member_of.insert(plane.clone(), object.clone());
        }
        self.groups.insert(object, Group { planes, term });
        Ok(())
    }

    /// Says that the object `object` is read a few rows here and there, so its
    /// blocks are of a page: a row read is checked without the ones far
    /// from it.
    pub fn read_by_rows(&mut self, object: impl Into<String>) {
        self.by_rows.insert(object.into());
    }

    #[must_use]
    pub fn order_key(&self, name: &str) -> (String, usize) {
        match self.member_of.get(name) {
            Some(object) => {
                let at = self.groups[object]
                    .planes
                    .iter()
                    .position(|plane| plane == name)
                    .expect("a member's object lists it");
                (object.clone(), at)
            }
            None => (name.to_string(), 0),
        }
    }

    pub fn begin_tensor(&mut self, decl: &TensorDecl, nbytes: u64) -> Result<(), Error> {
        if let Some(open) = &mut self.open {
            let next = match open.at {
                At::Inside { plane, .. } => {
                    return Err(Error::Checkpoint(format!(
                        "tensor {} was begun while {} is still open",
                        decl.name, open.planes[plane].0
                    )));
                }
                At::Between { next } => next,
            };
            let (expected, plane) = &open.planes[next];
            if decl.name != *expected {
                return Err(Error::Checkpoint(format!(
                    "object {}: plane {expected} is expected next and {} was begun; an \
                     object's planes are added consecutively in canonical order",
                    open.name, decl.name
                )));
            }
            if nbytes != plane.len {
                return Err(Error::Checkpoint(format!(
                    "object {}: plane {expected} is {} bytes under its type and {nbytes} \
                     were declared",
                    open.name, plane.len
                )));
            }
            if term_of(&decl.encoding).as_ref().and_then(Term::leaf) != Some(plane.leaf) {
                return Err(Error::Checkpoint(format!(
                    "object {}: plane {expected} holds `{}` under its type and was declared \
                     {:?}",
                    open.name, plane.leaf, decl.encoding
                )));
            }
            let writer = self.writer.as_mut().expect("writer present");
            pad_to(&mut open.sink, writer, &mut open.cursor, plane.offset)?;
            open.at = At::Inside {
                plane: next,
                written: 0,
            };
            return Ok(());
        }

        if let Some(object) = self.member_of.get(&decl.name).cloned()
            && object != decl.name
        {
            return Err(Error::Checkpoint(format!(
                "plane {} belongs to {object} and was begun before it; an object's \
                 planes follow its codes",
                decl.name
            )));
        }
        let planes = match self.groups.get(&decl.name) {
            Some(group) => group.planes.clone(),
            None => vec![decl.name.clone()],
        };
        let mut described = object_of(decl)?;
        if let Some(term) = self.groups.get(&decl.name).and_then(|g| g.term.clone()) {
            described.term = Some(term);
        }
        let shape: Vec<u64> = decl
            .shape
            .iter()
            .map(|&d| {
                u64::try_from(d).map_err(|_| {
                    Error::Checkpoint(format!("tensor {} has negative extent {d}", decl.name))
                })
            })
            .collect::<Result<_, _>>()?;
        let expected = blob_planes(
            &decl.name,
            described.layout.as_deref(),
            described.term.as_ref(),
            &shape,
            nbytes,
        )?;
        if expected.len() != planes.len() {
            return Err(Error::Checkpoint(format!(
                "object {}: its type has {} planes and {} were grouped ({planes:?}); a \
                 quantized weight's scales and biases are written with its codes",
                decl.name,
                expected.len(),
                planes.len()
            )));
        }
        if expected[0].len != nbytes {
            return Err(Error::Checkpoint(format!(
                "object {}: its codes are {} bytes under its type and {nbytes} were declared",
                decl.name, expected[0].len
            )));
        }
        let total = expected.last().map_or(0, |plane| plane.offset + plane.len);
        let laid: Vec<(String, Plane)> = planes.into_iter().zip(expected).collect();
        let name = decl.name.clone();
        let by_rows = self.by_rows.contains(&name);
        let sink = self
            .writer()
            .stream(&decl.name, move |mut o| {
                o = o.shape(shape);
                if let Some(term) = described.term {
                    o = o.term(term);
                }
                if let Some(layout) = described.layout {
                    o = o.layout(layout);
                }
                if let Some(attributes) = described.attributes {
                    o = o.attributes(attributes);
                }
                if by_rows {
                    o = o.blocks(crate::ROW_BLOCK_BYTES);
                }
                o.length(total)
            })
            .map_err(Error::from)?;
        self.open = Some(Open {
            name,
            sink,
            planes: laid,
            cursor: 0,
            at: At::Inside {
                plane: 0,
                written: 0,
            },
        });
        Ok(())
    }

    pub fn write(&mut self, chunk: &[u8]) -> Result<(), Error> {
        let Some(Open {
            name,
            sink,
            planes,
            cursor,
            at: At::Inside { plane, written },
        }) = &mut self.open
        else {
            return Err(Error::Checkpoint("no tensor is open".into()));
        };
        let (plane_name, plane) = &planes[*plane];
        if *written + chunk.len() as u64 > plane.len {
            return Err(Error::Checkpoint(format!(
                "object {name}: plane {plane_name} was declared {} bytes and has been handed {}",
                plane.len,
                *written + chunk.len() as u64
            )));
        }
        let writer = self.writer.as_mut().expect("writer present");
        sink.write(writer, chunk).map_err(Error::from)?;
        *written += chunk.len() as u64;
        *cursor += chunk.len() as u64;
        Ok(())
    }

    pub fn end_tensor(&mut self) -> Result<(), Error> {
        let Some(open) = &mut self.open else {
            return Err(Error::Checkpoint("no tensor is open".into()));
        };
        let At::Inside { plane, written } = open.at else {
            return Err(Error::Checkpoint("no tensor is open".into()));
        };
        let (name, laid) = &open.planes[plane];
        if written != laid.len {
            return Err(Error::Checkpoint(format!(
                "object {}: plane {name} was declared {} bytes and {written} arrived",
                open.name, laid.len
            )));
        }
        if plane + 1 < open.planes.len() {
            open.at = At::Between { next: plane + 1 };
            return Ok(());
        }
        let open = self.open.take().expect("open");
        let writer = self.writer.as_mut().expect("writer present");
        open.sink.close(writer).map_err(Error::from)
    }

    pub fn add_tensor(&mut self, decl: &TensorDecl, bytes: &[u8]) -> Result<(), Error> {
        self.begin_tensor(decl, bytes.len() as u64)?;
        self.write(bytes)?;
        self.end_tensor()
    }

    /// Adds the object `name` of `bytes`, which the profile `profile`
    /// (`ztensor::vocab::TOKENIZER`, `CONFIG`) names: no tensor of the
    /// model's.
    pub fn add_profiled(&mut self, profile: &str, name: &str, bytes: &[u8]) -> Result<(), Error> {
        self.nothing_open("a profiled object")?;
        let attributes = Value::Map(vec![(
            Value::Text(ztensor::vocab::PROFILE.to_string()),
            Value::Text(profile.to_string()),
        )]);
        self.writer()
            .object(name, |o| {
                o.shape(vec![bytes.len() as u64])
                    .term(Leaf::U8)
                    .attributes(attributes)
                    .bytes(bytes)
            })
            .map_err(Error::from)
    }

    fn nothing_open(&self, what: &str) -> Result<(), Error> {
        if let Some(open) = &self.open {
            let plane = match open.at {
                At::Between { next } | At::Inside { plane: next, .. } => next,
            };
            return Err(Error::Checkpoint(format!(
                "{what} was added while object {} still waits for its plane {}",
                open.name, open.planes[plane].0
            )));
        }
        Ok(())
    }

    pub fn finish(mut self) -> Result<(), Error> {
        self.nothing_open("finish")?;
        let serving = self.serving.take();
        let mut writer = self.writer.take().expect("writer present");
        if serving.is_some() {
            writer.set_attributes(self.pointers.attributes());
        }
        writer.finish().map_err(Error::from)?;
        Ok(())
    }

    fn writer(&mut self) -> &mut ztensor::Writer {
        self.writer.as_mut().expect("writer present")
    }
}

pub(crate) fn pad_to(
    sink: &mut ztensor::Sink,
    writer: &mut ztensor::Writer,
    cursor: &mut u64,
    offset: u64,
) -> Result<(), Error> {
    const ZEROS: [u8; 64] = [0u8; 64];
    while *cursor < offset {
        let n = (offset - *cursor).min(ZEROS.len() as u64) as usize;
        sink.write(writer, &ZEROS[..n]).map_err(Error::from)?;
        *cursor += n as u64;
    }
    Ok(())
}
