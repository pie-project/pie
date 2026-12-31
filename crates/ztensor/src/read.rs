use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::error::{Error, Result, Rule};
use crate::format::cbor::Value;
use crate::format::validate;
use crate::format::{Blocks, Digest, DigestAlgorithm, Hasher, Manifest, Plane, Shard, Term};
use crate::provide::catalog::{Catalog, Entry, Location, Payload};
use crate::provide::store::{Store, StoreId};
use crate::vocab::Vocabulary;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Caps {
    pub map: bool,
    pub locate: bool,
    pub evict: bool,
    pub verify: bool,
    pub alignment: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Verified {
    Digest,
    NoDigest,
}

impl Verified {
    pub fn is_checked(self) -> bool {
        self == Verified::Digest
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Provenance<'a> {
    Root(&'a Manifest),
    DataShard,
    Projection,
}

impl<'a> Provenance<'a> {
    pub fn as_root(self) -> Option<&'a Manifest> {
        match self {
            Provenance::Root(manifest) => Some(manifest),
            _ => None,
        }
    }
}

pub trait ShardResolver {
    fn resolve(&self, name: &str, shard: &Shard) -> Result<PathBuf>;
}

impl<F: Fn(&str, &Shard) -> Result<PathBuf>> ShardResolver for F {
    fn resolve(&self, name: &str, shard: &Shard) -> Result<PathBuf> {
        self(name, shard)
    }
}

pub fn positional(root: impl AsRef<Path>) -> impl ShardResolver + 'static {
    let root = root.as_ref();
    let dir = root.parent().unwrap_or(Path::new(".")).to_path_buf();
    let stem = root
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "model".to_string());
    move |name: &str, _: &Shard| Ok(dir.join(format!("{stem}-{name}.zt")))
}

pub fn cas(store: impl AsRef<Path>) -> impl ShardResolver + 'static {
    let store = store.as_ref().to_path_buf();
    move |_: &str, shard: &Shard| {
        Ok(store
            .join("blobs")
            .join(&shard.digest.algorithm)
            .join(shard.digest.hex()))
    }
}

type DigestCache = std::sync::Mutex<HashMap<(u64, DigestAlgorithm), BTreeMap<Vec<u8>, PathBuf>>>;

pub struct DirectoryResolver {
    by_size: BTreeMap<u64, Vec<PathBuf>>,
    digests: DigestCache,
}

impl DirectoryResolver {
    pub fn scan(dir: impl AsRef<Path>) -> Result<Self> {
        let mut by_size: BTreeMap<u64, Vec<PathBuf>> = BTreeMap::new();
        for entry in std::fs::read_dir(dir.as_ref())? {
            let entry = entry?;
            let path = entry.path();
            if path.extension().is_some_and(|e| e == "zt") {
                if let Ok(meta) = entry.metadata() {
                    by_size.entry(meta.len()).or_default().push(path);
                }
            }
        }
        for paths in by_size.values_mut() {
            paths.sort();
        }
        Ok(Self {
            by_size,
            digests: Default::default(),
        })
    }
}

impl ShardResolver for DirectoryResolver {
    fn resolve(&self, name: &str, shard: &Shard) -> Result<PathBuf> {
        let algo = shard.digest.algorithm()?;
        let mut cache = self.digests.lock().expect("digests lock poisoned");
        let bucket = cache.entry((shard.size, algo)).or_insert_with(|| {
            let mut found = BTreeMap::new();
            for path in self.by_size.get(&shard.size).into_iter().flatten() {
                if let Ok(id) = shard_identity(path, algo) {
                    found.entry(id.digest.value).or_insert_with(|| path.clone());
                }
            }
            found
        });
        bucket.get(&shard.digest.value).cloned().ok_or_else(|| {
            Error::NotFound(format!(
                "shard {name:?} ({} bytes, {}) is not in the scanned directory",
                shard.size, shard.digest
            ))
        })
    }
}

pub struct Options {
    vocab: Option<Arc<Vocabulary>>,
    resolver: Option<Box<dyn ShardResolver>>,
    map: bool,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            vocab: None,
            resolver: None,
            map: true,
        }
    }
}

impl Options {
    pub fn vocabulary(mut self, vocab: &Vocabulary) -> Self {
        self.vocab = Some(Arc::new(vocab.clone()));
        self
    }

    pub fn resolver(mut self, resolver: impl ShardResolver + 'static) -> Self {
        self.resolver = Some(Box::new(resolver));
        self
    }

    pub fn map(mut self, map: bool) -> Self {
        self.map = map;
        self
    }

    pub(crate) fn vocabulary_arc(&self) -> Arc<Vocabulary> {
        self.vocab.clone().unwrap_or_else(Vocabulary::shared)
    }

    fn open_store(&self, path: &Path, format: &'static str) -> Result<Store> {
        if self.map {
            Store::map(path, format)
        } else {
            Store::index(path, format)
        }
    }

    pub fn open(self, path: impl AsRef<Path>) -> Result<Source> {
        let path = path.as_ref();
        let root = self.open_store(path, "zt")?;
        self.open_root(path, root)
    }

    pub fn from_memory(
        self,
        name: impl AsRef<Path>,
        bytes: impl Into<crate::memfs::Chunks>,
    ) -> Result<Source> {
        let name = name.as_ref();
        let root = Store::from_memory(name, bytes, "zt");
        self.open_root(name, root)
    }

    fn open_root(self, path: &Path, root: Store) -> Result<Source> {
        let vocab = self.vocabulary_arc();
        let parsed = validate::store(&root, &vocab)?;
        let root = root.with_occupied(parsed.occupied);

        let Some((manifest, _)) = parsed.manifest else {
            return Ok(Source {
                stores: vec![root],
                catalog: Catalog::new(),
                stated: Vec::new(),
                manifest: None,
                data_shard: true,
                clashed: BTreeMap::new(),
                vocab,
            });
        };

        let mut stores = vec![root];
        let mut store_of: BTreeMap<&str, StoreId> = BTreeMap::new();

        let default;
        let resolver: &dyn ShardResolver = match &self.resolver {
            Some(r) => r.as_ref(),
            None => {
                default = positional(path);
                &default
            }
        };

        for (name, shard) in &manifest.shards {
            let shard_path = resolver.resolve(name, shard)?;
            let store = self.open_store(&shard_path, "zt")?;
            if store.len() != shard.size {
                return Err(Error::reject(
                    Rule::ShardIdentity,
                    format!(
                        "shard {name:?}: {} is {} bytes, the root expects {}",
                        shard_path.display(),
                        store.len(),
                        shard.size
                    ),
                ));
            }
            let parsed = validate::store(&store, &vocab)
                .map_err(|e| Error::reject(Rule::ShardIdentity, format!("shard {name:?}: {e}")))?;
            store_of.insert(name.as_str(), StoreId(stores.len() as u32));
            stores.push(store.with_occupied(parsed.occupied));
        }

        let catalog = resolve_manifest(&manifest, &store_of)?;
        Ok(Source {
            stores,
            catalog,
            stated: Vec::new(),
            manifest: Some(manifest),
            data_shard: false,
            clashed: BTreeMap::new(),
            vocab,
        })
    }

    pub fn open_all(self, paths: &[impl AsRef<Path>]) -> Result<Source> {
        let vocab = self.vocabulary_arc();
        let mut sources = Vec::with_capacity(paths.len());
        for path in paths {
            let opts = Options {
                vocab: Some(vocab.clone()),
                resolver: None,
                map: self.map,
            };
            sources.push(opts.open(path.as_ref())?);
        }
        Source::merge(sources)
    }

    pub fn from_parts(self, stores: Vec<Store>, catalog: Catalog) -> Result<Source> {
        for (name, entry) in catalog.iter() {
            if entry.store().0 as usize >= stores.len() {
                return Err(Error::InvalidInput(format!(
                    "{name:?} addresses store {} of {}",
                    entry.store(),
                    stores.len()
                )));
            }
        }
        Ok(Source {
            stores,
            catalog,
            stated: Vec::new(),
            manifest: None,
            data_shard: false,
            clashed: BTreeMap::new(),
            vocab: self.vocabulary_arc(),
        })
    }
}

fn resolve_manifest(manifest: &Manifest, store_of: &BTreeMap<&str, StoreId>) -> Result<Catalog> {
    let mut catalog = Catalog::new();
    catalog.set_attributes(manifest.attributes.clone());
    for (name, obj) in &manifest.objects {
        let blob = &obj.blob;
        let store = match &blob.shard {
            None => StoreId(0),
            Some(s) => *store_of.get(s.as_str()).ok_or_else(|| {
                Error::reject(
                    Rule::ShardRef,
                    format!("{name:?}: shard {s:?} not resolved"),
                )
            })?,
        };
        let at = Location {
            store,
            offset: blob.offset,
            len: blob.length,
        };
        let payload = match &blob.encoding {
            None => Payload::At(at),
            Some(encoding) => Payload::Encoded {
                at,
                encoding: encoding.clone(),
                decoded_len: blob.decoded_size(),
            },
        };
        catalog.insert(
            name.clone(),
            Entry {
                shape: obj.shape.clone(),
                term: obj.term.clone(),
                layout: obj.layout.clone(),
                attributes: obj.attributes.clone(),
                payload,
                digest: blob.digest.clone(),
                blocks: blob.blocks.clone(),
            },
        );
    }
    Ok(catalog)
}

pub struct Source {
    stores: Vec<Store>,
    catalog: Catalog,
    /// What each store states of itself, by its id, where the source joins
    /// several that state apart (a pipeline's components, each its own
    /// file's attributes); empty where every store states the catalog's.
    stated: Vec<Option<Value>>,
    manifest: Option<Manifest>,
    data_shard: bool,
    /// Names two containers beside the model both hold
    /// ([`Source::beside`]), each with the refusal a read of it meets.
    clashed: BTreeMap<String, String>,
    vocab: Arc<Vocabulary>,
}

impl std::fmt::Debug for Source {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Source")
            .field("stores", &self.stores.len())
            .field("tensors", &self.catalog.len())
            .field("data_shard", &self.data_shard)
            .finish()
    }
}

impl Source {
    pub fn open(path: impl AsRef<Path>) -> Result<Source> {
        Options::default().open(path)
    }

    pub fn open_all(paths: &[impl AsRef<Path>]) -> Result<Source> {
        Options::default().open_all(paths)
    }

    pub fn from_memory(
        name: impl AsRef<Path>,
        bytes: impl Into<crate::memfs::Chunks>,
    ) -> Result<Source> {
        Options::default().from_memory(name, bytes)
    }

    pub fn options() -> Options {
        Options::default()
    }

    pub fn from_parts(stores: Vec<Store>, catalog: Catalog) -> Result<Source> {
        Options::default().from_parts(stores, catalog)
    }

    pub fn under(self, prefix: &str) -> Result<Source> {
        if prefix.is_empty() {
            return Ok(self);
        }
        self.renamed(|name| format!("{prefix}{name}"))
    }

    /// This source with each tensor under the name `f` gives it; refused
    /// where two would share one.
    pub fn renamed(self, f: impl Fn(&str) -> String) -> Result<Source> {
        let Source {
            stores,
            catalog,
            stated,
            data_shard,
            clashed,
            vocab,
            ..
        } = self;
        Ok(Source {
            stores,
            catalog: catalog.renamed(&f)?,
            stated,
            manifest: None,
            data_shard,
            clashed: (clashed.into_iter())
                .map(|(name, why)| (f(&name), why))
                .collect(),
            vocab,
        })
    }

    /// This source holding of its tensors those `keeps` answers for alone.
    #[must_use]
    pub fn keeping(mut self, keeps: impl Fn(&str) -> bool) -> Source {
        self.catalog.retain(&keeps);
        self.clashed.retain(|name, _| keeps(name));
        self
    }

    /// `model` with the containers `beside` it (sidecars a user writes next
    /// to a release) for the names the model does not hold: the model wins
    /// a name it shares with one, and a name two of them hold is left out,
    /// refused by [`Source::tensor`] naming both files only where it is read.
    pub fn beside(model: Source, beside: Vec<Source>) -> Result<Source> {
        let mut out = model;
        let mut from: BTreeMap<String, PathBuf> = BTreeMap::new();
        for source in beside {
            let base = out.stores.len() as u32;
            let Source {
                stores: mut part_stores,
                mut catalog,
                ..
            } = source;
            if !out.stated.is_empty() {
                out.stated
                    .extend(std::iter::repeat_n(None, part_stores.len()));
            }
            catalog.rebase(|id| StoreId(id.0 + base));
            out.stores.append(&mut part_stores);
            for (name, entry) in catalog.into_iter_sorted() {
                let here = out.stores[entry.store().0 as usize].path().to_path_buf();
                if out.clashed.contains_key(&name) {
                    continue;
                }
                if let Some(there) = from.get(&name) {
                    out.catalog.remove(&name);
                    let why = format!(
                        "tensor {name:?} is in both {} and {}",
                        there.display(),
                        here.display()
                    );
                    out.clashed.insert(name, why);
                    continue;
                }
                if out.catalog.contains(&name) {
                    continue;
                }
                from.insert(name.clone(), here);
                out.catalog.insert(name, entry);
            }
        }
        Ok(out)
    }

    pub fn merge(sources: Vec<Source>) -> Result<Source> {
        let vocab = sources
            .first()
            .map(|s| s.vocab.clone())
            .unwrap_or_else(Vocabulary::shared);
        let mut stores: Vec<Store> = Vec::new();
        let mut merged = Catalog::new();
        let mut attributes: Option<Value> = None;
        let mut stated: Vec<Option<Value>> = Vec::new();

        for source in sources {
            let base = stores.len() as u32;
            let Source {
                stores: mut part_stores,
                mut catalog,
                stated: part_stated,
                ..
            } = source;
            if part_stated.is_empty() {
                stated.extend(std::iter::repeat_n(
                    catalog.attributes().cloned(),
                    part_stores.len(),
                ));
            } else {
                stated.extend(part_stated);
            }
            catalog.rebase(|id| StoreId(id.0 + base));
            if attributes.is_none() {
                attributes = catalog.attributes().cloned();
            }
            stores.append(&mut part_stores);
            for (name, entry) in catalog.into_iter_sorted() {
                if let Some(previous) = merged.get(&name) {
                    let here = stores[entry.store().0 as usize].path();
                    let there = stores[previous.store().0 as usize].path();
                    return Err(Error::reject(
                        Rule::NameCollision,
                        format!(
                            "tensor {name:?} is in both {} and {}",
                            there.display(),
                            here.display()
                        ),
                    ));
                }
                merged.insert(name, entry);
            }
        }
        merged.set_attributes(attributes);
        Ok(Source {
            stores,
            catalog: merged,
            stated,
            manifest: None,
            data_shard: false,
            clashed: BTreeMap::new(),
            vocab,
        })
    }

    /// This source with the top-level attribute `key` set to `value`, in place
    /// of any it held.
    #[must_use]
    pub fn with_attribute(mut self, key: &str, value: Value) -> Source {
        let mut entries = match self.catalog.attributes() {
            Some(Value::Map(entries)) => entries.clone(),
            _ => Vec::new(),
        };
        entries.retain(|(k, _)| k.as_text() != Some(key));
        entries.push((Value::Text(key.to_string()), value));
        self.catalog.set_attributes(Some(Value::Map(entries)));
        self
    }

    pub fn len(&self) -> usize {
        self.catalog.len()
    }

    pub fn is_empty(&self) -> bool {
        self.catalog.is_empty()
    }

    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.catalog.names()
    }

    pub fn tensors(&self) -> impl Iterator<Item = Tensor<'_>> {
        self.catalog.iter().map(|(name, entry)| Tensor {
            src: self,
            name,
            entry,
        })
    }

    pub fn tensor(&self, name: &str) -> Result<Tensor<'_>> {
        if let Some(why) = self.clashed.get(name) {
            return Err(Error::reject(Rule::NameCollision, why.clone()));
        }
        self.get(name)
            .ok_or_else(|| Error::NotFound(format!("tensor {name:?}")))
    }

    pub fn get(&self, name: &str) -> Option<Tensor<'_>> {
        let (name, entry) = self.catalog.get_key_value(name)?;
        Some(Tensor {
            src: self,
            name,
            entry,
        })
    }

    pub fn attributes(&self) -> Option<&Value> {
        self.catalog.attributes()
    }

    /// The attributes the file holding the tensor `name` states of itself:
    /// its component's own, where the source joins several (two stating one
    /// key apart each keep theirs); `None` where it holds no such tensor or
    /// its file states none.
    pub fn attributes_of(&self, name: &str) -> Option<&Value> {
        let store = self.catalog.get(name)?.store();
        if self.stated.is_empty() {
            return self.catalog.attributes();
        }
        self.stated.get(store.0 as usize)?.as_ref()
    }

    pub fn provenance(&self) -> Provenance<'_> {
        match (&self.manifest, self.data_shard) {
            (Some(manifest), _) => Provenance::Root(manifest),
            (None, true) => Provenance::DataShard,
            (None, false) => Provenance::Projection,
        }
    }

    pub fn stores(&self) -> &[Store] {
        &self.stores
    }

    pub fn store(&self, id: StoreId) -> &Store {
        &self.stores[id.0 as usize]
    }

    pub fn verify_shards(&self) -> Result<()> {
        let Some(manifest) = &self.manifest else {
            return Ok(());
        };
        if self.stores.len() != manifest.shards.len() + 1 {
            return Err(Error::reject(
                Rule::ShardIdentity,
                format!(
                    "{} shards resolved for a table of {}",
                    self.stores.len().saturating_sub(1),
                    manifest.shards.len()
                ),
            ));
        }
        for (position, (name, shard)) in manifest.shards.iter().enumerate() {
            let store = &self.stores[position + 1];
            if hash_store(store, shard.digest.algorithm()?)? != shard.digest {
                return Err(Error::reject(
                    Rule::ShardIdentity,
                    format!("shard {name:?}: digest mismatch"),
                ));
            }
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy)]
pub struct Tensor<'a> {
    src: &'a Source,
    name: &'a str,
    entry: &'a Entry,
}

impl<'a> Tensor<'a> {
    pub fn name(&self) -> &'a str {
        self.name
    }

    pub fn shape(&self) -> &'a [u64] {
        &self.entry.shape
    }

    pub fn term(&self) -> Option<&'a Term> {
        self.entry.term.as_ref()
    }

    pub fn layout(&self) -> Option<&'a str> {
        self.entry.layout.as_deref()
    }

    pub fn attributes(&self) -> Option<&'a Value> {
        self.entry.attributes.as_ref()
    }

    pub fn num_elements(&self) -> Result<u64> {
        self.entry.num_elements()
    }

    pub fn planes(&self) -> Result<Vec<Plane>> {
        self.entry.planes()
    }

    pub fn digest(&self) -> Option<&'a Digest> {
        self.entry.digest.as_ref()
    }

    pub fn blocks(&self) -> Option<&'a Blocks> {
        self.entry.blocks.as_ref()
    }

    pub fn nbytes(&self) -> u64 {
        self.entry.payload.decoded_len()
    }

    pub fn payload(&self) -> &'a Payload {
        &self.entry.payload
    }

    pub fn store(&self) -> &'a Store {
        self.src.store(self.entry.payload.store())
    }

    pub fn entry(&self) -> &'a Entry {
        self.entry
    }

    fn addressable(&self) -> Option<Location> {
        self.entry.payload.location()
    }

    fn mappable(&self) -> Option<Location> {
        let at = self.addressable()?;
        self.src
            .store(at.store)
            .is_contiguous(at.offset, at.len)
            .then_some(at)
    }

    fn evictable(&self) -> Option<Location> {
        if !cfg!(unix) {
            return None;
        }
        let at = self.mappable()?;
        self.src
            .store(at.store)
            .page_exclusive(at.offset, at.len)
            .then_some(at)
    }

    pub fn caps(&self) -> Caps {
        Caps {
            map: self.mappable().is_some(),
            locate: self.addressable().is_some(),
            evict: self.evictable().is_some(),
            verify: self.entry.digest.is_some(),
            alignment: self.addressable().map(|at| at.alignment()).unwrap_or(1),
        }
    }

    pub fn locate(&self) -> Result<Location> {
        self.addressable().ok_or_else(|| {
            Error::Unsupported(format!(
                "{:?} has no address; its bytes are {}",
                self.name,
                self.shape_of_payload()
            ))
        })
    }

    pub fn map(&self) -> Result<&'a [u8]> {
        let Some(at) = self.mappable() else {
            let detail = if let Some(at) = self.addressable() {
                if self.src.store(at.store).is_mapped() {
                    "it lies across two chunks of a memory mount".to_string()
                } else {
                    "its file was opened without mapping".to_string()
                }
            } else {
                format!("its bytes are {}", self.shape_of_payload())
            };
            return Err(Error::Unsupported(format!(
                "{:?}: no zero-copy view; {detail}",
                self.name
            )));
        };
        match self.src.store(at.store).slice(at.offset, at.len)? {
            Some(Cow::Borrowed(bytes)) => Ok(bytes),
            _ => unreachable!("a contiguous window of a mapped store is borrowed"),
        }
    }

    pub fn bytes(&self) -> Result<Cow<'a, [u8]>> {
        match &self.entry.payload {
            Payload::At(at) => {
                let store = self.src.store(at.store);
                match store.slice(at.offset, at.len)? {
                    Some(slice) => Ok(slice),
                    None => Ok(Cow::Owned(store.read(at.offset, at.len)?)),
                }
            }
            Payload::Encoded {
                at,
                encoding,
                decoded_len,
            } => {
                let stored = self.src.store(at.store).read(at.offset, at.len)?;
                let profile = self.src.vocab.encoding(encoding).ok_or_else(|| {
                    Error::Unsupported(format!(
                        "{:?}: encoding profile {encoding:?} is not registered",
                        self.name
                    ))
                })?;
                Ok(Cow::Owned(profile.decode(&stored, *decoded_len)?))
            }
            Payload::Opaque {
                store,
                key,
                decoded_len,
            } => {
                let store = self.src.store(*store);
                let decoder = store.decoder().ok_or_else(|| {
                    Error::Unsupported(format!(
                        "{:?}: opaque payload with no decoder attached",
                        self.name
                    ))
                })?;
                Ok(Cow::Owned(decoder.decode(*key, *decoded_len)?))
            }
        }
    }

    pub fn verify(&self) -> Result<Verified> {
        let canonical = self.entry.layout.is_none();
        if self.entry.digest.is_none() && !canonical {
            return Ok(Verified::NoDigest);
        }
        let bytes = self.bytes()?;
        if let (true, Some(term)) = (canonical, &self.entry.term) {
            term.check_bytes(&self.entry.shape, &bytes)
                .map_err(|e| e.at(self.name))?;
        }
        match &self.entry.digest {
            None => Ok(Verified::NoDigest),
            Some(digest) => {
                if !digest.matches(&bytes)? {
                    return Err(Error::reject(
                        Rule::Digest,
                        format!("digest mismatch for {:?}", self.name),
                    ));
                }
                Ok(Verified::Digest)
            }
        }
    }

    fn stated(&self) -> Result<(&'a Blocks, DigestAlgorithm)> {
        match (&self.entry.blocks, &self.entry.digest) {
            (Some(blocks), Some(digest)) => Ok((blocks, digest.algorithm()?)),
            _ => Err(Error::Unsupported(format!(
                "{:?} carries no block digests",
                self.name
            ))),
        }
    }

    /// Page `nth` of its blocks' digests as the file holds it, checked
    /// against the manifest where `check`: one checked before need not be
    /// again.
    pub fn digest_page(&self, nth: u64, check: bool) -> Result<Cow<'a, [u8]>> {
        let (blocks, algorithm) = self.stated()?;
        let (at, stated) = blocks
            .page(nth, self.nbytes())
            .ok_or_else(|| Error::NotFound(format!("{:?}: digest page {nth}", self.name)))?;
        let (store, len) = (self.store(), at.end - at.start);
        let page = match store.slice(at.start, len)? {
            Some(page) => page,
            None => Cow::Owned(store.read(at.start, len)?),
        };
        if check && algorithm.digest(&page).value != stated {
            return Err(Error::reject(
                Rule::Digest,
                format!(
                    "page {nth} of the block digests of {:?} (bytes {}..{} of the file) is not \
                     what the manifest states",
                    self.name, at.start, at.end
                ),
            ));
        }
        Ok(page)
    }

    pub fn verify_block(&self, which: u64, bytes: &[u8]) -> Result<()> {
        let (blocks, algorithm) = self.stated()?;
        let span = blocks
            .span(which, self.nbytes())
            .ok_or_else(|| Error::NotFound(format!("{:?}: block {which}", self.name)))?;
        let (page, within) = blocks.place(which);
        let page = self.digest_page(page, true)?;
        if bytes.len() as u64 != span.end - span.start {
            return Err(Error::InvalidInput(format!(
                "{:?}: block {which} is {} bytes, {} given",
                self.name,
                span.end - span.start,
                bytes.len()
            )));
        }
        if algorithm.digest(bytes).value != page[within] {
            return Err(Error::reject(
                Rule::Digest,
                format!("digest mismatch for {:?} block {which}", self.name),
            ));
        }
        Ok(())
    }

    pub fn prefetch(&self) -> Result<()> {
        let Some(at) = self.mappable() else {
            return Ok(());
        };
        self.src.store(at.store).prefetch(at.offset, at.len)
    }

    pub fn evict(&self) -> Result<()> {
        let at = self.evictable().ok_or_else(|| {
            Error::Unsupported(format!(
                "{:?}: not evictable; {}",
                self.name,
                if !cfg!(unix) {
                    "dropping page cache is a unix facility"
                } else if self.store().is_memory() {
                    "its bytes are an in-memory mount, not a page cache"
                } else if self.mappable().is_some() {
                    "it shares an OS page with another blob"
                } else {
                    "its bytes are not a mapped range"
                }
            ))
        })?;
        self.src.store(at.store).evict(at.offset, at.len)
    }

    fn shape_of_payload(&self) -> &'static str {
        match &self.entry.payload {
            Payload::At(_) => "a raw range",
            Payload::Encoded { .. } => "stored under an encoding profile",
            Payload::Opaque { .. } => "produced by the format's own reader",
        }
    }
}

pub fn shard_identity(path: impl AsRef<Path>, algo: DigestAlgorithm) -> Result<Shard> {
    let store = Store::index(path.as_ref(), "zt")?;
    validate::store(&store, &Vocabulary::shared())?;
    Ok(Shard {
        size: store.len(),
        digest: hash_store(&store, algo)?,
    })
}

fn hash_store(store: &Store, algo: DigestAlgorithm) -> Result<Digest> {
    let mut hasher = Hasher::new(algo);
    let mut at = 0u64;
    while at < store.len() {
        let n = (store.len() - at).min(1 << 20);
        hasher.update(&store.read(at, n)?);
        at += n;
    }
    Ok(hasher.finish())
}

pub fn manifest_of(path: impl AsRef<Path>) -> Result<Option<Manifest>> {
    let store = Store::index(path.as_ref(), "zt")?;
    let parsed = validate::store(&store, &Vocabulary::shared())?;
    Ok(parsed.manifest.map(|(manifest, _)| manifest))
}

pub fn canonical_violations(path: impl AsRef<Path>) -> Result<Vec<String>> {
    let store = Store::index(path.as_ref(), "zt")?;
    let Some((manifest, placement)) = validate::store(&store, &Vocabulary::shared())?.manifest
    else {
        return Ok(vec![
            "rule 1: a data shard carries no manifest, so it is not a canonical model".into(),
        ]);
    };
    Ok(validate::canonical_violations(&manifest, &placement))
}
