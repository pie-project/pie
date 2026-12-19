use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::ops::Range;

pub use ztensor::DigestAlgorithm;
use ztensor::format::cbor::Value;
use ztensor::{Manifest, Object};

use crate::error::Error;
use crate::file::meta::META_PREFIX;
pub use crate::term::{MMA_TILED, plane_name};

pub const PROFILE: &str = "pie.serving/1";

pub const PROFILE_FAMILY: &str = "pie.serving/";

pub const LAYOUT_REVISION: u64 = 1;

pub const BLOCK_BYTES: u64 = 64 << 20;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Stamp {
    pub serving: String,
    pub backend: String,
    pub deployment: String,
    pub layout_revision: u64,
    pub adapters_zeroed: bool,
    /// The planes the artifact stores in an order of their own (a joined
    /// `[gate | up]` weight interleaved for the kernel that reads it), as
    /// `name=order` by name, `;` between (`poem_ir::stored_layouts`); empty
    /// where every plane lies as the checkpoint lays it. An artifact written
    /// before an order was stated states none, so a load that stores one
    /// refuses it rather than reading its rows in the wrong order.
    pub layouts: String,
    /// The model package the deployment is of, by name.
    pub package: String,
    /// The package's digest at import; a later edit serves, and `pie model
    /// import` writes the artifact again.
    pub package_digest: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Field {
    Serving,
    Backend,
    Deployment,
    LayoutRevision,
    AdaptersZeroed,
    Layouts,
    Package,
    PackageDigest,
}

impl Field {
    #[must_use]
    pub fn key(self) -> &'static str {
        match self {
            Field::Serving => PROFILE,
            Field::Backend => "backend",
            Field::Deployment => "deployment",
            Field::LayoutRevision => "layout_revision",
            Field::AdaptersZeroed => "adapters_zeroed",
            Field::Layouts => "layouts",
            Field::Package => "package",
            Field::PackageDigest => "package_digest",
        }
    }

    /// What an artifact is for, which a load must match; the package fields say
    /// where it came from.
    #[must_use]
    pub fn identity() -> &'static [Field] {
        &[
            Field::Serving,
            Field::Backend,
            Field::Deployment,
            Field::LayoutRevision,
            Field::AdaptersZeroed,
            Field::Layouts,
        ]
    }
}

impl fmt::Display for Field {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.key())
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Mismatch {
    pub field: Field,
    pub artifact: String,
    pub deployment: String,
}

impl Mismatch {
    #[must_use]
    pub fn refuse(&self, artifact: &str) -> String {
        format!(
            "checkpoint: the serving artifact {artifact:?} states {} {:?} and this \
             deployment is {:?}. This file is how this machine holds the model, not a \
             cache of a boot, so nothing here rewrites it and nothing here deletes it — \
             run `{}` to write it again from the checkpoint this load names.",
            self.field,
            self.artifact,
            self.deployment,
            rebuild(None),
        )
    }
}

fn is_shard_suffix(rest: &str) -> bool {
    if rest.is_empty() {
        return false;
    }
    if rest.bytes().all(|b| b.is_ascii_digit()) {
        return true;
    }
    rest.split_once("of").is_some_and(|(a, b)| {
        !a.is_empty()
            && !b.is_empty()
            && a.bytes().all(|c| c.is_ascii_digit())
            && b.bytes().all(|c| c.is_ascii_digit())
    })
}

/// A deployment's name without its `-kv-{kv}`, `-yarn{f}`, `-tp{n}`, `-ep{n}`,
/// `-pp{n}`, or projected `-pp{s}of{p}`/`-tp{r}of{t}`/`-ep{r}of{e}` segments:
/// a single canonical `.zt` serving artifact serves every parallelism topology
/// via zero-copy / 2D-strided `TensorRecipe` slicing (Rev 7 §2.3).
fn without_kv(name: &str) -> String {
    let mut s = name;
    loop {
        let mut stripped = false;
        for tag in ["-ep", "-tp", "-pp"] {
            if let Some((head, suffix)) = s.rsplit_once(tag)
                && is_shard_suffix(suffix)
            {
                s = head;
                stripped = true;
            }
        }
        if !stripped {
            break;
        }
    }
    match s.find("-kv-") {
        Some(at) => {
            let rest = &s[at + "-kv-".len()..];
            let tail = rest.find('-').map_or("", |end| &rest[end..]);
            // Nor does a YaRN stretch (`-yarn{f}`): it turns the rotation, no
            // plane.
            let tail = match tail.strip_prefix("-yarn") {
                Some(after) => {
                    let digits = after.bytes().take_while(u8::is_ascii_digit).count();
                    if digits > 0 { &after[digits..] } else { tail }
                }
                None => tail,
            };
            format!("{}{tail}", &s[..at])
        }
        None => s.to_string(),
    }
}

impl fmt::Display for Mismatch {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} is {:?} in the artifact and {:?} in this deployment",
            self.field, self.artifact, self.deployment
        )
    }
}

#[must_use]
pub fn rebuild(source: Option<&str>) -> String {
    match source {
        Some(source) => format!("ztensor import --force {source}"),
        None => "ztensor import --force <this deployment's checkpoint>".to_string(),
    }
}

impl Stamp {
    #[must_use]
    pub fn encode(&self) -> Value {
        Value::Map(vec![(
            text(PROFILE),
            Value::Map(vec![
                (text(Field::Backend.key()), text(&self.backend)),
                (text(Field::Deployment.key()), text(&self.deployment)),
                (
                    text(Field::LayoutRevision.key()),
                    Value::Uint(self.layout_revision),
                ),
                (
                    text(Field::AdaptersZeroed.key()),
                    Value::Bool(self.adapters_zeroed),
                ),
                (text(Field::Layouts.key()), text(&self.layouts)),
                (text(Field::Package.key()), text(&self.package)),
                (text(Field::PackageDigest.key()), text(&self.package_digest)),
            ]),
        )])
    }

    #[must_use]
    pub fn of(backend: &str, deployment: &str) -> Stamp {
        Stamp {
            serving: PROFILE.to_string(),
            backend: backend.to_string(),
            deployment: deployment.to_string(),
            layout_revision: LAYOUT_REVISION,
            adapters_zeroed: true,
            layouts: String::new(),
            package: String::new(),
            package_digest: String::new(),
        }
    }

    /// The stamp of a deployment storing the planes `layouts` names in
    /// orders of their own ([`Stamp::layouts`]).
    #[must_use]
    pub fn with_layouts(mut self, layouts: &str) -> Stamp {
        self.layouts = layouts.to_string();
        self
    }

    #[must_use]
    pub fn with_package(mut self, package: &str, digest: &str) -> Stamp {
        self.package = package.to_string();
        self.package_digest = digest.to_string();
        self
    }

    pub fn decode(attributes: &Value) -> Result<Stamp, Error> {
        let Some(attributes) = attributes.get(PROFILE) else {
            return Err(match stated_profile(attributes) {
                Some(stated) => Error::Unsupported(format!(
                    "the serving artifact states {stated:?} and this build implements \
                     {PROFILE:?}; re-import it rather than repairing it"
                )),
                None => Error::Checkpoint(format!(
                    "this file carries no {PROFILE:?} attribute, so it is an ordinary \
                     checkpoint rather than a serving artifact; {}",
                    rebuild(None),
                )),
            });
        };
        let adapters_zeroed = match attributes.get(Field::AdaptersZeroed.key()) {
            Some(Value::Bool(it)) => *it,
            Some(_) => return Err(malformed(Field::AdaptersZeroed, "is not a boolean")),
            None => return Err(missing(Field::AdaptersZeroed)),
        };
        if !adapters_zeroed {
            return Err(malformed(
                Field::AdaptersZeroed,
                "is false, so a restore would seat an adapter's contents as though they \
                 were a weight",
            ));
        }
        Ok(Stamp {
            serving: PROFILE.to_string(),
            backend: required_text(attributes, Field::Backend)?.to_string(),
            deployment: required_text(attributes, Field::Deployment)?.to_string(),
            layout_revision: required_uint(attributes, Field::LayoutRevision)?,
            adapters_zeroed,
            layouts: optional_text(attributes, Field::Layouts),
            package: optional_text(attributes, Field::Package),
            package_digest: optional_text(attributes, Field::PackageDigest),
        })
    }

    pub fn check(&self, deployment: &Stamp) -> Result<(), Mismatch> {
        for field in Field::identity() {
            let (artifact, wanted) = (self.say(*field), deployment.say(*field));
            // The kv a deployment caches at is the config's to choose: no
            // plane of the artifact depends on it.
            let same = match field {
                Field::Deployment => without_kv(&artifact) == without_kv(&wanted),
                _ => artifact == wanted,
            };
            if !same {
                return Err(Mismatch {
                    field: *field,
                    artifact,
                    deployment: wanted,
                });
            }
        }
        Ok(())
    }

    #[must_use]
    pub fn say(&self, field: Field) -> String {
        match field {
            Field::Serving => self.serving.clone(),
            Field::Backend => self.backend.clone(),
            Field::Deployment => self.deployment.clone(),
            Field::LayoutRevision => self.layout_revision.to_string(),
            Field::AdaptersZeroed => self.adapters_zeroed.to_string(),
            Field::Layouts => self.layouts.clone(),
            Field::Package => self.package.clone(),
            Field::PackageDigest => self.package_digest.clone(),
        }
    }
}

struct MmaTiled;

impl ztensor::vocab::Layout for MmaTiled {
    fn id(&self) -> &str {
        MMA_TILED
    }

    fn validate(&self, name: &str, obj: &Object) -> Result<(), ztensor::Error> {
        let fail = |detail: String| {
            Err(ztensor::Error::reject(
                ztensor::Rule::LayoutRule,
                format!("{name:?}: {detail}"),
            ))
        };
        let Some(term) = &obj.term else {
            return fail(format!("{MMA_TILED} requires a type"));
        };
        let attr = |key: &str| obj.attributes.as_ref()?.get(key)?.as_u64();
        if attr("band") != Some(u64::from(dtype::TILED_BAND))
            || attr("step") != Some(u64::from(dtype::TILED_STEP))
        {
            return fail(format!(
                "{MMA_TILED} requires band {} and step {}",
                dtype::TILED_BAND,
                dtype::TILED_STEP
            ));
        }
        let [rows, cols] = obj.shape[..] else {
            return fail(format!("{MMA_TILED} tiles a rank-2 weight"));
        };
        if rows % u64::from(dtype::TILED_BAND) != 0 || cols % u64::from(dtype::TILED_STEP) != 0 {
            return fail(format!(
                "{MMA_TILED} holds {rows}×{cols}, which is not whole bands by whole steps"
            ));
        }
        let expected = term.canonical_size(&obj.shape)?;
        if obj.blob.decoded_size() != expected {
            return Err(ztensor::Error::reject(
                ztensor::Rule::Size,
                format!(
                    "{name:?}: decoded size {} != the {expected} its padded shape and type require",
                    obj.blob.decoded_size()
                ),
            ));
        }
        Ok(())
    }
}

#[must_use]
pub fn vocabulary() -> ztensor::Vocabulary {
    ztensor::Vocabulary::standard().with_layout(MmaTiled)
}

#[derive(Debug, Clone, Copy)]
pub struct Blocks<'a> {
    algorithm: DigestAlgorithm,
    blocks: &'a ztensor::Blocks,
    size: u64,
}

impl<'a> Blocks<'a> {
    pub fn of(name: &str, object: &'a Object) -> Result<Blocks<'a>, Error> {
        let Some(digest) = &object.blob.digest else {
            return Err(Error::Checkpoint(format!(
                "{name:?} carries no digest, so its blocks cannot be checked"
            )));
        };
        let algorithm = digest.algorithm().map_err(Error::from)?;
        let Some(blocks) = &object.blob.blocks else {
            return Err(Error::Checkpoint(format!(
                "{name:?} states no block digests, so no prefix of it can be verified \
                 without hashing the rest"
            )));
        };
        Ok(Blocks {
            algorithm,
            blocks,
            size: object.blob.decoded_size(),
        })
    }

    #[must_use]
    pub fn algorithm(&self) -> DigestAlgorithm {
        self.algorithm
    }

    #[must_use]
    pub fn block_bytes(&self) -> u64 {
        self.blocks.size
    }

    #[must_use]
    pub fn size(&self) -> u64 {
        self.size
    }

    #[must_use]
    pub fn count(&self) -> u64 {
        self.blocks.digests.len() as u64
    }

    #[must_use]
    pub fn digest(&self, which: u64) -> Option<&'a [u8]> {
        self.blocks
            .digests
            .get(usize::try_from(which).ok()?)
            .map(Vec::as_slice)
    }

    #[must_use]
    pub fn span(&self, which: u64) -> Option<Range<u64>> {
        self.blocks.span(which, self.size)
    }

    pub fn iter(&self) -> impl Iterator<Item = (Range<u64>, &'a [u8])> + '_ {
        (0..self.count()).filter_map(|which| Some((self.span(which)?, self.digest(which)?)))
    }
}

pub enum Digesting {
    Xxh3(Box<xxhash_rust::xxh3::Xxh3>),
    Sha256(Box<sha2::Sha256>),
}

impl Digesting {
    #[must_use]
    pub fn new(algorithm: DigestAlgorithm) -> Digesting {
        match algorithm {
            DigestAlgorithm::Xxh3 => Digesting::Xxh3(Box::default()),
            DigestAlgorithm::Sha256 => {
                Digesting::Sha256(Box::new(<sha2::Sha256 as sha2::Digest>::new()))
            }
        }
    }

    pub fn update(&mut self, bytes: &[u8]) {
        match self {
            Digesting::Xxh3(h) => h.update(bytes),
            Digesting::Sha256(h) => sha2::Digest::update(h.as_mut(), bytes),
        }
    }

    #[must_use]
    pub fn finish(self) -> Vec<u8> {
        match self {
            Digesting::Xxh3(h) => h.digest().to_be_bytes().to_vec(),
            Digesting::Sha256(h) => sha2::Digest::finalize(*h).to_vec(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Span<'a> {
    pub object: &'a str,
    pub shard: Option<&'a str>,
    pub offset: u64,
    pub length: u64,
}

impl Span<'_> {
    #[must_use]
    pub fn end(&self) -> u64 {
        self.offset.saturating_add(self.length)
    }
}

#[must_use]
pub fn is_serving(name: &str) -> bool {
    !name.starts_with(META_PREFIX)
}

#[must_use]
pub fn sequence(manifest: &Manifest) -> Vec<&str> {
    spans(manifest)
        .into_iter()
        .map(|span| span.object)
        .collect()
}

#[must_use]
pub fn spans(manifest: &Manifest) -> Vec<Span<'_>> {
    let shards: BTreeMap<&str, usize> = manifest
        .shards
        .keys()
        .enumerate()
        .map(|(at, name)| (name.as_str(), at + 1))
        .collect();
    let mut out: Vec<(usize, u64, Span<'_>)> = manifest
        .objects
        .iter()
        .filter(|(name, _)| is_serving(name))
        .map(|(name, object)| {
            let shard = object.blob.shard.as_deref();
            let index = shard.map_or(0, |it| shards.get(it).copied().unwrap_or(usize::MAX));
            (
                index,
                object.blob.offset,
                Span {
                    object: name.as_str(),
                    shard,
                    offset: object.blob.offset,
                    length: object.blob.length,
                },
            )
        })
        .collect();
    out.sort_unstable_by_key(|(index, offset, span)| (*index, *offset, span.object));
    out.into_iter().map(|(_, _, span)| span).collect()
}

#[must_use]
pub fn alignment(spans: &[Span<'_>]) -> u64 {
    let mut gcd = 0u64;
    for span in spans {
        gcd = gcd_of(gcd, span.offset);
    }
    if gcd == 0 {
        return 0;
    }
    1u64 << gcd.trailing_zeros()
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Fault {
    Gap {
        after: String,
        at: u64,
        before: String,
        starts: u64,
    },
    Overlap {
        held: String,
        upto: u64,
        by: String,
        starts: u64,
    },
}

impl fmt::Display for Fault {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Fault::Gap {
                after,
                at,
                before,
                starts,
            } => write!(
                f,
                "leaves a gap in its payload run: {after} ends at byte {at} and {before} \
                 starts at {starts}, and the bytes between belong to no serving object, so \
                 the run is not one read"
            ),
            Fault::Overlap {
                held,
                upto,
                by,
                starts,
            } => write!(
                f,
                "overlaps in its payload run: {held} runs to byte {upto} and {by} starts \
                 at {starts}, which is inside it without being the same span, so two \
                 objects claim one stretch of bytes"
            ),
        }
    }
}

#[must_use]
pub fn tiling_fault(spans: &[Span<'_>], align: u64) -> Option<Fault> {
    let step = align.max(1);
    let mut seen: BTreeSet<(Option<&str>, u64, u64)> = BTreeSet::new();
    let mut reached: Option<(&Span<'_>, u64)> = None;
    for span in spans {
        let key = (span.shard, span.offset, span.length);
        if seen.contains(&key) {
            continue;
        }
        if let Some((previous, at)) = reached
            && previous.shard == span.shard
        {
            if span.offset < at {
                return Some(Fault::Overlap {
                    held: previous.object.to_string(),
                    upto: at,
                    by: span.object.to_string(),
                    starts: span.offset,
                });
            }
            let padded = at.div_ceil(step).saturating_mul(step);
            if span.offset > padded {
                return Some(Fault::Gap {
                    after: previous.object.to_string(),
                    at: padded,
                    before: span.object.to_string(),
                    starts: span.offset,
                });
            }
        }
        seen.insert(key);
        reached = Some((span, span.end()));
    }
    None
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Name {
    pub slug: String,
    pub deployment: String,
    pub backend: String,
}

impl Name {
    #[must_use]
    pub fn render(&self) -> String {
        format!("{}.{}.{}.zt", self.slug, self.deployment, self.backend)
    }

    pub fn parse(name: &str) -> Result<Name, Error> {
        let bad = |why: &str| Error::Checkpoint(format!("serving artifact name {name:?} {why}"));
        let (rest, extension) = name
            .rsplit_once('.')
            .ok_or_else(|| bad("has no extension"))?;
        if extension != "zt" {
            return Err(bad("does not end in `.zt`"));
        }
        let (rest, backend) = rest
            .rsplit_once('.')
            .ok_or_else(|| bad("names no backend"))?;
        let (slug, deployment) = rest
            .rsplit_once('.')
            .ok_or_else(|| bad("names no deployment"))?;
        for field in [slug, deployment, backend] {
            if !is_field(field) {
                return Err(bad(&format!(
                    "holds the field {field:?}, which is not `[a-z0-9][a-z0-9_-]*`"
                )));
            }
        }
        Ok(Name {
            slug: slug.to_string(),
            deployment: deployment.to_string(),
            backend: backend.to_string(),
        })
    }

    #[must_use]
    pub fn of(stamp: &Stamp, slug: &str) -> Name {
        Name {
            slug: slugify(slug),
            deployment: slugify(&stamp.deployment),
            backend: slugify(&stamp.backend),
        }
    }
}

impl fmt::Display for Name {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.render())
    }
}

#[must_use]
pub fn slugify(id: &str) -> String {
    let mut out = String::with_capacity(id.len());
    for ch in id.chars() {
        match ch {
            '/' => out.push_str("--"),
            'a'..='z' | '0'..='9' | '_' | '-' => out.push(ch),
            'A'..='Z' => out.push(ch.to_ascii_lowercase()),
            _ => out.push('-'),
        }
    }
    let head = |ch: char| ch.is_ascii_lowercase() || ch.is_ascii_digit();
    while !out.is_empty() && !out.starts_with(head) {
        out.remove(0);
    }
    out
}

fn text(s: &str) -> Value {
    Value::Text(s.to_string())
}

fn is_field(field: &str) -> bool {
    let mut chars = field.chars();
    chars
        .next()
        .is_some_and(|ch| ch.is_ascii_lowercase() || ch.is_ascii_digit())
        && chars.all(|ch| ch.is_ascii_lowercase() || ch.is_ascii_digit() || ch == '_' || ch == '-')
}

#[must_use]
pub(crate) fn stated_profile(attributes: &Value) -> Option<&str> {
    let Value::Map(entries) = attributes else {
        return None;
    };
    entries.iter().find_map(|(key, _)| match key {
        Value::Text(key) if key.starts_with(PROFILE_FAMILY) => Some(key.as_str()),
        _ => None,
    })
}

fn missing(field: Field) -> Error {
    Error::Checkpoint(format!(
        "the serving artifact's `{PROFILE}` carries no {field}, which it requires"
    ))
}

fn malformed(field: Field, why: &str) -> Error {
    Error::Checkpoint(format!("the serving artifact's `{PROFILE}` {field} {why}"))
}

fn required_text(attributes: &Value, field: Field) -> Result<&str, Error> {
    match attributes.get(field.key()) {
        Some(Value::Text(it)) => Ok(it),
        Some(_) => Err(malformed(field, "is not text")),
        None => Err(missing(field)),
    }
}

fn optional_text(attributes: &Value, field: Field) -> String {
    match attributes.get(field.key()) {
        Some(Value::Text(it)) => it.clone(),
        _ => String::new(),
    }
}

fn required_uint(attributes: &Value, field: Field) -> Result<u64, Error> {
    match attributes.get(field.key()) {
        Some(Value::Uint(it)) => Ok(*it),
        Some(_) => Err(malformed(field, "is not an unsigned integer")),
        None => Err(missing(field)),
    }
}

fn gcd_of(a: u64, b: u64) -> u64 {
    if b == 0 { a } else { gcd_of(b, a % b) }
}

#[cfg(test)]
mod deployment_words {
    use super::without_kv;

    /// The kv dtype and a YaRN stretch are a config's to choose: an artifact
    /// stamped without them serves a deployment with them.
    #[test]
    fn the_kv_and_a_yarn_stretch_leave_the_planes_alone() {
        let base = without_kv("qwen3-0.6b-bf16-kv-bf16");
        assert_eq!(without_kv("qwen3-0.6b-bf16-kv-e4m3"), base);
        assert_eq!(without_kv("qwen3-0.6b-bf16-kv-bf16-yarn4"), base);
        assert_eq!(without_kv("qwen3-0.6b-bf16-kv-bf16-yarn4-tp2"), base);
        assert_eq!(without_kv("qwen3-0.6b-bf16-kv-bf16-tp2"), base);
        assert_eq!(without_kv("qwen3-0.6b-bf16-kv-bf16-pp2-tp4"), base);
        assert_eq!(
            without_kv("qwen3-30b-a3b-bf16-kv-bf16-ep4"),
            without_kv("qwen3-30b-a3b-bf16-kv-bf16")
        );
    }
}
