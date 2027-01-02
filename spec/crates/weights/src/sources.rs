//! Planning sees declarations only. Execution pins one owner's generation.
use crate::Error;
use spec_macros::spec;
use std::{future::Future, ops::Range, pin::Pin};
use tensor::{Layout, Slice, TensorType, parameter::Parameter};

#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct Snapshot {
    pub owner: u64,
    pub generation: u64,
}

#[derive(Clone, Debug, Eq, PartialEq, Hash)]
pub struct SourceId {
    pub rank: u32,
    pub storage: u64,
    pub key: String,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Reachability {
    Any,
    Ranks(Vec<u32>),
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum Location {
    File,
    Host,
    Device,
}

#[derive(Clone, Debug, Eq, PartialEq)]
#[spec(
    "A logical parameter can be split, pre-fused or replicated. Each piece maps one original box to a box of a local image. Keep local group origins even across short tails. Expose fused Q, K and V as separate logical keys over the shared image. Use static pieces and strides for interleaving. Each piece preserves its original factor grid.",
    "Only certified equal replicas in one snapshot are alternatives. A provider attests or checks agreement and readiness before use. A non-invertible training conversion cannot supply the original values."
)]
pub struct Input {
    pub parameter: Parameter,
    pub pieces: Vec<Piece>,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub struct Piece {
    pub logical: Slice,
    pub local: Slice,
    pub image: TensorType,
    pub layout: Layout,
    pub source: SourceId,
    pub location: Location,
    /// Applies to this snapshot. Recheck actual access at submission.
    pub reachable: Reachability,
    pub size: u64,
    pub stored: Range<u64>,
    pub decoded_bytes: u64,
    pub read_scratch: u64,
    pub format: String,
}

#[spec(
    "Describe exact keys and immutable metadata without reading payloads. Scope every rank and storage ID to the snapshot. Reject duplicate or ambiguous keys, inconsistent pieces, invalid shapes, overflow and out-of-bounds ranges.",
    "Keep decoded coordinates distinct from stored byte offsets. The format fixes frame boundaries, packing, codec revision and verification costs. Reject an unknown mapping or an unbounded read."
)]
pub trait Schema: Send + Sync {
    fn snapshot(&self) -> Snapshot;
    fn describe(&self, name: &str) -> Result<Input, Error>;
}

#[spec(
    "Only execution resolves pinned handles. Host reads return exactly the verified decoded range. An asynchronous provider can implement fetch alone. A device-only provider supplies handles through the caller's resource binding and requires no host readback.",
    "The provider verifies covering blocks and any data-dependent indices before use. Static plans never follow unchecked offsets. A missing CSR entry is logical zero."
)]
pub trait Sources: Schema {
    fn read(&self, id: &SourceId, decoded: Range<u64>) -> Result<Vec<u8>, Error> {
        Err(Error::Unavailable(id.key.clone()))
    }
    fn fetch<'a>(
        &'a self,
        id: &'a SourceId,
        decoded: Range<u64>,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<u8>, Error>> + 'a>> {
        Box::pin(async move { self.read(id, decoded) })
    }
}

#[cfg(feature = "ztensor")]
impl Schema for crate::Reader {
    fn snapshot(&self) -> Snapshot {
        self.snapshot
    }
    fn describe(&self, name: &str) -> Result<Input, Error> {
        let parameter = self.parameter(name)?;
        let (root, header) = self.source(name)?;
        spec_macros::sketch!(
            "Use the exposed key, original root and shard. Host reads can stage to any rank. Project the admitted header into checked pieces, including covering-read bounds."
        )
    }
}

#[cfg(feature = "ztensor")]
impl crate::Reader {
    fn check_source(&self, id: &SourceId) -> Result<(), Error> {
        if self
            .describe(&id.key)?
            .pieces
            .iter()
            .any(|p| &p.source == id)
        {
            Ok(())
        } else {
            Err(Error::SourceChanged(id.key.clone()))
        }
    }
}

#[cfg(feature = "ztensor")]
impl Sources for crate::Reader {
    fn read(&self, id: &SourceId, decoded: Range<u64>) -> Result<Vec<u8>, Error> {
        self.check_source(id)?;
        let (root, header) = self.source(&id.key)?;
        root.read(&header.name, decoded).map_err(Error::Source)
    }
    fn fetch<'a>(
        &'a self,
        id: &'a SourceId,
        decoded: Range<u64>,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<u8>, Error>> + 'a>> {
        Box::pin(async move {
            self.check_source(id)?;
            let (root, header) = self.source(&id.key)?;
            root.tensor(&header.name)
                .map_err(Error::Source)?
                .read_async(decoded)
                .await
                .map_err(Error::Source)
        })
    }
}
