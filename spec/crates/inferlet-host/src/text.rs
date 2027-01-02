//! Host side of the optional text resources in the guest ABI.
use super::{Error, Guest, Services};
use spec_macros::{sketch, spec};

#[spec(
    "Handles belong to one live store. Check owner, grant, resource kind and generation on every operation. Drop or store teardown invalidates the handle. A dependent stream retains its immutable codec.",
    "Apply the same rules on native and web hosts. Bound work, outstanding calls, resident bytes and transfer size per guest. Yield during expensive searches or conversions. Cancellation cannot publish partial resources."
)]
pub struct Handle {
    store: u64,
    index: u64,
    generation: u64,
}

impl<S: Services> Guest<S> {
    #[spec(
        "List authorized tokenizer names in deterministic order, including an empty list. Never scan files or validate other sets to open one."
    )]
    pub fn tokenizers(&self) -> Result<Vec<String>, Error> {
        sketch!(
            "Intersect the text service grants with Services::weight_sets. Return no hidden names."
        )
    }

    #[spec(
        "Resolve the exact authorized name. Preserve the name for one or many sets. Never fall back to another. Distinguish disabled service, denied access, missing name, incomplete or corrupt data and transient failure.",
        "Cache complete immutable codecs only inside compatible authority, snapshot, name and rule scopes. Coalesce concurrent opens without sharing guest handles. Recheck grants and charge limits on hits."
    )]
    pub async fn tokenizer(&self, name: &str) -> Result<Handle, Error> {
        sketch!(
            "Read the named set through Services::read_set. Validate tokenizer::Tokenizer::from_weights. Install a fresh opaque handle in this store. Never expose tables directly."
        )
    }

    #[spec(
        "Delegate all vocabulary queries and marked runs to the bound codec. Prefix searches stay here. Provide a private decoder per stream and report invalid IDs without advancing it."
    )]
    pub fn decoder(&self, codec: &Handle, policy: tokenizer::Specials) -> Result<Handle, Error> {
        sketch!("Pin the checked codec, install its decoder and release it on drop.")
    }

    #[cfg(feature = "grammar")]
    #[spec(
        "Compile against the supplied handle and exact output policy. Recheck limits on hits. A source alone cannot select a tokenizer. Cache immutable constraints per compatible host scope only."
    )]
    pub async fn compile(
        &self,
        codec: &Handle,
        source: grammar::Source,
        policy: tokenizer::Specials,
    ) -> Result<Handle, Error> {
        sketch!(
            "Resolve the checked codec and call grammar::compile with this host's limits. Retain its decoding rules through the last dependent resource."
        )
    }

    #[cfg(feature = "grammar")]
    #[spec(
        "Give each request or fork independent matcher and decoder state. Validate history and stop IDs. Preserve the first rejected index across the ABI."
    )]
    pub fn matcher(
        &self,
        constraint: &Handle,
        stops: &[u32],
        history: usize,
    ) -> Result<Handle, Error> {
        sketch!("Install an isolated grammar::Matcher. Never expose parser internals.")
    }

    #[cfg(feature = "grammar")]
    #[spec(
        "Bind an exclusive session slot only on first use. Match the codec, output policy, stops, history and authenticated session thereafter. Reject stale, concurrent or incompatible loans. Keep decoder and parser progress together."
    )]
    pub async fn resume(
        &self,
        slot: &str,
        codec: &Handle,
        policy: tokenizer::Specials,
        stops: &[u32],
        history: usize,
    ) -> Result<Handle, Error> {
        sketch!(
            "Resolve the incoming loan, check quota and install one guest-local handle. Reclaim it on drop or teardown. Record a single confirmed return or fence uncertain progress."
        )
    }
}
