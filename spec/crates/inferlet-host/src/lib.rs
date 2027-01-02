//! Runs WebAssembly guests on native hosts and in browsers, and checks access to host services.

#![cfg_attr(feature = "draft", allow(dead_code, unused_variables))]

use spec_macros::{sketch, spec};

use std::sync::Arc;
use tensor_dsl::Program;
use tensor_ir::Graph;

#[cfg(all(feature = "grammar", not(feature = "tokenizer")))]
compile_error!("Host grammar requires an explicit tokenizer handle");
#[cfg(any(
    feature = "media-image",
    feature = "media-video",
    feature = "media-audio"
))]
pub mod resources;
#[cfg(feature = "tokenizer")]
pub mod text;

pub enum Fit {
    Whole,
    Splittable,
    Impossible,
}

pub struct Grants {
    pub owner: u64,
    pub operations: Vec<String>,
    pub compile_limit: u64,
    pub cache_bytes: u64,
}
pub struct Invocation {
    pub graph: u64,
    pub inputs: Vec<(u32, u64)>,
    pub options: Vec<(u32, u64)>,
    pub positions: Vec<(u32, Vec<u64>)>,
    pub state: Vec<u64>,
    pub channels: Vec<(u32, u64)>,
    pub outputs: Vec<(u32, std::ops::Range<u64>)>,
}
pub enum Edit {
    Fork,
    Truncate(u64),
    Select { parents: Vec<u64>, indices: u64 },
    Discard,
}
pub enum Error {
    Cancelled,
    ProviderFailure(String),
    Invalid,
    Rejected { index: usize },
    MissingSet,
    IncompleteSet,
    CorruptSet,
    UnsupportedText(String),
    Denied,
    Unsupported { signature: String, target: String },
    Unavailable,
    Limit,
    Closed,
    Uncertain,
}

#[spec(
    "The server binds services to one authenticated guest. Guest data cannot select another owner."
)]
pub trait Services {
    /// Only names authorized for this service and guest. No payload reads.
    fn weight_sets(&self) -> Vec<String>;
    /// Return the exact local table names and bytes from one pinned snapshot.
    fn read_set(&self, name: &str) -> impl Future<Output = Result<Vec<(String, Vec<u8>)>, Error>>;
    /// Static graph constraints only. Some data-dependent calls cannot be decided by shape.
    fn fits(
        &self,
        graph: u64,
        shapes: &[(u32, Vec<u64>)],
    ) -> impl Future<Output = Result<Fit, Error>>;
    fn register(&self, graph: Arc<Graph>) -> impl Future<Output = Result<u64, Error>>;
    fn invoke(&self, call: Invocation) -> impl Future<Output = Result<Vec<u64>, Error>>;
    fn edit(&self, state: u64, operation: Edit) -> impl Future<Output = Result<Vec<u64>, Error>>;
}

pub struct Host {
    #[cfg(feature = "grammar")]
    pub grammar_limits: grammar::Limits,
    #[cfg(any(
        feature = "media-image",
        feature = "media-video",
        feature = "media-audio"
    ))]
    pub media: Option<Arc<resources::Service>>,
}

#[spec(
    "Only the host understands Wasmtime resources. Each guest store has its own limits, handles and grants."
)]
pub struct Guest<S: Services> {
    services: S,
    grants: Grants,
    #[cfg(any(
        feature = "media-image",
        feature = "media-video",
        feature = "media-audio"
    ))]
    media: Option<Arc<resources::Service>>,
}

impl Host {
    #[spec("Use the supplied component. No process registry, model scan or implicit warmup guest.")]
    pub async fn instantiate<S: Services>(
        &self,
        component: &[u8],
        services: S,
        grants: Grants,
    ) -> Result<Guest<S>, Error> {
        sketch!(
            "Retain the supplied optional instance services. Create an isolated Wasmtime store and link only authorized services. Keep WASI and browser machinery internal."
        )
    }
}

impl<S: Services> Guest<S> {
    #[spec(
        "Decode and check guest programs and enforce compilation and cache limits per guest, including on reuse.",
        "Derive effects from the decoded body and reject discrepancies. Check stage, declared model outputs, typed ports, channel order, capacity and owner rights. Reject opaque KernelCall. Decode directly to the same checked Graph as a model.",
        "For legacy guests, order prologue, descriptor and epilogue. Only the host inserts the descriptor. Take embed_tokens, positions and slots. Peek embed_indptr, kv_len, readout, attn_mask, fold and parents.",
        "Bind output reads to declared epilogue results. Limit prologue sinks to granted attn_page_mask and minference_sparse inputs. Reject legacy lora sinks, guest parameter declarations and attempts to change model bindings. Check each requested effect even with no tensor result."
    )]
    pub async fn register(&self, program: Program) -> Result<u64, Error> {
        sketch!(
            "Reject unknown encodings and forbidden effects. Check the tensor graph before handing it to the bound service."
        )
    }

    #[spec(
        "Resolve every state, parent and selection tensor in this store and check rights again on use."
    )]
    pub async fn edit(&self, state: u64, operation: Edit) -> Result<Vec<u64>, Error> {
        sketch!(
            "Validate all handles, await the authorized edit and install the returned resources in this store."
        )
    }

    #[spec(
        "Only the guest suspends while awaiting a result. Recheck grants and store-local channel handles even for cached graphs."
    )]
    pub async fn invoke(&self, request: Invocation) -> Result<Vec<u64>, Error> {
        sketch!(
            "Resolve store-local handles, await the service and install authorized result handles in this same store."
        )
    }
}

#[cfg(feature = "web")]
#[spec(
    "Browser execution uses the embedding application's platform hooks. Keep guest stores independent."
)]
pub fn attach(host: &Host, platform: &impl web::Platform) {
    sketch!("Bind browser tasks, timers and WASI support without changing another host's grants.")
}
