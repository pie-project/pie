//! A checked tensor graph bound to an immutable set of weight sources.
#![forbid(unsafe_code)]
#![cfg_attr(feature = "draft", allow(dead_code, unused_variables))]

mod binding;
#[cfg(feature = "poem")]
pub mod poem;

use spec_macros::{sketch, spec};
use std::sync::Arc;
use tensor_ir::Graph;
use weights::Sources;

pub struct Model {
    graph: Arc<Graph>,
    sources: Arc<dyn Sources>,
    identity: Identity,
}

/// Opaque evidence of the effective computation and its static bindings.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Identity(String);

#[derive(Debug)]
pub enum Error {
    Source(weights::Error),
    Mismatch(String),
    ChangedSnapshot,
    #[cfg(feature = "poem")]
    Definition(poem::Error),
}

impl Model {
    #[spec(
        "The supplied graph is the complete startup selection. Check every declared parameter against one immutable snapshot. Neither extra keys nor missing keys can change the graph.",
        "Open without reading payloads or consulting a device, tokenizer or runtime. A model grants no access to a caller and promises no target support."
    )]
    pub fn new(graph: Graph, sources: Arc<dyn Sources>) -> Result<Self, Error> {
        let snapshot = sources.snapshot();
        Self::bind(graph, sources, snapshot)
    }

    fn bind(
        graph: Graph,
        sources: Arc<dyn Sources>,
        snapshot: weights::Snapshot,
    ) -> Result<Self, Error> {
        binding::check(&graph.definition().parameters, sources.as_ref())?;
        let identity = Identity::derive(&graph, snapshot);
        if sources.snapshot() != snapshot {
            return Err(Error::ChangedSnapshot);
        }
        Ok(Self {
            graph: Arc::new(graph),
            sources,
            identity,
        })
    }

    #[cfg(feature = "poem")]
    pub fn from_poem(
        definition: poem::Definition<'_>,
        sources: Arc<dyn Sources>,
    ) -> Result<Self, Error> {
        let snapshot = sources.snapshot();
        let graph = poem::record(definition, sources.as_ref()).map_err(Error::Definition)?;
        Self::bind(graph, sources, snapshot)
    }

    pub fn identity(&self) -> &Identity {
        &self.identity
    }
    pub fn graph(&self) -> &Arc<Graph> {
        &self.graph
    }
    pub fn sources(&self) -> &Arc<dyn Sources> {
        &self.sources
    }
}

impl Identity {
    #[spec(
        "Derive identity from the checked graph including guards, numeric rules and effects, plus the effective parameter names, types, owner and immutable versions. Scope evidence to its issuing authority. Never accept a caller label or fall back to a model name.",
        "A storage address, repack or frontend spelling cannot change logical equality. Use the snapshot as a conservative boundary when equivalence across generations is unknown. A model match alone cannot authorize state reuse."
    )]
    fn derive(graph: &Graph, snapshot: weights::Snapshot) -> Self {
        sketch!(
            "Use the graph’s ordered parameters and source authority. Keep request inputs and state history outside the model."
        )
    }
}
