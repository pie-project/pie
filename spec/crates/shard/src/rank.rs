//! The shard owns one rank and the correspondence between graph ports and callers.
use crate::storage::Storage;
use batch::{Batch, GraphId, Refusal};
use device::{Device, Prepared};
use spec_macros::spec;
use std::sync::Arc;
use tensor_ir::Graph;
use topology::{Exchange, Rank, Topology};

pub struct RankConfig {
    pub rank: Rank,
    pub topology: Arc<Topology>,
    pub device: Arc<dyn Device>,
    pub compiler: Arc<compiler::Compiler>,
    /// Stable allocation policy for compilation. A live reservation is still required.
    pub constraints: compiler::Constraints,
    pub storage: Storage,
}

pub struct Shard {
    config: RankConfig,
}

pub struct Loaded {
    id: GraphId,
    graph: Arc<Graph>,
    compiler: compiler::Loaded,
    device: std::sync::Weak<dyn Device>,
    // Reuse is optional. Retain one entry here to illustrate the validity conditions.
    evidence: Option<validator::Evidence>,
    support: compiler::Support,
    sources: Option<Arc<dyn weights::Sources>>,
}

pub struct PreparedRank(Box<dyn Prepared>);

impl PreparedRank {
    pub fn exchanges(&self) -> &[device::PeerContract] {
        self.0.exchanges()
    }

    #[spec(
        "Release this rank once the required peers are ready. Preserve partial starts and drain or isolate affected work even when a caller disappears."
    )]
    pub(super) fn submit(self) -> Result<device::Submission, device::SubmissionError> {
        self.0.submit()
    }
}

impl Shard {
    pub fn new(config: RankConfig) -> Self {
        Self { config }
    }

    fn context<'a>(&'a self, id: GraphId, graph: &'a Arc<Graph>) -> validator::Context<'a> {
        validator::Context {
            id,
            graph,
            topology: &self.config.topology,
            rank: self.config.rank,
        }
    }

    #[spec(
        "Validate logical splits, parameter coordinates and peer obligations first. Intersect those limits with device support when advertising the model. Preserve source versions and reject any incompatible layout.",
        "Opening never enumerates future batches or starts a workload. Guest graphs can run without file sources."
    )]
    pub fn load(
        &mut self,
        id: GraphId,
        graph: Arc<Graph>,
        sources: Option<Arc<dyn weights::Sources>>,
    ) -> Result<Loaded, Refusal> {
        let compiler = compiler::load(compiler::Context {
            graph_id: id,
            graph: graph.clone(),
            topology: self.config.topology.clone(),
            rank: self.config.rank,
        })
        .map_err(logical_error)?;
        let a = compiler.analysis();
        validator::analysis(
            &self.context(id, &graph),
            &a.graph,
            &a.limits,
            &a.weights,
            &a.state,
            &a.exchanges,
        )
        .map_err(rejected)?;
        let support = self
            .config
            .compiler
            .inspect(a, &self.config.device.target(), self.config.constraints)
            .map_err(logical_error)?;
        Ok(Loaded {
            id,
            graph,
            compiler,
            device: Arc::downgrade(&self.config.device),
            evidence: None,
            support,
            sources,
        })
    }

    #[spec(
        "Only a checked program with authorized arguments reaches the device. Keep the attempt map for routing results, including late completions. Recheck grants and peer bounds even on replay.",
        "Use the exact compiled program. Never feed a native failure back to compilation. The group coordinates readiness. Reject stale resources or a changed context and release tentative reservations before retry."
    )]
    pub fn prepare(
        &mut self,
        model: &mut Loaded,
        batch: &Batch,
        peers: &[Exchange],
    ) -> Result<(PreparedRank, batch::Mapping), Refusal> {
        if !model.device.ptr_eq(&Arc::downgrade(&self.config.device)) {
            return Err(Refusal::Stale);
        }
        let (program, proposal) = self
            .config
            .compiler
            .compile(
                &model.compiler,
                batch,
                peers,
                &self.config.device.target(),
                self.config.constraints,
            )
            .map_err(logical_error)?;
        let cx = self.context(model.id, &model.graph);
        let evidence = match &model.evidence {
            Some(hit) if hit.applies(&cx, &proposal.graph, &proposal.evidence) => hit,
            _ => model.evidence.insert(
                validator::specialization(&cx, proposal.graph.clone(), proposal.evidence)
                    .map_err(rejected)?,
            ),
        };
        let checked = validator::attempt(
            &cx,
            evidence,
            validator::Attempt {
                candidate: &proposal.graph,
                batch,
                exchange: peers,
                arguments: &proposal.arguments,
                mapping: &proposal.mapping,
                routes: &proposal.routes,
                weights: &proposal.weights,
            },
        )
        .map_err(rejected)?;
        let args = self.config.storage.bind(
            &checked,
            program.interface(),
            model.sources.as_ref(),
            &self.config.device,
        )?;
        let ready = self
            .config
            .device
            .prepare(program, args)
            .map_err(device_error)?;
        Ok((PreparedRank(ready), proposal.mapping))
    }
}

fn logical_error(error: compiler::Error) -> Refusal {
    match error {
        compiler::Error::Unsupported {
            operation,
            inputs,
            outputs,
            target,
        } => Refusal::Unsupported {
            operation,
            inputs,
            outputs,
            target,
        },
        compiler::Error::Emission(reason) => Refusal::Failed(reason),
        compiler::Error::Invalid(reason) => Refusal::Invalid(batch::Invalid(reason)),
        compiler::Error::WorkspaceLimit => Refusal::WorkspaceLimit,
        compiler::Error::MissingPeerFacts => Refusal::Unavailable,
        compiler::Error::InvalidProjection => Refusal::Failed("invalid rank projection".into()),
    }
}

fn rejected(reason: validator::Rejected) -> Refusal {
    match reason {
        validator::Rejected::Stale => Refusal::Stale,
        _ => Refusal::Failed(format!("rank validation failed: {reason:?}")),
    }
}

fn device_error(error: device::Error) -> Refusal {
    match error {
        device::Error::NeedBytes(bytes) => Refusal::NeedsCapacity {
            additional_bytes: bytes,
        },
        device::Error::Build(reason) => Refusal::Build(reason),
        device::Error::Busy => Refusal::Unavailable,
        device::Error::Unsupported {
            operation,
            inputs,
            outputs,
            target,
        } => Refusal::Unsupported {
            operation,
            inputs,
            outputs,
            target,
        },
        device::Error::UnsupportedTransform(id) => {
            Refusal::Failed(format!("unsupported load transform {id:?}"))
        }
        device::Error::CapabilityLost => Refusal::Stale,
        device::Error::InvalidBinding => {
            Refusal::Invalid(batch::Invalid("invalid device binding".into()))
        }
        device::Error::Invalid(reason) => Refusal::Invalid(batch::Invalid(reason)),
        device::Error::Failed(reason) => Refusal::Failed(reason),
    }
}
