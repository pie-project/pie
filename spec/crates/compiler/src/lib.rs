//! Pure compilation from logical calls and an explicit target to an inert program.
#![cfg_attr(feature = "draft", allow(dead_code, unused_variables))]
mod cost;
mod placement;
mod planning;
#[cfg(feature = "portable")]
mod portable;
pub mod registry;
mod rings;
pub mod shape;
mod specialize;

use batch::Batch;
use program::{Entry, Program};
use spec_macros::{sketch, spec};
pub use specialize::{Analysis, Context, Loaded, Proposal, load, specialize};
use std::sync::Arc;
use target::Target;
use tensor::TensorType;
use topology::Exchange;

pub enum Error {
    Invalid(String),
    MissingPeerFacts,
    WorkspaceLimit,
    InvalidProjection,
    Unsupported {
        operation: String,
        inputs: Vec<TensorType>,
        outputs: Vec<TensorType>,
        target: String,
    },
    Emission(String),
}

/// The shard supplies an explicit ceiling for one rank. This is part of the program cache key.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Constraints {
    pub workspace_bytes: u64,
}

impl Constraints {
    pub fn permits(&self, bounds: &program::ResourceBounds) -> bool {
        bounds.temporary_bytes <= self.workspace_bytes
    }
}

/// Explicit operator restrictions also apply to offline experiments.
#[derive(Default)]
pub struct Options {
    pub excluded: Vec<target::Revision>,
}

/// One frozen instance. A profile only influences physical ranking.
pub struct Compiler {
    registry: registry::Registry,
    installed: Arc<[Entry]>,
    options: Options,
    profile: Option<Arc<profile::Profile>>,
}

pub struct Support {
    pub inputs: Vec<(u32, TensorType)>,
    pub state_layouts: Vec<(u32, tensor::Layout)>,
    pub weights: Vec<program::Weight>,
    pub fixed_program: bool,
    pub hints: batch::Hints,
}

impl Compiler {
    pub fn new(registry: registry::Registry, installed: Arc<[Entry]>, options: Options) -> Self {
        Self {
            registry,
            installed,
            options,
            profile: None,
        }
    }

    /// The application has already matched the machine and deployment.
    /// Two devices with identical Target values may have very different rates.
    pub fn with_profile(mut self, profile: Arc<profile::Profile>) -> Self {
        self.profile = Some(profile);
        self
    }

    fn tuning(&self, target: &Target) -> Option<&profile::Profile> {
        self.profile.as_deref()?.for_target(target)
    }

    #[spec(
        "Check supported paths and layouts at load without enumerating future shapes. Match canonical types and each operation independently. A projection fixes every source coordinate before choosing its storage."
    )]
    pub fn inspect(
        &self,
        analysis: &Analysis,
        target: &Target,
        constraints: Constraints,
    ) -> Result<Support, Error> {
        sketch!(
            "Intersect logical options with guaranteed implementations. Preserve exact revisions. Respect exclusions and the workspace ceiling. Exclude unproved paths and keep live capacity separate. Optionally suggest a row count from estimated padding, launches and space left for retained state. Never enumerate or time batches for this hint."
        )
    }

    #[spec(
        "Loaded fixes the graph, topology and rank. Identical explicit inputs and frozen settings give the same choices. Never probe a driver, run a workload, read live capacity or accept native build feedback.",
        "Reuse only under compatible target, registry, options, resource ceiling and effective tuning revision. No profile, timing or file is required, even on a cold miss. An incompatible observation is a miss. Never benchmark, refit or update a snapshot.",
        "Keep caller mapping, original sources and evidence with this attempt. Reuse immutable programs under their checked assumptions. The shard independently validates specialization and each attempt before binding."
    )]
    pub fn compile(
        &self,
        loaded: &Loaded,
        batch: &Batch,
        peers: &[Exchange],
        target: &Target,
        constraints: Constraints,
    ) -> Result<(Arc<Program>, Proposal), Error> {
        let proposal = loaded.specialize(batch, peers)?;
        let program = planning::lower(
            self,
            &proposal.graph,
            &proposal.weights,
            &proposal.routes,
            target,
            constraints,
        )?;
        planning::check(
            self,
            &proposal.graph,
            &proposal.weights,
            &proposal.routes,
            target,
            constraints,
            &program,
        )?;
        Ok((program, proposal))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn missing_or_incompatible_tuning_is_a_normal_cold_start() {
        let mut target = Target {
            driver: None,
            toolchain: None,
            libraries: vec![],
            installed: vec![],
            architecture: target::Architecture::Cpu(target::cpu::Target::Aarch64 {
                neon: true,
                dot_product: false,
                bf16: false,
                sve_bits: None,
            }),
        };
        let baseline = Compiler::new(
            registry::Registry::default(),
            Arc::from([]),
            Options::default(),
        );
        assert!(baseline.tuning(&target).is_none());
        let snapshot = profile::Profile {
            target: target.clone(),
            provenance: profile::Provenance {
                schema: profile::SCHEMA,
                source: "fixture".into(),
                machine: target::Revision {
                    name: "test-board".into(),
                    revision: "1".into(),
                },
                revision: target::Revision {
                    name: "cpu".into(),
                    revision: "1".into(),
                },
            },
            common: Default::default(),
            platform: profile::Platform::Cpu {
                vector_widths: vec![],
            },
        };
        let tuned = baseline.with_profile(Arc::new(snapshot));
        assert!(tuned.tuning(&target).is_some());
        target.toolchain = Some(target::Revision {
            name: "jit".into(),
            revision: "2".into(),
        });
        assert!(tuned.tuning(&target).is_none());
    }
}
