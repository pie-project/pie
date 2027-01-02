//! Independent of optimization. Only this module seals schedules.
use crate::{Contract, Environment, Error, Memory, Schedule, Schema, Slot, Snapshot};
use spec_macros::{sketch, spec};
use std::collections::HashSet;

pub struct VerifiedPlan {
    schedule: Schedule,
    snapshot: Snapshot,
    contract: Contract,
    environment: Environment,
}

impl VerifiedPlan {
    pub fn schedule(&self) -> &Schedule {
        &self.schedule
    }
    pub fn memory(&self) -> Memory {
        self.schedule.memory
    }
    pub fn outputs(&self) -> &[Slot] {
        &self.schedule.slots
    }
    pub fn output(&self, name: &str) -> Option<&Slot> {
        self.outputs().iter().find(|s| s.name == name)
    }
    /// Resolved physical image without decoding the instruction stream.
    pub fn image(&self, name: &str) -> Option<&crate::Allocation> {
        self.schedule.allocations.get(self.output(name)?.buffer)
    }
    pub fn snapshot(&self) -> Snapshot {
        self.snapshot
    }
    pub fn environment(&self) -> &Environment {
        &self.environment
    }

    #[spec(
        "A replacement is a new pinned plan. Require the same owner and structural contract, permitting version substitution only. Recheck all pieces, roles, layouts, bounds and slot constraints against the replacement. Earlier handles retain their generation."
    )]
    pub fn rebind(&self, replacement: &dyn Schema) -> Result<Self, Error> {
        if replacement.snapshot().owner != self.snapshot.owner {
            return Err(Error::SourceChanged("owner".into()));
        }
        sketch!(
            "Substitute the admitted versions and bindings in a copy and validate independently. Refuse structural changes. Never claim that an offset proves a live address."
        )
    }
}

pub(super) fn check_outputs(contract: &Contract, environment: &Environment) -> Result<(), Error> {
    let mut names = HashSet::new();
    for output in &contract.outputs {
        if output.placement.rank != environment.rank {
            return Err(Error::InvalidContract("destination rank".into()));
        }
    }
    for d in contract
        .definitions
        .iter()
        .chain(contract.outputs.iter().map(|o| &o.definition))
    {
        if d.name.is_empty() || !names.insert(&d.name) {
            return Err(Error::InvalidContract("empty or repeated name".into()));
        }
    }
    Ok(())
}

#[spec(
    "Before payload reads or reservation, rederive each demanded image from the original declarations and environment. Match public names bijectively, types, layout, placement and every destination occurrence. Never infer completeness from the union of logical coordinates.",
    "For direct moves compare logical coordinates, encoding fields and byte counts at both ends, even across merged runs. Check actual strided spans and file bounds. For packed moves verify matching records or an authorized repack. Reject unverifiable mappings.",
    "Check each bound tile against max_tile_bytes independently of total scratch. Check each transform against the requested expression and independently trusted operand, effect and scratch rules. Check group boundaries, origins, scale ratios and all companion fields. A typed source chosen incorrectly by the author and numerical kernel correctness remain outside this proof.",
    "Require disjoint complete logical writes after initialization. Zero physical padding, gaps and tails before partial writes. Combine packed fields into complete writes and protect live neighbors. Verify ordered reads, bounds, alignment, overflow, allowed aliases and every parent chain.",
    "Check every final buffer and all of its parents. A streamed slot can use acknowledged staging only until the sink takes ownership. Keep logical zero independent of physical padding.",
    "Reject publication of scratch or a view of it. Persistent and external outputs remain intact after finalization. Count scratch, workspaces, staging and streamed buffers until their last user. Check template invariants once and every binding row, offset, finalization and cross-instance lifetime separately."
)]
pub(super) fn validate(
    candidate: Schedule,
    schema: &dyn Schema,
    contract: &Contract,
    environment: &Environment,
) -> Result<VerifiedPlan, Error> {
    check_outputs(contract, environment)?;
    let mut expected: HashSet<_> = contract
        .outputs
        .iter()
        .map(|o| (&o.definition.name, &o.placement))
        .collect();
    for slot in &candidate.slots {
        if !expected.remove(&(&slot.name, &slot.placement)) {
            return Err(Error::InvalidPlan("unexpected or duplicate output".into()));
        }
    }
    if !expected.is_empty() {
        return Err(Error::InvalidPlan("missing output".into()));
    }
    for slot in &candidate.slots {
        let image = candidate
            .allocations
            .get(slot.buffer)
            .ok_or_else(|| Error::InvalidPlan("unknown output allocation".into()))?;
        if matches!(image.storage, crate::Storage::Scratch) {
            return Err(Error::InvalidPlan("scratch output".into()));
        }
    }
    for block in &candidate.blocks {
        let steps = match block {
            crate::Block::Steps(steps) => steps,
            crate::Block::Template { body, .. } => body,
        };
        for step in steps {
            if let crate::Step::Run { program, links, .. } = step {
                check_actions(program, environment)?;
                let bindings: Vec<_> = links.iter().map(|link| link.binding.clone()).collect();
                if !program.graph.accepts(&bindings) {
                    return Err(Error::InvalidPlan("invalid command binding".into()));
                }
            }
        }
    }
    sketch!(
        "Match every final command, derived effect and link to its original piece or expression. Refuse unrelated effects, channel traffic, private state changes and loss of borrowed storage. Check template substitutions and dynamic upper bounds. Only authorized implementations can realize transforms. Sweep intervals and live ranges independently of lowering. Seal the checked schedule with its original contract, snapshot and environment."
    )
}

fn check_actions(program: &crate::LoadProgram, environment: &Environment) -> Result<(), Error> {
    if !program.graph.acyclic() {
        return Err(Error::InvalidPlan("invalid command edges".into()));
    }
    let mut used = HashSet::new();
    for c in &program.graph.commands {
        let op = c.opcode();
        if op == command::Opcode::Collective || !environment.actions.contains(&op) {
            return Err(Error::Unsupported(format!("weight command {op:?}")));
        }
        if let command::Command::Call { kernel, operands } = c {
            let rule = program
                .transforms
                .get(kernel.0 as usize)
                .ok_or_else(|| Error::InvalidPlan("unknown local transform".into()))?;
            let id = &rule.implementation;
            let mut matches = environment
                .transforms
                .iter()
                .filter(|t| t.implementation == *id);
            let Some(trusted) = matches.next() else {
                return Err(Error::Unsupported(id.name.clone()));
            };
            if id.name.is_empty()
                || id.revision.is_empty()
                || trusted != rule
                || matches.next().is_some()
                || rule.roles.len() != operands.len()
                || !rule
                    .access
                    .iter()
                    .copied()
                    .eq(operands.iter().map(command::Operand::access))
            {
                return Err(Error::InvalidPlan(
                    "ambiguous transform or argument mismatch".into(),
                ));
            }
            used.insert(*kernel);
        }
    }
    if used.len() != program.transforms.len() {
        return Err(Error::InvalidPlan("unused transform".into()));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Definition, DestinationKind, Expr, Input, Output, Placement};
    use dtype::{DType, Scalar};
    use tensor::{Layout, Storage, TensorType};

    struct Unused;
    impl Schema for Unused {
        fn snapshot(&self) -> Snapshot {
            Snapshot {
                owner: 1,
                generation: 1,
            }
        }
        fn describe(&self, _: &str) -> Result<Input, Error> {
            panic!("no source lookup needed")
        }
    }

    #[test]
    fn transform_requires_one_authorized_revision_and_ordered_access() {
        use command::{Access, Command, KernelId, Opcode, Operand, Slot, View};
        let id = crate::TransformId {
            name: "pack".into(),
            revision: "2".into(),
        };
        let graph = command::CommandGraph {
            resources: vec![],
            dependencies: vec![],
            commands: vec![Command::Call {
                kernel: KernelId(0),
                operands: vec![
                    Operand::Read(View::Whole(Slot(0))),
                    Operand::Write(View::Whole(Slot(1))),
                ],
            }],
        };
        let transform = crate::Transform {
            implementation: id,
            access: vec![Access::Read, Access::Write],
            roles: vec!["src".into(), "dst".into()],
            rule: crate::Rule::Repack,
        };
        let plan = crate::LoadProgram {
            graph: graph.into(),
            transforms: vec![transform.clone()],
        };
        let mut env = Environment {
            revision: "test".into(),
            rank: 0,
            alignment: 4,
            actions: vec![Opcode::Call],
            transforms: vec![transform.clone()],
            max_tile_bytes: 16,
            scratch_limit: 0,
        };
        assert!(check_actions(&plan, &env).is_ok());
        let unlinked = crate::LoadProgram {
            graph: plan.graph.clone(),
            transforms: vec![],
        };
        assert!(check_actions(&unlinked, &env).is_err());
        env.transforms.push(transform);
        assert!(check_actions(&plan, &env).is_err());
        env.transforms.pop();
        env.transforms[0].access.reverse();
        assert!(check_actions(&plan, &env).is_err());
        env.transforms[0].access.reverse();
        env.transforms[0].implementation.revision = "1".into();
        assert!(matches!(
            check_actions(&plan, &env),
            Err(Error::Unsupported(_))
        ));
    }

    #[test]
    fn missing_or_misplaced_repeated_output_fails_even_when_the_input_set_matches() {
        let placement = Placement {
            rank: 0,
            destination: DestinationKind::Free,
        };
        let output = |name: &str| Output {
            definition: Definition {
                name: name.into(),
                tensor: TensorType {
                    element: DType::Scalar(Scalar::F32),
                    shape: vec![1],
                },
                value: Expr::Src("b".into()),
            },
            layout: Layout {
                alignment_bytes: 4,
                storage: Storage::Planes(vec![]),
            },
            placement: placement.clone(),
        };
        let contract = Contract {
            definitions: vec![],
            outputs: vec![output("left"), output("right")],
        };
        let environment = Environment {
            revision: "cpu".into(),
            rank: 0,
            alignment: 4,
            actions: vec![command::Opcode::Copy],
            transforms: vec![],
            max_tile_bytes: 4096,
            scratch_limit: 0,
        };
        for extra in [None, Some(("left", 0)), Some(("right", 1))] {
            let mut slots = vec![Slot {
                name: "left".into(),
                placement: placement.clone(),
                buffer: 0,
            }];
            if let Some((name, rank)) = extra {
                slots.push(Slot {
                    name: name.into(),
                    placement: Placement {
                        rank,
                        ..placement.clone()
                    },
                    buffer: 1,
                });
            }
            let candidate = Schedule {
                inputs: vec![],
                allocations: vec![],
                slots,
                blocks: vec![],
                memory: Memory {
                    persistent: 0,
                    scratch: 0,
                    host_staging: 0,
                    alignment: 4,
                },
            };
            assert!(matches!(
                validate(candidate, &Unused, &contract, &environment),
                Err(Error::InvalidPlan(_))
            ));
        }
    }
}

#[cfg(test)]
mod submission_tests {
    use super::*;
    use crate::{Input, Resources, Sources, execute};
    use std::{
        future::Future,
        pin::{Pin, pin},
        sync::Arc,
        task::{Context, Poll, Waker},
    };

    struct Pinned(Snapshot, Environment);
    impl Schema for Pinned {
        fn snapshot(&self) -> Snapshot {
            self.0
        }
        fn describe(&self, _: &str) -> Result<Input, Error> {
            panic!("unexpected lookup")
        }
    }
    impl Sources for Pinned {}
    impl Resources for Pinned {
        fn sources(&self) -> &dyn Sources {
            self
        }
        fn environment(&self) -> &Environment {
            &self.1
        }
        fn check(&self, _: &VerifiedPlan) -> Result<(), Error> {
            Err(Error::InsufficientMemory)
        }
        fn finish(&self, _: &Slot) -> Pin<Box<dyn Future<Output = Result<(), Error>> + '_>> {
            panic!("invalid binding finalized")
        }
    }

    fn rejection(plan: Arc<VerifiedPlan>, live: Pinned) -> Error {
        let mut load = pin!(execute(
            plan,
            Arc::new(live),
            |_| -> Result<std::future::Ready<Result<(), Error>>, Error> {
                panic!("invalid binding reached submission")
            }
        ));
        let Poll::Ready(Err(e)) = load.as_mut().poll(&mut Context::from_waker(Waker::noop()))
        else {
            panic!("expected immediate rejection")
        };
        e
    }

    #[test]
    fn an_empty_schedule_still_checks_environment_owner_generation_and_resources() {
        let environment = Environment {
            revision: "cpu".into(),
            rank: 0,
            alignment: 4,
            actions: vec![command::Opcode::Copy],
            transforms: vec![],
            max_tile_bytes: 4096,
            scratch_limit: 0,
        };
        let snapshot = Snapshot {
            owner: 5,
            generation: 7,
        };
        // Only the sealing module can construct this fixture while lowering remains a sketch.
        let plan = Arc::new(VerifiedPlan {
            schedule: Schedule {
                inputs: vec![],
                allocations: vec![],
                blocks: vec![],
                slots: vec![],
                memory: Memory {
                    persistent: 0,
                    scratch: 0,
                    host_staging: 0,
                    alignment: 4,
                },
            },
            snapshot,
            environment: environment.clone(),
            contract: Contract {
                definitions: vec![],
                outputs: vec![],
            },
        });
        let cmd = crate::LoadProgram {
            transforms: vec![],
            graph: command::CommandGraph {
                resources: vec![],
                dependencies: vec![],
                commands: vec![command::Command::Fill {
                    dst: command::Region {
                        slot: command::Slot(0),
                        bytes: 0..4,
                    },
                    value: 0,
                }],
            }
            .into(),
        };
        assert!(matches!(
            check_actions(&cmd, &environment),
            Err(Error::Unsupported(_))
        ));
        let mut backend = environment;
        for other in [
            Snapshot {
                owner: 6,
                ..snapshot
            },
            Snapshot {
                generation: 8,
                ..snapshot
            },
        ] {
            assert!(matches!(
                rejection(plan.clone(), Pinned(other, backend.clone())),
                Error::SourceChanged(_)
            ));
        }
        assert!(matches!(
            rejection(plan.clone(), Pinned(snapshot, backend.clone())),
            Error::InsufficientMemory
        ));
        let smaller = Environment {
            max_tile_bytes: 2048,
            ..backend.clone()
        };
        assert!(matches!(
            rejection(plan.clone(), Pinned(snapshot, smaller)),
            Error::InvalidPlan(_)
        ));
        backend.revision = "changed".into();
        assert!(matches!(
            rejection(plan, Pinned(snapshot, backend)),
            Error::InvalidPlan(_)
        ));
    }
}
