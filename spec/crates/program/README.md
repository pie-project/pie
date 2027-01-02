# Program

A [Program](src/lib.rs) is the compiler’s complete choice for one rank
and target. The shard supplies fresh bindings. The device owns native
executables, queues and recordings. Moving a buffer can invalidate a
recording while the program stays valid.

## From selection to use

1. The application freezes the [registry](../compiler/src/registry.rs),
   trusted revisions, options and any [tuning data](../profile/README.md). The [compiler](../compiler/src/planning.rs)
   compares legal candidates and accounts for transfers and scratch.
2. Every variant declares its target, inputs, outputs, weight assemblies,
   effects, peer contracts and resource bounds. CPU and GPU variants
   own a [command graph](../command/README.md) and a local kernel table.
   XLA carries StableHLO and alias rules. Cerebras carries an image,
   fabric placement and ordered weight groups.
   Each port connects a logical input or result to a local slot and layout.
   The shard can bind that slot without inspecting a kernel. State effects
   and exchanges also identify their slots. A dynamic count names a result.
3. A call to `KernelId(0)` uses the first entry, even when several calls
   use it with different views. The revision identifies the exact body,
   ABI, layouts, numerical guarantees and specialization. A local index
   alone never identifies code across programs.
4. Linking checks indices, revisions and access modes. The compiler
   separately verifies coverage against the rank graph. The device
   checks live resources and native build limits. A mismatch stops
   preparation. It cannot change the program or trigger reselection.

`ResourceBounds` states persistent bytes and peak temporary bytes. An
observed peak cannot justify allocating less. The compiler checks the
workspace ceiling before selection. The shard checks live capacity later.
`Program::entries()` lets an offline trial identify the selected revisions.
The program carries no scores, profile handle or choices left to tune.

## Migration checks

- Preserve the [CUDA residual output](../../../crates/backend-cuda/tests/backend_cuda/a_declined_unaliased_cover_writes_its_residual_output.rs#L3)
  when a fused candidate declines. Check another reader of the sum.
- Move [Metal overlap decisions](../../../crates/backend-metal/src/run.rs#L1150)
  into compilation. Force an unordered final reader and reject early reuse.
- Replace [late plugin choices](../../../crates/backend-cuda/src/plugins.rs#L2114)
  with checks against declared modes before emission. Inject a smaller
  native limit and require one failure, no second selection and no submission.

## Logical operands and native arguments

A table and its backing can be two reads even if only the table has a
native argument. Several aligned views can share a single bounded window.
The device checks the actual argument mapping, including uniforms,
controls and implicit storage bindings. Count each physical binding once.
Keep every logically reachable allocation alive.

The [target](../target/README.md) gives the execution path's guarantees.
[Dispatch](src/dispatch.rs) describes one kernel's requirements. A
direct thread count can end in a partial group. An indirect grid needs
both a bound and a protected control read. An installed routine can hide
its native launch inside a trusted implementation. A CPU routine or wafer
program needs no GPU geometry.

[Link tests](tests/links.rs) check revision sharing, missing and duplicate
entries, stale identities and omitted or misdeclared reads.
[Launch tests](../device/tests/launch.rs) cover device and function limits.
Driver reflection, provenance, isolation, physical alias checks and
cross-rank rejection remain integration work.
