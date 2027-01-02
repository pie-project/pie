# Pie crate specifications

**One [tensor graph](crates/tensor-ir/README.md) describes a model, a guest
program and the computation left for one rank.** The runtime chooses calls.
The [compiler](crates/compiler/src/lib.rs) specializes the graph, selects
implementations and checks the program. The device executes that choice.

```text
Graph + Batch + topology + rank + peer facts
    → specialize → Graph + invocation evidence
    → lower with Target, registry, constraints and optional tuning → Program
shard → validate the logical proposal → bind authorized arguments
      → device.prepare(program, args) → peer readiness → submit
```

A permutation can preserve every shape and send a score to the wrong
caller. The [validator](crates/validator/src/lib.rs) checks correspondence.
A fusion can drop a live intermediate. The [program check](crates/compiler/src/planning.rs)
compares the implementation to the rank graph. A native function can
have tighter limits. The [device](crates/device/src/lib.rs) rejects an
incompatible build without sending feedback to the compiler.

This draft is a separate Rust workspace for the 53 crates in the
[design repository](https://github.com/pie-project/design/tree/main).
It specifies the intended interfaces. The current Pie build continues to use
its own workspace. Some signatures and representations still need design review.
Calling a sketch panics.

## First modules

| Module | Executable today | Specified for later implementation |
| --- | --- | --- |
| [dtype](crates/dtype/README.md) | [Canonical grammar](crates/dtype/src/grammar.rs), scalar widths and [grouping](crates/dtype/src/grouping.rs) | Integration with model and guest parsers |
| [tensor](crates/tensor/README.md) | Concrete shape checks, [factor selection and layout geometry](crates/tensor/src/layout.rs) | General destination span and packing validation |
| [target](crates/target/README.md) | Binding and dispatch checks, built kernel limits | Live probes and [migration from existing hardware facts](crates/target/audit.md) |
| [profile](crates/profile/README.md) | Target and observation matching, [workspace and noise tests](crates/compiler/src/cost.rs) | Offline experiments, fitting and end-to-end selection |
| [model](crates/model/README.md) | [Header binding](crates/model/src/binding.rs) and fixed parameter requirements | Poem evaluation, identity and full model opening |
| [tokenizer](crates/tokenizer/README.md) | Sparse IDs, roles, prefix lookup, pinned literals and score preservation | Codec construction, serialization, marked runs and full streaming |
| [grammar](crates/grammar/README.md) | Packed masks and finite decoded-text counterexamples | Grammar compilation, incremental matching, undo and session loans |
| [media](crates/media/README.md) | Pixel accounting, PCM geometry, encoder bounds and cancellation checks | Codecs, transforms, signal analysis and [guest integration](crates/media/audit.md) |
| [batch](crates/batch/README.md) | Joint input ceilings and one-axis output coverage | Checked graph partitions, predecessor scheduling and distributed assembly |
| [state](crates/state/README.md) | Typed input identity and missing evidence | Dependency projection, permission checks and lossless reuse |
| [tensor-ir](crates/tensor-ir/README.md) | [Axis and effect rules](crates/tensor-ir/tests/semantics.rs), [attention reference cases](crates/reference/tests/attention.rs) | Graph checking, function expansion and [frontend migration](crates/tensor-ir/audit.md) |
| [compiler](crates/compiler/src/lib.rs) | [Graph dimension binding](crates/compiler/src/shape.rs) | Batch packing, rank projection, physical lowering and full program verification |
| [ztensor](crates/ztensor/README.md) | [v5 type checks](crates/ztensor/src/term.rs), dense ternary values, [version, content and storage ranges](crates/ztensor/src/wire.rs), [array placement](crates/ztensor/src/layout.rs) and [block lookup](crates/ztensor/src/access.rs) | Manifest codec, complete layout validation, verified I/O and publication |
| [program](crates/program/README.md) | [Revision and access checks](crates/program/tests/links.rs), [launch bounds](crates/device/tests/launch.rs) | Trusted native builds and live binding checks |
| [command](crates/command/README.md) | Derived copy and fill effects, [indexed bounds](crates/command/tests/indexed.rs), [submission outcomes](crates/shard/src/storage/weights_io.rs) in the shard | General action checks, live resource binding and native execution |
| [weights](crates/weights/README.md) | [Partition, conversion and output checks](crates/weights/tests/contract.rs), optional canonical binding, factor and window checks | [Weight compilation](crates/weights/src/compile.rs), full validation, execution and cross-rank refit |
| [shard storage lifetime](crates/shard/src/storage/lifetime.rs) | Admission, retirement, evidence and reuse | Integration with live device and peer completion |

Run `python3 checks/lifetime.py` with the Z3 command-line tool to replay
bounded histories against the Rust implementation.

The [standalone weights library](crates/weights/README.md) can also be used
without model loading or graph execution. In Pie, the shard groups
checked [weight assemblies](crates/tensor/src/parameter.rs) by snapshot. Each output
separates its value, byte layout and placement. Pie uses the lossless
`weights::plan` path. It reserves memory for the checked plan and calls
`weights::execute`. Both loaders and the compiler use [command](crates/command/README.md).
Only the shard connects weight loading to Pie's device interface.
For portable kernels, [kernel-codegen](crates/kernel-codegen/src/lib.rs)
owns layout inference, scheduling, validation and target emission behind
one call. The compiler can also enable whole-program translators in `compiler-xla` and
`compiler-cerebras`.

[Import](tools/importer/README.md) is offline. `tools/importer` runs
`importers/*.star` without model code or configuration and writes canonical `.zt`.
The model frontend reads
`models/*.poem`. The [container CLI](tools/ztensor/README.md) and
container library remain independent of both script environments.

[Text services](crates/tokenizer/audit.md) are optional. The inferlet opens
zero or more named sets, including different codecs for separate ports in
one request. The worker keeps the original graph and weights fixed.

[Media services](crates/media/README.md) expose pixels, samples and indexed
clips. The inferlet chooses transformations. Graphs receive ordinary
typed inputs. [Splitting](crates/batch/README.md) preserves original
coordinates and [state reuse](crates/state/README.md) needs trusted
evidence for the requested rows.

## Follow one request

1. **Configure.** The binary reads and validates one configuration in
   `bin/common/`. It resolves defaults, overrides, paths, extensions and
   budgets once. An embedding application does the same. Pass each crate
   only its inputs. Libraries never search installation directories or read
   environment settings. Diagnostic switches may affect diagnostics only.
   Failed reloads preserve the previous configuration.
2. **Open.** The user selects a variant and its arguments at startup.
   [Model](crates/model/README.md) binds a checked graph from Rust or the
   optional Poem frontend to immutable [weight sources](crates/weights/src/sources.rs). After canonical
   `.zt` import, a new storage layout must preserve every code and factor.
   Use [canonical type names](crates/dtype/README.md#type-names) at every
   text boundary. Aliases appear only in debug annotations.
   A dtype conversion requires an explicit graph operation. Report an
   unsupported signature with the operation, types and target.
3. **Start a worker.** The application selects devices and builds a
   [shard group](crates/shard/src/group.rs). Each rank analyzes the same
   graph with the supplied topology. The group combines verified logical
   limits with compiler support for each target. Capacity can change. The
   [server](crates/server/src/lib.rs) connects the group, runtime and hosts.
   A worker owns these instances. A shard owns execution for one rank.
4. **Choose work.** The engine never invents a workload. An inferlet chooses
   the algorithm, inputs, steps, sampling, stopping and state edits.
   The worker’s weight bindings stay fixed.
   A [guest service](crates/server/src/services.rs) uses an authenticated
   runtime handle. The [scheduler](crates/runtime/src/scheduler.rs) selects
   compatible calls. Warmup uses ordinary application requests with real
   effects. Only the application can report accepted tokens.
5. **Compile.** Each rank specializes the [batch](crates/batch/src/lib.rs)
   with the required peer facts. The compiler uses the target to choose
   covers, layouts and transfers. It returns a reusable program and a
   proposal with fresh arguments, caller mapping and evidence. The
   shard validates the proposal on every attempt, including cache hits.
6. **Prepare and run.** The [shard](crates/shard/src/rank.rs) supplies
   authorized resources. The device builds the selected code, checks
   actual limits and reserves capacity with [storage](crates/shard/src/storage.rs).
   A build failure stops preparation. All required peers must
   be ready, including those with zero local rows. One rank reservation
   can cover [reads selected during execution](crates/command/README.md#streaming)
   and several [device](crates/device/src/lib.rs) submissions. Replay
   must preserve command order, ownership and effects across rebinding.
7. **Settle.** The group combines outcomes per update. The
   [runtime](crates/runtime/src/state_store.rs) decides what becomes visible.
   A retry keeps the step identity and gets a fresh attempt. Cancelling a
   caller, committing an update and [releasing storage](crates/shard/src/storage/lifetime.rs)
   are separate events.

## Read or change a contract

Rust fixes names, types, imports, ownership and error paths. `#[spec]` states
a rule. `#[requires]` gives the caller's obligations and `#[ensures]` gives
the result guarantees. Write prose unless a short predicate is clearer.
Only the Rust predicates run. `sketch!` describes one possible implementation.
It can be replaced without changing the contract.

From this directory, run the following after fetching the locked build tools.

```sh
cargo fetch --locked
cargo check --locked --workspace --features draft
cargo check --locked -p server --features draft
sh checks/run.sh
# Also compare every edge with a trusted checkout of pie-project/design
sh checks/run.sh --design ../../design
```

The [checks](checks/run.sh) use Python 3, stable Rust with Clippy and rustfmt,
and cached dependencies. The full run generates rustdoc in `target/doc/`.
A normal build rejects sketches. A draft requires debug assertions.
See [verification](checks/README.md) for what remains to be checked and
[editing guidance](AGENTS.md) for the boundary between a contract and a sketch.

## Crate map

Each link opens a Rust entry point. The crate manifests list
123 ordinary imports. Feature gates describe the 18 conditional imports.
The [macro tool](tools/spec-macros/src/lib.rs) lives outside the 53 crates.

| Area | Specifications |
| --- | --- |
| Application and SDK | [`inferlet`](crates/inferlet/src/lib.rs) · [`inferlet-macros`](crates/inferlet-macros/src/lib.rs) · [`inferlet-host`](crates/inferlet-host/src/lib.rs) · [`tensor-dsl`](crates/tensor-dsl/src/lib.rs) · [`policy`](crates/policy/src/lib.rs) · [`policy-host`](crates/policy-host/src/lib.rs) · [`client`](crates/client/src/lib.rs) |
| Server and cluster | [`server`](crates/server/src/lib.rs) · [`controller`](crates/controller/src/lib.rs) · [`gateway`](crates/gateway/src/lib.rs) · [`cluster`](crates/cluster/src/lib.rs) · [`state-pool`](crates/state-pool/src/lib.rs) · [`state-transfer`](crates/state-transfer/src/lib.rs) |
| Runtime and execution | [`runtime`](crates/runtime/src/lib.rs) · [`shard`](crates/shard/src/lib.rs) · [`device`](crates/device/src/lib.rs) · [`comm`](crates/comm/src/lib.rs) |
| Shared contracts | [`batch`](crates/batch/README.md) · [`topology`](crates/topology/src/lib.rs) · [`command`](crates/command/src/lib.rs) · [`program`](crates/program/src/lib.rs) · [`target`](crates/target/src/lib.rs) · [`state`](crates/state/README.md) · [`dtype`](crates/dtype/src/lib.rs) · [`tensor`](crates/tensor/src/lib.rs) |
| Models and data | [`model`](crates/model/README.md) · [`weights`](crates/weights/src/lib.rs) · [`ztensor`](crates/ztensor/src/lib.rs) · [`ztensor-compat`](crates/ztensor-compat/src/lib.rs) · [`tokenizer`](crates/tokenizer/README.md) · [`grammar`](crates/grammar/README.md) · [`media`](crates/media/README.md) |
| Tensor semantics and specialization | [`tensor-ir`](crates/tensor-ir/src/lib.rs) · [`compiler`](crates/compiler/src/lib.rs) · [`validator`](crates/validator/src/lib.rs) |
| Compiler translators | [`compiler-xla`](crates/compiler-xla/src/lib.rs) · [`compiler-cerebras`](crates/compiler-cerebras/src/lib.rs) |
| Kernel generation | [`kernel-ir`](crates/kernel-ir/src/lib.rs) · [`kernel-lib`](crates/kernel-lib/src/lib.rs) · [`kernel-codegen`](crates/kernel-codegen/src/lib.rs) |
| Devices | [`cpu`](crates/cpu/src/lib.rs) · [`cuda`](crates/cuda/src/lib.rs) · [`rocm`](crates/rocm/src/lib.rs) · [`metal`](crates/metal/src/lib.rs) · [`vulkan`](crates/vulkan/src/lib.rs) · [`wgpu`](crates/wgpu/src/lib.rs) · [`xla`](crates/xla/src/lib.rs) · [`cerebras`](crates/cerebras/src/lib.rs) |
| Profiling and verification | [`profile`](crates/profile/README.md) · [`reference`](crates/reference/src/lib.rs) |
| Platform and utilities | [`units`](crates/units/src/lib.rs) · [`waker`](crates/waker/src/lib.rs) · [`web`](crates/web/src/lib.rs) |
