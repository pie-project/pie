# What can a device implementation assume?

A [Target](src/lib.rs) describes one execution path. The device reports
what this context has enabled. The compiler can inspect the value without
a driver. An offline caller may construct a hypothetical target. Before
using that code, compare its assumptions with the opened device.

For example, a ROCm implementation can read an E4M3 cache on a chip
where a particular FP8 matrix instruction is unavailable. A single
`supports(dtype)` answer would discard a legal read or authorize an
illegal multiply. Keep the encoding in `dtype` and the requirements with
each implementation.

## What belongs here

`Architecture` describes the enabled instructions and limits. `Target`
adds driver, toolchain and library revisions and the installed modes
with guaranteed temporary and persistent bounds. These facts can vary
between contexts on the same chip. Keep queue state, live capacity,
request history and ranking preferences outside the snapshot.


| Variant | Facts a candidate can use | Check elsewhere |
|---|---|---|
| [CPU](src/cpu.rs) | ISA usable on all eligible execution cores | The host codec picks its own SIMD path. |
| [CUDA](src/cuda.rs) | Exact SM and available modes, launch limits and opt-in ceiling | Check the toolchain, loaded function and actual opt-in. |
| [ROCm](src/rocm.rs) | gfx stepping, modes and available wave widths | Confirm encoding semantics and library ABI. |
| [Metal](src/metal.rs) | GPU family, matrix features and buffer limits | Check pipeline width and separately authorized services. |
| [Vulkan](src/vulkan.rs) | Enabled storage and arithmetic including int64, subgroup bounds, width control and exact matrix tuples | Exclude unsafe driver paths at the scope tested. |
| [WebGPU](src/wgpu.rs) | Enabled shader features, allocation and binding limits | Verify shuffle assumptions for each applicable shape. |
| [XLA](src/xla.rs) | Verified accelerator generation and geometry where known | The program build reports memory costs. |
| [Cerebras](src/cerebras.rs) | Fabric geometry, PE memory, colors and queues | Verify placement, routing and actual code fit. |

Only share a constraint when callers make the same check. The device
checks storage views and whole binding tables. Count actual storage bindings after native mapping.
Check uniform, buffer and single-allocation limits separately. A table
can fit in one binding while referencing several live buffers. Dispatch limits bound a GPU launch. Other
paths do not inherit a fictitious workgroup. Matrix instruction catalogs
stay in emitters. Vulkan exposes tuples because its logical device reports
individual combinations.

Unknown means the caller has no guarantee. Omit unavailable optional facts,
decline a path that needs them and keep other legal candidates. If even
a required limit cannot be established, refuse that path. An estimate,
an adapter offer or a successful test of a different shape supplies no proof.

## When to check

1. **Open.** Each [device](../device/src/lib.rs) handle fixes the target and
   installed contracts for one context generation. Replace the handle on change. Scope both successful
   and failed probes to that instance. Never inherit the first process result.
2. **Compile.** The [registry](../compiler/src/registry.rs) matches graph
   semantics, shape and layout to implementation requirements. The compiler
   ranks legal candidates with an optional [profile](../profile/README.md) and
   [checks](../compiler/src/planning.rs) coverage, dependencies and costs.
3. **Build.** The [program](../program/README.md) fixes the implementation.
   Confirm actual function limits and storage against its assumptions.
   Reject an incompatible build without reporting observations back to
   compilation. A missing cost bound excludes the candidate before build.
4. **Use.** The device rechecks installed revisions, bindings and readiness.
   The [shard group](../shard/src/group.rs) checks reservations and [peer obligations](../comm/src/lib.rs).
   Equal targets do not identify a device, an executable or a recording.
   A budget change alone requires a fresh reservation, not an ISA change.

Standalone [weights](../weights/README.md#standalone-use) receives an
`Environment` from its caller. A loader needs only the permitted load
operations and constraints, even when another engine executes them.

## Acceptance cases

The [field inventory and supporting code](audit.md) track the existing paths.
The following checks distinguish executable examples from integration work.

| Check | Status |
|---|---|
| Reject a misaligned view, overlap, overflow, impossible launch, unsupported subgroup request or unlisted matrix combination. Distinguish two enabled feature sets and unknown program geometry. | [Value tests](tests/assumptions.rs) |
| WebGPU can use WGSL, CPU can use CLIF and XLA requires the whole-program path. | [Format tests](../kernel-codegen/tests/paths.rs) |
| A pipeline tightens threads, subgroup width or shared storage. A pipeline cannot relax the device grid. | [Build tests](../device/tests/launch.rs) |
| A changed target, layout or revision invalidates the measurement. | [Lookup tests](../profile/tests/lookup.rs) |
| Open two contexts in both orders. Fail a probe on just one. Vary the compiler, options and installed code across cache hits. | Pending device and cache integration |
| Try KV, gather, dense and routed multiply with the same dtype. Remove the profile, then make an invalid candidate cheapest. Preserve the graph or report unsupported. | Pending registry and device integration |
| Change subgroup shape, lose a service, grow program scratch or change a program ABI after analysis. Reject stale programs before starting any peer. | Pending code generation and build integration |
| Lose one directed peer link or shrink only the budget. Recheck communication and reservations without losing independent legal code. Retry a capture miss without duplicating work. | Pending distributed and replay integration |
