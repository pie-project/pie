# Command

A compiled program and a weight upload can both copy bytes and launch code.
They share the [same description](src/lib.rs). A copy has a source, a
destination and predecessors. Nothing in it can start work or keep an
allocation alive. This lets a standalone loader use a subset of the
commands with its own submission function.

A `CommandGraph` contains resources, a vector of `Command` values and
directed edges between command indices. Vector order carries no wait.
A `Slot` names a local resource. A `KernelId` indexes a separate table
owned by the enclosing program or load. The graph knows neither format.

## Where the information belongs

| Question | Contract |
| --- | --- |
| What can run? | The [program](../program/README.md) owns exact kernel entries. Standalone weight loads use a caller’s trusted transform list. |
| What will run? | `Call` indexes the local table and binds ordered `Read`, `Write` and `ReadWrite` views. Use a whole slot for opaque state. |
| What storage may it touch? | Buffer slots declare bounds, alignment and compatible usages. Bindings supply offsets, lengths and shapes. Derive effects from actions and checked ABIs. A second access list could contradict the actual copy. |
| When is reuse legal? | Predecessors order conflicting effects. Include every possible indexed source and every unordered final reader. Each dependency requires success and visibility. Only actual completion or isolation ends a live use. |
| Which values are needed? | The [compiler](../compiler/src/planning.rs) pairs slots with [tensor assemblies](../tensor/src/parameter.rs). The [validator](../validator/src/lib.rs) checks graph evidence, call ownership, weight slices and original error sites. The [weight checker](../weights/src/validate.rs) checks the final commands against its own declarations. |
| Who communicates? | [Topology](../topology/src/lib.rs) gives routes. The [batch mapping](../batch/src/lib.rs) gives row order. The [group](../shard/src/group.rs) checks all participants through [comm](../comm/src/lib.rs). A collective uses a channel slot, local order, operation and typed spans. |
| Who owns the memory? | [Shard storage](../shard/src/storage.rs) chooses the pool and reserves leases. The [device](../device/src/lib.rs) checks physical overlaps, generations, exclusive access, readiness and host visibility. |
| Who starts the work? | The shard starts a prepared program once peers are ready. For loads, [weights](../weights/src/execute.rs) issues verified batches through a caller function. [Pie](../shard/src/storage/weights_io.rs) uses the restricted `Device::submit_load` path for these batches. |

## Why these actions

A `Call` works for a generated kernel or an installed routine. Whole programs can omit the graph.
The compiler resolves value versions and liveness before emission.
A state update can use `ReadWrite(page)` when no one needs the old
value. Otherwise emit `Read(old)` and `Write(new)`. The native handle
can change inside [XLA](../xla/src/lib.rs) without changing the slot.

`Copy`, `Fill` and `IndexedCopy` make transfers visible to storage.
A file reader can serve a copy without interpreting a kernel. A
`Collective` exposes obligations to other ranks, even on an empty rank.
A flat list alone would hide which readers can run concurrently and
when a window is safe to overwrite.

## Streaming

A `Source` gives copies a logical read-only range. A binding sets its
extent. For a weight, the checked assembly fixes the value and layout,
and storage pins the version. Kernels and scratch require concrete storage. Direct access uses ordinary buffers.

`IndexedCopy` selects fixed-width blocks relative to one range. There is
no list of all table rows. For scattered physical pieces the source owner
maps logical blocks to pieces. Use separate reads or a checked transform
for incompatible block shapes. Count and IDs use the declared unsigned
width. Check the count before reading IDs, ignore inactive entries and
leave the destination tail untouched. A host reader needs visibility and
`HostRead` on both producer outputs.

The graph fixes routing and multiplicity. The [compiler](../compiler/src/planning.rs)
chooses physical passes and remaps each pass under those rules. The [shard](../shard/src/rank.rs) reserves the cold working set
before any peer starts. [Storage](../shard/src/storage.rs) may fetch the
selected blocks later. The [device](../device/src/lib.rs) receives only
accessible inputs and protects every target of an indirect read. A failed
transfer invalidates dependents and cannot restart earlier commands.

### Current Pie paths and acceptance cases

| Current path | Owner and check |
| --- | --- |
| [Routed experts](../../../crates/backend-gpu/src/store/experts.rs) | Compiler keeps pass ownership stable across cache changes. Pending integration test with three misses, two slots, duplicate IDs and padding. |
| [Gemma PLE](../../../models/gemma4.poem) and [hashed PLE](../../../models/qwen4.poem) | Graph produces the actual IDs. Retain row zero for media and recompute hashes from history. Pending graph tests for sharing across layers and multiple IDs per token. |
| [CUDA and ROCm tables](../../../crates/backend-cuda/src/store/weights.rs) | Device checks backing ranges. Pending replay test moves a target from device to host under the same table address. |
| [Metal fills](../../../crates/backend-metal/src/run.rs) and [Vulkan replay](../../../crates/backend-vulkan/src/serve.rs) | Retain asynchronous readiness or separate submissions. Pending failure test breaks waits and drains readers without replaying earlier effects. |
| [XLA routing](../../../crates/backend-xla/src/lower/stablehlo/hlo/view.rs) and [Cerebras groups](../../../crates/backend-cerebras/src/reading.rs) | Compiler translation preserves internal selection or fixed group order. Pending tests for worst-case capacity and program replacement. |

## Further migration cases

| Existing behavior | Required check in the new design |
| --- | --- |
| [External covers](../../../crates/poem-compiler/src/kernels.rs#L2800) and [CUDA bindings](../../../crates/backend-cuda/src/plugins.rs#L4050) | Reject a changed body behind a reused symbol. Verify logical operands even if views share a native window. |
| [Expert passes](../../../crates/backend-gpu/src/store/experts.rs#L342) and [Metal controls](../../../crates/backend-metal/src/kernels_metal/linear/moe.rs#L2182) | Distinguish initialized rows from possible writes. Check the producer of each count and preserve accumulation across passes. |
| [Peer execution](../../../crates/backend-cuda/src/ep.rs#L45) and [dispatch](../../../crates/backend-cuda/src/kernels_cuda/collective/dispatch.rs#L29) | Match every receiving span and reserve for skew. Avoid compilation or capture that stalls a waiting peer. |
| [Tiered memory](../../../crates/backend-cuda/src/store/tier.rs#L315) and [XLA execution](../../../crates/backend-xla/src/exec.rs#L140) | Enforce pinned placement and protect whole allocations through native handle changes. |

## Acceptance checks

- [Dependencies](tests/dependencies.rs) reject cycles and out-of-range edges.
- [Indexed copies](tests/indexed.rs) check duplicate IDs, row zero, large
  extents, width, malformed blocks, overflow and active prefix bounds.
- [Byte effects](src/lib.rs) check the source and destination offsets,
  reject unequal lengths and reject reversed fill ranges.
- [Load guards](../weights/src/validate.rs) reject an unadvertised action
  and stale resources. [Submission tests](../shard/src/storage/weights_io.rs)
  distinguish a definite refusal from a possible start, then check failed
  and incomplete writes.
- [Dependency checks](../../checks/dependencies.py) restrict this crate to
  `tensor` and check the entire standalone load dependency tree.
- Pending checks include replay with a changed address,
  donation through a second alias, two unordered last readers,
  swapped peer rows, a missing zero-row rank and cancellation during DMA.
  General graph validation, native execution and end-to-end loading remain
  sketches.
