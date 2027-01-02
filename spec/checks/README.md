# Verification

[Workspace](../README.md) · [Design guarantees](https://github.com/pie-project/design/blob/main/verification.md)

## What runs today

`sh checks/run.sh` checks workspace membership, direct dependency sources,
optional activation, formatting, linting and documentation. It tests the
[contract macros](../tools/spec-macros/tests) and a small executable
[budget example](../crates/batch/tests/budget.rs). It also builds
`units` twice expecting the specific sketch diagnostic, once without
`draft` and once in release with all features.

Use `--design ../../design` to run the trusted design checkout's own
dependency checker and compare every declared edge with Cargo. Without
that option the local check knows the expected counts and manifests,
so it can miss a swap between two allowed workspace packages.

## Model checks

Run [binding tests](../crates/model/src/binding.rs) with Poem disabled.
With all features, also check that a [missing variant](../crates/model/src/poem/mod.rs)
fails before any schema access.
The tests use schema-only providers. Full graph evaluation, model identity,
import and guest service checks are [migration cases](../crates/model/README.md).

## Text checks

Run the [codec](../crates/tokenizer/README.md) and [grammar](../crates/grammar/README.md)
tests in draft mode. Check the host without text, with tokenizer alone and
with grammar enabling tokenizer. Verify independent SDK and client builds.
The [inventory](../crates/tokenizer/audit.md) distinguishes finite regression
cases from pending end-to-end checks. Test grants in `server` and mask
projection in `inferlet`. No test here requires a downloaded model.

## Media and execution checks

Build [media](../crates/media/README.md) with no codec, DSP only, image,
audio, video and all features. Check the host with each family alone
and together. Compare [output coverage](../crates/batch/tests/split.rs)
to independent write counts and [typed input evidence](../crates/state/tests/identity.rs)
under changes of source, coordinates and history. The [inventory](../crates/media/audit.md)
lists pending numerical, device, browser and end-to-end checks.

## Target checks

[Target values](../crates/target/tests/assumptions.rs) exercise enabled
features and hard limits. [Build results](../crates/device/tests/launch.rs)
can narrow those limits. [Measurement lookup](../crates/profile/tests/lookup.rs)
rejects a changed target, layout, method or implementation revision.
[Compiler tests](../crates/compiler/src/lib.rs) exercise missing and incompatible
profiles. [Ranking tests](../crates/compiler/src/cost.rs) cover the workspace
ceiling and noisy ties. [Migration cases](../crates/profile/README.md)
separate these checks from full device trials.
[Integration cases](../crates/target/README.md#acceptance-cases) still need
real device, registry and peer implementations.

## Tensor and storage checks

- [Grammar tests](../crates/dtype/tests/grammar.rs) check scalar widths,
  canonical formatting and rejection of alternate spellings.
- [Tensor geometry](../crates/tensor/tests/geometry.rs) checks
  empty shapes, arithmetic bounds and cuts through scale groups. The tile
  test compares each nonempty box of a 5 × 7 tensor with the factor
  coordinates of its individual elements.
- [Factor tests](../crates/tensor/tests/factors.rs) check nested paths,
  partial slices and rounding. [Dimension binding](../crates/compiler/tests/shape.rs)
  retains axis identities, rejects conflicting bindings and leaves
  unresolved counts dynamic until concrete geometry is needed.
- [Graph rules](../crates/tensor-ir/tests/semantics.rs) check typed gathers
  and observable effects. [Projection](../crates/tensor/tests/projection.rs)
  distinguishes layout from order and version. [Attention](../crates/reference/tests/attention.rs)
  exercises the scalar oracle alone. Comparing an expanded graph to that
  oracle remains [migration work](../crates/tensor-ir/audit.md).
- [Type inventory](../crates/tensor/tests/catalog.rs) compares canonical
  term parsing, row sizes and split units for 42 legacy cases. The
  [audit](../crates/weights/README.md) lists remaining integration checks.
- [Program links](../crates/program/tests/links.rs) reject stale, duplicate
  or missing implementations and incorrect access. [Launch checks](../crates/device/tests/launch.rs)
  cover indirect controls, tails, cluster dimensions, modes, subgroup
  availability, lane order and limits learned at build time.
- [Command checks](../crates/command/README.md#acceptance-checks) cover
  derived byte effects, indexed block geometry, active prefixes, duplicates,
  large tables and the shard's response to possible partial starts.
  Dependency checks include optional and indirect imports of `weights`.
- [Standalone contracts](../crates/weights/tests/contract.rs) check
  group replication, a nested serving cast and independent rejection
  of changes to the requested mode, environment or rank. A compile-fail
  [example](../crates/weights/src/execute.rs) rejects an unchecked schedule.
  Run these without the optional container feature as well.
- [Header tests](../crates/weights/tests/header.rs) check that standard
  types survive parameter binding and unsupported extensions are refused.
- [Selection](../crates/weights/src/binding/tests.rs) checks aliases,
  primary precedence and ambiguous supplements. [Request tests](../crates/weights/src/mapping/tests.rs)
  cover equal-size replacements, group cuts and empty tensors.
  [Cache tests](../crates/weights/tests/cache.rs) distinguish reshapes,
  versions, cuts and layouts. See the [delivery cases](../crates/weights/README.md#delivery-acceptance-cases)
  for the remaining checks, including corruption and cancellation.
- [Ternary tests](../crates/ztensor/tests/ternary.rs) distinguish t3 and u3,
  check term depth on both branches and exhaust all byte and tail combinations.
- [Wire geometry](../crates/ztensor/tests/v5.rs) uses the footer and plane
  ranges from the [v5 examples](https://github.com/pie-project/design/tree/main/ztensor).
  It also checks decoded block and table page boundaries. No decoder runs
  in these tests.
- [Storage checks](../crates/ztensor/tests/storage.rs) reject type aliases
  and debug annotations even with an explicit layout. They also cover version
  dispatch, exact storage aliases, independent sources, table placement,
  content comparison and block lookup. See the [v4 coverage inventory](../crates/ztensor/README.md)
  for the remaining compatibility tests.

The remaining sketches have the following acceptance cases.

| Contract | Required observation |
| --- | --- |
| Type names | Copy a canonical name from an error to model, guest, CLI and configuration inputs. Reject the annotated form everywhere. Toggle a debug label and compare serialized names, hashes and selected plans. Omit labels that need unavailable layout information. |
| Resolve and project | Bind repeated symbols, reject inconsistent bindings, project nested gains and offsets from original coordinates. Repacking preserves each code and its factors. |
| Destination span | Reorder axes and insert stride gaps. Reject field overlaps and unsupported packing. A change of base alignment alone cannot enlarge the end. |
| Index | Round-trip the published 351-byte file. Reject duplicate keys, a ninth group, a trailing term, partial aliases and a table overlapping data. Check different legal views of one exact alias. |
| Values | Recompute checksums after changing the final high nibble of the u4 fixture. Byte verification succeeds but interpretation fails. Also reject descending CSR pointers or duplicate columns. |
| Read | Compare verified slices to a full decode across frame and block boundaries. Corrupt the last block and a checksum page separately. No partial success may escape. |
| Sources | A missing shard leaves local tensors readable. An unknown layout allows opaque copy. An unknown codec cannot yield decoded bytes. Interrupted publication leaves old handles working. |

## Bounded lifetime replay

With the Z3 command-line tool installed, the suite also runs
`python3 checks/lifetime.py`. Run this command directly when symbolic
verification is required. It fails if Z3 is unavailable.

The [generator](lifetime.py) uses the [original experiment's](https://github.com/pie-project/design/tree/main/engineering/examples)
domain. It enumerates zero through five events, two fresh IDs and at
most one retirement. Reports may repeat after admission. Terminal
reports for one ID must agree. Reuse requires retirement and terminal
evidence for every admitted use. This rule depends only on the history.

The [replay](../crates/shard/examples/lifetime_replay.rs) calls the
[actual module](../crates/shard/src/storage/lifetime.rs) through its public
API. Expect zero disagreements over 1,294 histories. With an injected
false completion before retirement, expect 54. The shortest failing
history is `track(1) → Unknown(1) → retire`. [Rust tests](../crates/shard/tests/lifetime.rs)
also exercise stale evidence, repeated retirement and late admission.

The owner must serialize transitions, give every use a fresh ID and
supply sound evidence. The check cannot establish those guarantees for
a real device, peer or allocator.

## What to verify as sketches become executable

Read the contract before the implementation. Write an independent
property and check an allowed and a forbidden example. Explore bounded
histories where ordering matters. Replay any discrepancy on the real
implementation and preserve the shortest failing history. State the
bounds and assumptions with the result.

| Boundary | A case that should expose a violation |
| --- | --- |
| [Guest handles](../crates/runtime/src/genmap.rs) | Recycle a slot, then present the old key. Repeat across workers with identical names. |
| [Actor](../crates/runtime/src/actor.rs) | Drop the waiting future during shutdown. Finish the job exactly once and leave a second worker running. |
| [Lifetime](../crates/shard/src/storage/lifetime.rs) | Track a use, observe a timeout, retire. Reuse stays blocked until the last possible access ends. |
| [Packing](../crates/shard/src/storage/packing.rs) | Replay each proposed move independently. Check its source, free space, contents and disjoint output windows. |
| [Window](../crates/compiler/src/rings.rs) | Split a partial page shared by two branches. Compare pre-fold snapshots and the next visible rows with a logical history. |
| [Experts](../crates/compiler/src/placement.rs) | Select experts 9, 4, 9. Check repeated assignments and matching scales even if the transfer copies each expert once. |
| [Ranks](../crates/shard/src/group/distributed.rs) | Drop one required peer with zero input rows before and after submission. Only the latter can leave an uncertain write. |
| [Import](../tools/importer/README.md) | Convert with no model tree or model dependency. Reject indirect model loads. Open independently with no recipe tree. |
| [Compiler](../crates/compiler/src/lib.rs) | Batch equal shapes with different options and masks. Reject mixed model bindings. Swap two owners in the proposed map and require rejection. |
| [Validator](../crates/validator/src/lib.rs) | Change the state version or exchange order on a hit. Reject before device preparation. |
| [Compiler](../crates/compiler/src/planning.rs) | Leave the rank graph valid and omit an observed intermediate, alias a live input or change a weight slice. Reject the program. |
| [Device](../crates/device/src/lib.rs) | Lower a built limit below the selected launch. Stop before submission without reselection. |
| [Kernels](../crates/kernel-ir/src/lib.rs) | Slice a row-dependent permutation away from the origin. Check packed fields, masked tails, rounding and redundant copies in reductions. |
| [Replay](../crates/cuda/src/lib.rs) | Move a buffer or change a scalar while reusing the program. Compare direct and recorded work, including effect counts. |
| [Weights](../crates/weights/src/lib.rs) | Split a quantization group across a slice. Compare the original codes and factors. Reject an unsupported dtype even on reload. |
| [Storage](../crates/shard/src/storage.rs) | Shrink a shared budget during a transfer. Retain the last good copy and retry reclamation as users finish. |
| [Worker](../crates/server/src/lib.rs) | Start cold without generating a request. Warm a separate session, then serve an unseen path. Compare outputs and isolate session state. |

For numerical results and effects, compare each call with the independent
[reference](../crates/reference/src/lib.rs) under the graph's numerical
rules. The [validator](../crates/validator/src/lib.rs) checks structural
claims before execution. Neither check proves a driver or native kernel
correct. Repeat ordering tests with real channels, peers and devices.
