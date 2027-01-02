# Weights

A standalone library for materializing weights. The core depends on
[dtype](../dtype/README.md), [tensor](../tensor/README.md) and
[command](../command/README.md). The draft
also uses the specification macros. Enable `ztensor` to read canonical files.

## Value, layout and placement

| Question | Contract | Example |
| --- | --- | --- |
| Which value? | A typed [definition](src/algebra.rs) gives every logical element and its factors. | The first four heads of Q, followed by the local K and V heads. |
| Which bytes? | [Layout](../tensor/src/layout.rs) gives the ordering, planes, packing, tiles and alignment. | One fused tile with trailing padding. |
| Where? | [Placement](src/algebra.rs) constrains rank, slot, window or sink. | Choose a free offset at startup. Keep the existing address on reload. |

Concatenating values creates a new logical tensor. Placing independent
outputs in one allocation need not concatenate them. A logical zero is
part of a value. Tile padding is outside it.

[Sources](src/sources.rs) describe available pieces in original coordinates.
A file, host snapshot and staged trainer shards can describe the same
parameter. Several replicas give the planner a choice. Every requested
output window is an obligation, even if its source also feeds another
window. A tied view must explicitly share its backing.

## Standalone use

[`weights::Environment`](src/plan.rs) describes one caller's allowed
commands, transforms, rank, alignment, tile ceiling and scratch budget. A Python
caller can supply a smaller subset. Pie derives the same value in shard
storage. Neither caller passes a hardware target to this library.
A host codec may use SIMD on the machine decoding the file, independently
of the machine that will run the model.

```rust
let plan = weights::plan(schema, &contract, &environment)?;
check_registered_parameters(plan.outputs(), |name| plan.image(name))?;
let resources = reserve_and_pin(plan.memory(), snapshot, destinations)?;
weights::execute(Arc::new(plan), resources.clone(), issue).await?;
publish(resources)?;
```

The caller supplies the schema, registration check, reservations and
a function that starts command batches. Plan one destination rank at a time. An output set can cover a
whole model, one layer or the currently needed experts. The [planner](src/compile.rs)
sees metadata only. It returns a [verified plan](src/validate.rs) after
checking the schedule independently against the request. Only submission
binds live memory. The caller publishes after success.

Standalone clients may refit. A serving worker pins one snapshot for its lifetime.
For a new generation of the same owner, `plan.rebind(schema)` independently
checks a replacement binding and returns a separate plan. Replan if its
structure changes. Refitting TP8 trainer shards into TP4 inference slots
uses the ordinary planner. Select one consistent accessible source for
each required coordinate. The caller arranges transport. Refuse missing
pieces, conflicting replicas and attempts to invert a lossy conversion.

### Explicit conversion

`plan` preserves encodings. It can move fields, reassemble views and
repack storage. `plan_conversion` also accepts explicit numerical expressions
from a standalone caller or [importer](../../tools/importer/README.md). Both paths use the same optimizer,
validator and execution contract. An exact change of dtype still requires
conversion. A physical copy of an existing gain can preserve its group.

Private values form a finite, typed expression graph. For example, two
branches may compute `2*w` and `3*w` and then interleave their results.
Propagate demand backwards. One row of a normalized weight may need all
rows to compute its norm. Keep source scale grids intact through decoding
and compute new scales over complete destination groups. Reject unsupported
rules before reading payloads. There are no runtime loops or user callbacks
in expressions.

### Execution

A [schedule](src/plan.rs) folds regular views, keeps irregular gathers,
shares repeated bodies and coalesces compatible runs. Each merged transfer
retains its original ranges. Peak memory includes every live view, staging
buffer and transform workspace. Free slots can follow file order. Existing
windows constrain placement. A streaming sink acknowledges each complete
image before reuse and controls final commit.

[Execution](src/execute.rs) walks reads, constants, command batches and
finalizations. It verifies payloads and overlaps reads with earlier copies
within the staging bound. Each batch already contains the selected commands.
Keep source coordinates and transform rules alongside them for verification.

The caller advertises supported actions and trusted transforms. Match
each `Call` to a unique revision and ordered access modes. Validate the
semantic roles separately, especially for equal-shaped factors. The caller’s
`issue` function starts a batch immediately. An immediate error guarantees
no start for this batch. Otherwise return a completion future, even after
a possible partial failure. Retain every lease independently of the wait.
On failure, stop issuing work, drain earlier batches and isolate torn copies.
A successful reload must match a fresh load.

## Pie integration

The [server](../server/src/services.rs) can authorize exact named groups
for host reads from the same pinned source. [ShardGroup](../shard/src/group.rs)
verifies the bytes before delivery. Only the [consumer](../tokenizer/README.md)
needs to understand a tokenizer table. Opening a set requires no forward pass.

The [compiler](../compiler/src/lib.rs) projects original parameter coordinates.
The [validator](../validator/src/lib.rs) checks order, version and ownership.
The [compiler](../compiler/src/planning.rs) chooses layouts and slots.
[Storage](../shard/src/storage.rs) checks each requested [assembly](../tensor/src/parameter.rs)
against its projection and builds a lossless contract. The [submitter](../shard/src/storage/weights_io.rs)
binds reserved windows. Each `LoadProgram` pairs a command graph with a
local table of trusted transforms. Preserve table order when resolving calls. The device resolves trusted transforms and checks
the actual ABI inside `submit_load`.
The library has no direct or indirect dependency on `program`, `target` or `device`.
The application selects roots and supplies a snapshot identity. Split
requests by owner and generation. A standalone caller can use the
partition helper to build slices before composing an output.

A weight assembly may describe a logical [source](../command/README.md#streaming)
much larger than the reserved window. Storage supplies the selected
missing pieces in their original coordinates. Resolve only concrete
outputs in the lossless planner. Keep the immutable snapshot pinned
across transfers. The load schedule never evaluates graph routing or
owns the shard's cache policy.

The [checkpoint audit](checkpoint.md) maps existing features to their
owners. [PACT acceptance cases](pact.md) distinguish executable checks
from behavior still specified in natural language.

A standard [header](../ztensor/src/term.rs) already contains the canonical
element type. [Weights](src/lib.rs) checks concrete geometry and adds the
parameter name and version. It can reject a requested physical packing
independently. An unknown extension may be preserved as data but cannot
be served. [Header tests](tests/header.rs) cover both cases.

## One canonical slice

1. [Bind](src/binding.rs) one container or compose explicit selections.
   The model loader can inspect parameters, their declared content and
   original metadata without fetching a payload. It supplies a version
   unique within the owner. Keep the old reader alive for earlier calls.
2. Each source piece carries a [ParameterSlice](../tensor/src/parameter.rs).
   The [reader mapping](src/mapping.rs) checks that request and projects its
   factors. The shard asks for the destination span and temporary bound
   before reserving space. A cache hit cannot reduce the required reservation.
3. [Borrow or deliver](src/delivery.rs) from the pinned generation. A
   verified contiguous image can be borrowed. Otherwise the shard supplies
   an exclusive window, including any internal gaps that the reader zeros.
   Use one assembly contract for interleaved pieces. The canonical reader
   never decides which rows belong to a rank.
4. An optional [repack cache](src/cache.rs) can save repeated work. Its
   storage and quota come from the application. A failed cache lookup
   can trigger a fresh read. A failed source check ends the delivery.
5. [Shard storage](../shard/src/storage.rs) keeps the result private until
   every required slice and upload has succeeded. It decides when to
   publish, retire or reload a copy. An interrupted write can leave bytes
   in the window. The next attempt must overwrite the entire requested span.

## Delivery acceptance cases

The [selection tests](src/binding/tests.rs) run over synthetic header sets.
The [request tests](src/mapping/tests.rs) check identity and projection before
layout planning. [Window checks](src/delivery.rs) exercise capacity and
alignment. [Cache tests](tests/cache.rs) compare keys only. The following
end-to-end cases remain pending while container I/O, general layout spans
and delivery are sketches.

| Contract | Independent check |
| --- | --- |
| [Source selection](src/binding.rs) | Open two roots with the same shard name, offset and tensor name. Rename both. Check the original metadata and bytes separately. Drop one shard and read the other. Listing and cost must issue no payload reads. |
| [Projection](src/mapping.rs) | Compare each selected coordinate and factor path to a full decode. Include the [three QKV pieces](checkpoint.md#a-case-that-crosses-the-boundary), repeated experts, nested gains, bias versus zero point and an empty full tensor with a scalar gain. |
| [Mapping](src/mapping.rs) | Compare physical transpose, dense, permuted, sub-byte, strided, tiled and interleaved output to an independent inverse. Vary the original origin. Reject a stride collision, missing role, arithmetic overflow or a record starting mid-group. For CSR reject bad pointers before following them. |
| [Verified reads](src/lib.rs) | Compare one slice from a file, a mounted chunk seam, a compressed frame boundary, a delayed remote source and a deferred SSD read. Flip an unrequested byte in the same block, then a table page. Without a table corrupt the last byte of the tensor. Reject all three even with a fresh transport checksum. |
| [Borrowing](src/delivery.rs) | Hold a verified borrow through eviction and a new reader opening. Decline an unaligned subrange, another plane order, or a discontinuous source. A corrupt mapped interval must fail. |
| [Cost and writes](src/delivery.rs) | Measure simultaneous scratch on cold and warm paths. Poison the destination and guard its ends. Require exact coverage of fields, tails and gaps, and no changes outside the span. Count a direct borrow separately from a copy. |
| [Cancellation](src/delivery.rs) | Fail the last factor, fail a sink after a successful write, cancel during a fetch and deliver a late completion. No result becomes resident. Retry against the original generation and compare the whole window. |
| [Cache](src/cache.rs) | Race writers and eviction. Substitute a stale version, a different cut or corrupt bytes with a matching candidate checksum. Require independent validation or rebuild. Fail the cache write and complete the verified delivery. Cancel staging and observe no partial entry. |

## Coverage against Pie afa2f16

The [catalog test](../tensor/tests/catalog.rs) pairs each of the 42
[existing names](../../../crates/dtype/src/lib.rs) with a canonical
term and an independently constructed structural type. These historical
names identify test cases. Only import can interpret a legacy placement
and produce a separate layout. A canonical reader rejects the suffix.
Offset-binary state uses the signed code after removing its bias.
Expected split units and byte counts came from running
`quantum()` and `row_bytes(4096)` for each member of `Dtype::ALL`.
These are single-row observations. Multiplying by the row count would
charge shared factors more than once and miss some layout padding.

| Existing behavior | Decision and owner | Acceptance check |
| --- | --- | --- |
| Scalar widths, `elem`, `code`, `bits`, `bytes_ceil` | Retain checked [widths](../dtype/src/lib.rs). Only fixed-width fields can round up individually. Packed arrays round once per plane. | [Geometry](../tensor/tests/geometry.rs) checks invalid widths and overflow. [Factor tests](../tensor/tests/factors.rs) check sub-byte rounding and refuse a fixed width for ternary. |
| [Recursive formats](../../../crates/dtype/src/repr.rs), `plane_widths`, `quantum`, `row_bytes` | Retain [factor paths](../tensor/src/layout.rs) and [row units](../dtype/src/grouping.rs). A cut may read shared factors. A standalone record must contain whole blocks. | Catalog checks all five K formats. [Factor tests](../tensor/tests/factors.rs) cover unequal branches, zero points and shared factors. Geometry checks cuts against individual coordinates. |
| `ALL`, `of_fmt`, `canonical`, `placed`, `fp8_blocks` | Retire closed enumeration as a capability test. Structural equality identifies the value. The [compiler](../compiler/src/planning.rs) checks the operation, exact grouping, layout and target together. | Catalog checks FP8 group shapes. Pending selection tests must distinguish E8M0 from F32 gains and reject unsupported operations even for known types. |
| [Tiled U4](../../../crates/checkpoint/src/recipe.rs) and `+tiled` | Move placement to layout. U4g64 and U4g64tiled have identical values. The legacy weight packing needs its exact lane permutation. Tile size alone cannot identify it. | Pending byte comparison against the old packer. For 17 × 64, pad to 32 rows, with 1,024 code bytes and two 64-byte factor planes. Expose only 17 rows. |
| [PTQ1_0](../../../crates/checkpoint/src/codec/ptq1_0.rs) and `gguf_block` | [Import](../ztensor-compat/src/lib.rs) recognizes the foreign block. Use the standard term `g128_t3_f16_n`. Repack staged trits and trailing F16 into dense arrays or preserve the source under a supported versioned layout. | Catalog checks 28 bytes per 128 values and invalid widths. Pending decode comparison at the stage boundaries 80 and 120. |
| [KV sizing](../../../crates/backend-metal/src/store.rs) and [decoding](../../../kernels/metal/attn/sdpa_paged.metal) | [State](../state/src/lib.rs) supplies the actual head width. Retire the 256-wide default for allocation. Offset-binary nibbles encode signed values. The old unsigned spelling alone cannot identify this format. | Catalog checks two 128-wide heads cost 132 bytes versus 130 for one 256-wide head. Pending device checks must decode nibbles 0, 8 and 15 as −8, 0 and 7 before scaling. |
| [Weight suffixes](../../../crates/checkpoint/src/term.rs) and [bank declarations](../../../crates/poem/src/declare.rs) | Move legacy names to import. Map `.scales` to gain, `.global_scales` to gain of gain and `.biases` by the declared offset role. [Weights](../weights/src/lib.rs) preserves the paths. [Tensor IR](../tensor-ir/src/lib.rs) owns the separate [input scale](../../../crates/poem/src/ops/linear.rs). | [Factor tests](../tensor/tests/factors.rs) check the three NVFP4 planes. Pending graph test must reject missing calibration on W4A4 and allow its absence on W4A16. |
| `Display`, optional serde, `spelling`, `term`, `mangle`, `spells` | Use the [same grammar](../dtype/src/grammar.rs) in model and wire readers. Retire fixed string and eight-plane buffers. Preserve independent wire depth checks. | Standard terms round-trip. [Parser tests](../ztensor/tests/storage.rs) reject debug labels and placed names. Model and guest integration checks are pending. |
| [Guest tags and arithmetic](../../../crates/eta-ir/src/types.rs) | [Guest encoding](../tensor-dsl/src/lib.rs) owns tags and word packing. [Tensor IR](../tensor-ir/src/lib.rs) owns result and accumulator rules. | Pending legacy vectors for tags 0–3, channel 4 and BF16 5, odd BF16 tails, F32 reductions and rounding on scan stores. |
| `rate` and `bpw` | Retire the generic per-row estimate from the allocation interface. A diagnostic may report its assumption. Storage requires a supported mapping and a checked layout span. | A full dense ternary byte holds five codes. PTQ1_0 records cost exactly 1.75 bits per weight including gains. |

## Limits

- The current model declarations round up some final FP8 groups. Standard
  consecutive groups require exact division. Import must reject a partial
  group unless a supported encoding preserves it. Two-dimensional tiles
  allow partial edges. No silent padding or conversion after import.
- The old format builder could spell NF4, arbitrary exponent formats,
  and codebook IDs outside its served catalog. A name
  or bit rate cannot establish their values. Reject unrecognized semantics
  until the interpretation and a test vector are available.
- The dtype core remains `no_std` and uses `alloc` for recursive types and paths.
  The old allocation-free enum and optional serde feature are retired.
  The [general planar span](../tensor/src/layout.rs) is still a sketch. The catalog
  checks term parsing and geometry. Byte permutations and hardware remain untested.
