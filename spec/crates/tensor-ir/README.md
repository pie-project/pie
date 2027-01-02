# One graph before and after specialization

[Workspace](../../README.md) · [Types](src/axis.rs) · [Operations](src/operation.rs) · [Migration cases](audit.md)

A model, a guest and a specialized rank all use [Graph](src/lib.rs).
A graph describes values and effects. Checking one does not authorize it
to read a particular owner's input.

## Follow a readout

```text
x       : f16[T, H]         T names token rows
readout : Index<T>[R]       R names result rows
y       = gather(x, readout)
y       : f16[R, H]
```

If `readout = [2, 0, 1]`, both axes have length three. Substituting
three for each length must leave the axes distinct. Otherwise `x + y`
would pair unrelated rows. A second gather can use a different index
vector to bring another input onto `R`. Repeated rows are legal.
Inverting a mapping requires proof that it is a permutation.

Use dense axes where position suffices. Named axes refer to a graph-local
length table. A length can be fixed, symbolic, a checked size expression
or a scalar produced earlier. An estimate never defines an extent.
`Index<T>` refines an integer value. Segment boundaries can equal the
length of the source. Element indices must stay below it.

## What an operation promises

| Families | Rule |
| --- | --- |
| `Const`, `Iota`, `Map`, `Cast` | Make scalar expansion, conversion, precision and rounding observable. A select requires both values to exist. |
| `View`, `Concat`, `Gather`, `Scatter` | Preserve coordinate correspondence. Check predicates before indexing. Declare fill, collisions and write order. |
| `Reduce`, `Scan`, `Order`, `Contract` | Name the paired axes, segment boundaries, identities and numerical rules. A scan has a pure body and separate carry and emitted values. |
| `Random`, `Merge` | Key draws by logical sample. Require exactly one defining arm for each required coordinate. |
| `State`, `Channel`, `Communicate` | Order conflicting effects even when there are no tensor results. An empty local batch can still have peer obligations. |

A guard controls whether an operation may read inputs or change anything.
Split only if every read is covered. A convolution can need neighbors,
a scan needs its incoming carry and a dynamic gather may need the whole
source. A state port names versions. A channel read observes the head,
a take consumes it and a put can feed later operations in that step.
The [runtime](../runtime/src/state_store.rs) publishes confirmed changes.

## Pixels and samples

A patch, a merged block, a destination row and the position of the next
word can all have different lengths. Use independent axes, typed index
maps, coordinates and validity. A mosaic may produce no direct row for
an intermediate tile. Check overlaps and required coverage according to
the graph. A temporal expansion preserving the first frame can use
`1 + (n - 1) × factor`. Reject underflow in `CheckedSub` before use.

Express patch order, interpolation, rotations, convolutions and voxel
attention with the [existing algebra](audit.md). Retain fixed arithmetic,
learned bases and rounding in the graph. The [caller](../media/audit.md)
chooses frames and composes any optional transforms.

## Attention is a function

The [builder](src/library.rs) emits guarded gathers or state reads, score
contractions, reductions and a merge. Query and key segments can differ.
Read permission precedes every lookup. Visibility decides which scores
enter normalization. The reporting mask acts afterwards. Reporting one
of two equal scores must return ½. A score-only sink contributes mass
without a KV read. A segment with no mass returns zeros and negative
infinity for its base-two log-sum-exp.

A [registered cover](../compiler/src/registry.rs) may implement the entire body.
It must preserve extra outputs, reads and rounding. A grouping hint can
disappear. A device can instead use bounded passes, or report insufficient
capacity or support. No step requires a full score matrix.

## Who checks what

1. The [model frontend](../model/src/poem/mod.rs) and [guest host](../inferlet-host/src/lib.rs)
   submit definitions to the same checker. The host also checks resource grants.
2. The [compiler](../compiler/src/lib.rs) binds known lengths, resolves
   options, packs rows and projects a rank. The [validator](../validator/src/lib.rs)
   checks the relation to the original graph and then the actual attempt.
   Only the shard retains caller correspondence for execution.
3. [Compiler lowering](../compiler/src/planning.rs) selects and verifies
   implementations. The device checks build limits before submission.
   A failure leaves the program unchanged and stops the attempt.

The [axis tests](tests/semantics.rs), [binding tests](../compiler/tests/shape.rs)
and [scalar reference cases](../reference/tests/attention.rs) run today.
The full checker, graph builder and end-to-end comparisons remain sketches.
