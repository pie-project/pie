# Splitting a call

The runtime chooses calls. The compiler derives a [rule](src/split.rs)
from a registered graph. The [validator](../validator/src/lib.rs) checks
the rule at registration and the actual partition on every attempt.
The group intersects the verified limits across ranks. The scheduler
can query those rules without running a trial compilation.

For example, three tiles of 1,600 patch rows each exceed a ceiling of
4,096 even though each fits. A missing bound permits any otherwise valid
size. A ceiling of zero allows no positive contribution. Never confuse
an impossible call with temporary pressure or a scheduling preference.

1. Start from the full authorized [call](src/lib.rs). Keep the input
   axes, positions, indices, visibility, output windows and effect order.
2. A rule may produce several pieces. Each records what to read and
   which local results map to which original coordinates. Two pieces of a convolution
   may both read rows 4 and 5. Retain those rows exactly once in the
   output. Preserve phase, edge padding, groups and any carry.
3. Select only pieces whose predecessors have completed. Revalidate
   current grants, limits and the original partition. A retry has a new
   attempt ID and the same logical destinations. Overlap cannot duplicate
   a state write, channel take or random choice. If several pieces write
   disjoint rows of one update, stage them privately under the same
   successor version. Publish once after all required rows and ranks
   confirm. A channel action remains indivisible.
4. Assemble results at their original coordinates. Resume only confirmed
   regions whose [dependencies](../state/README.md) still match and which
   stay unchanged under the permitted extension. A completed tail may
   still need recomputation if new input changes the boundary.

Refuse an unproved partition. The runtime can choose whole execution if
it fits. It cannot shorten the caller's input. The [coverage test](tests/split.rs)
checks the one-axis projection against independent per-cell counts. Full
graph equivalence, multidimensional crops and distributed attempts remain
[acceptance cases](../media/audit.md#execution).
