# Working on the specifications

- Read the [crate map](README.md#crate-map), the owning manifest and the
  relevant [design notes](https://github.com/pie-project/design/tree/main/notes).
  Trace the caller and the failure path before changing a signature.
- Audit existing behavior before declaring a specification complete.
  Compare the current public API, real call sites and tests, including
  optional features and failure paths. Record each behavior as retained,
  moved to a named owner, or deliberately retired with a reason. Link
  the contract and its acceptance check. Mark untested cases and unresolved
  decisions explicitly. Preserve required behavior without copying the
  implementation or carrying known bugs into the new interface.
- Keep the 53 crates flat. A transitive dependency gives no permission
  to import it. Coordinate shared types and feature changes before
  dividing implementation work. Keep this workspace independent of
  current Pie internals.
- Write public boundaries in Rust and rules in plain English. Put
  requirements in contracts, including refusal, partial success and
  cancellation. Keep examples and replaceable algorithms in sketches.
  Give a short reason for a surprising constraint.
- When implementing an agreed contract, replace its sketches. Propose
  changes to the contract, crate graph or external dependencies separately.
  Resolve ambiguity at the owner. Never invent a fallback, workload,
  tolerance or hidden configuration value.
- Review third-party versions, features, target support and lifetime
  assumptions with the owning crate. Keep Wasmtime stores in the host.
  Choosing a channel library does not commit clients to its executor.
  Only the specification tool currently uses external packages.
- Derive a check independently from the observable contract. Keep
  duplicate, stale and missing events in the test space. Preserve
  counterexamples and report assumptions and bounds.
- Run [the checks](checks/run.sh) and review both feature sets. Report
  what ran and what remains unverified. A draft build establishes no
  hardware behavior or performance.
