# Input identity

Reuse requires separate answers to three questions.

1. **Did the same inputs produce these rows?** Compare [trusted evidence](src/identity.rs)
   for exactly the range being considered. Include effective positions,
   routing, visibility, options, prior state and ordered channel values.
   A prefix can depend on later samples or a whole picture. Compute
   its dependency set before comparing it.
2. **Can this state be used here?** Check [computation, contributing
   parameters, numerical rules and layout](src/lib.rs). A different
   partition needs a verified lossless mapping.
3. **Does this owner still have permission?** The [runtime](../runtime/src/state_store.rs)
   checks scope, generation and confirmed progress. Compatibility alone
   grants nothing.

Compare logical typed content or immutable identities with a trusted
issuer and revision. Never accept a guest-provided identifier as proof.
A device value without reliable evidence can still run. Skip sharing it.
An empty known input set and an unknown set are different.

The transformation cache can depend on the encoded source, selected
frames, ordered transforms and rounding. State depends on what the graph
actually read. Two encodings yielding identical logical inputs can share
state when all other checks pass. Moving the same pixels to another time
can invalidate reuse. Physical batching and addresses carry no meaning.

[Counterexamples](tests/identity.rs) · [Pending range and sharing checks](../media/audit.md#execution)
