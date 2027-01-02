# Grammar

A [constraint](src/lib.rs) recognizes complete **decoded text**. Compile
it with a particular tokenizer, output policy and resource limits. Keep
mutable progress in a separate matcher for each request or search branch.

For example, IDs 9 and 11 can store `▁re` and `▁a`. The complete output
is `re a`. Matching the text ` re a` from a fixed byte table would allow
the wrong language. A fast trie is valid where it preserves decoder
transitions. Report unsupported combinations if equivalence is unknown.

## Observable rules

- The matcher and the application must see the same text, including
  initial spaces, cleanup and incomplete characters. Fork, reset and
  undo cover both parser and decoder. Stop IDs are explicit control
  events. They never enter the output. The application must use the
  same convention when rendering a result.
- A legal next ID can still lead to a complete match. Inspecting a
  [mask](src/mask.rs) has no effects. Finishing a copy tests completion.
  JSON `1` can end or continue as `12`. A consumed stop ends the match.
  The empty allowed set cannot authorize an arbitrary sample.
- A rejected multi-ID append reports the first failing index and changes
  nothing. Rollback returns the actual number undone. Inserting literal
  text at a stable boundary starts a new token history.
- The application owns stop selection, sampling, tool transitions,
  intersections and stand-ins. It checks the selected output width and
  remaps IDs explicitly when needed. The [guest SDK](../inferlet/src/text.rs)
  fits a packed mask only after that check.
- The host can reuse immutable compiled work under equivalent source,
  options, token mapping, decoder behavior and authority. It rechecks
  limits on every use. No process-wide compiler chooses a default codec.

## Session lifetime

The [client](../client/src/matcher.rs) can send a source without loading
a codec. The [server](../server/src/lib.rs) lends an exclusive session
slot. At first use the [host](../inferlet-host/src/text.rs) binds it to
a guest-selected handle. Later borrowers must match its binding. Fork
copies progress independently. On cancellation return confirmed progress
once. Keep uncertain loans inaccessible until reconciled.

[Finite checks](tests/semantics.rs) cover mask bounds and the first-space
counterexample. Full language compilation, partition equivalence, rollback
and cross-store tests remain [migration checks](../tokenizer/audit.md).
