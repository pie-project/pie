# Tokenizer

One [codec](src/lib.rs) turns marked text into IDs and back. It owns
the rules needed to interpret those IDs. It has no Pie library dependencies.
A worker may offer zero or many codecs. The application can use several
on the same prompt. Adding one cannot rename or change another.

## Open and use a codec

1. An offline [importer](../../tools/importer/README.md) supplies a
   [definition](src/canonical.rs) and any required literal-to-ID pins.
   Validate them before writing deterministic, self-contained tables.
   The source format, discovery paths and recipe stay offline.
2. The application gives [server](../server/src/services.rs) named grants.
   Each maps exact table aliases to immutable keys and a byte limit.
   [ShardGroup](../shard/src/group.rs) reads from the pinned registration.
   A table outside the graph needs no graph parameter. A numeric lookup
   table read in a forward pass still needs one.
3. The [host](../inferlet-host/src/text.rs) lists authorized names and
   opens a set on demand. A partial set fails independently. No guest
   receives a reference to raw model storage. Each guest gets its own
   handles. The host can share checked immutable data under matching
   permissions, snapshot, name and rules.
4. The [inferlet](../inferlet/src/text.rs) chooses codecs, roles and ports.
   A set opened for word alignment can differ from one used for speech
   recognition. An application that already has IDs can omit this service.
   Opening a codec never supplies a new model weight.

## Three different observations

A stored piece can be `▁re`. Its [lookup bytes](src/vocabulary.rs) can be
` re`. At the beginning of a sentence the decoder can emit `re`.
Keep those operations separate. A vocabulary has a set of valid IDs and
a declared span. An embedding table and a particular output can have
different widths. Check the required input and output mappings before
use, including reserved IDs, blank classes and padding.

Use one continuous marked run between media or explicit ID insertions.
Plain `encode` takes data. Only a template can mark control text. The
codec preserves ordinary merges across marks and tracks which characters
can form a control token. The application chooses padding, truncation,
prompt syntax, start sequences, silence and termination.

Batch decode must equal every partition into streaming calls followed by
one finish. Each branch owns its pending text. A [grammar](../grammar/README.md)
uses the same decoder policy. The prompt cache includes template, role
and encoding choices. Cached tensor state follows the actual graph inputs
and history under [state compatibility](../state/src/lib.rs).

## Verification boundaries

The [score check](src/canonical.rs) compares score bits in ID order.
Check the ID mapping separately. The [lookup tests](src/vocabulary.rs)
distinguish a missing ID from an empty token. Tests of complete codecs
must use an independent reference as well as comparing chunks with
batch output, since both paths may share one decoder.

See the [migration inventory](audit.md) for existing behavior, executable
checks and remaining integration cases.
