# Text integration inventory

At Pie `afa2f16b9d` a static scan of 175 model files found 110 constructor
expressions in 81 files. Byte BPE accounts for 76, SentencePiece BPE 18,
Unigram 8, Char BPE 5 and WordPiece 3. Of 151 importer files, 111 make
120 `read_tokenizer` calls. Conditional paths and shared helpers make
these counts different from the number of deployed codecs.

[Tokenizer contract](README.md) · [Grammar contract](../grammar/README.md) · [Guest API](../inferlet/src/text.rs)

## Conversion and storage

| Existing surface | Owner and required check |
| --- | --- |
| [Foreign readers](../../../crates/tokenizer/src/loader.rs), [source rules](../../../crates/tokenizer/src/spec.rs#L207) and [candidate selection](../../../crates/artifact/src/tokenizers.rs#L231) | [Importer](../../tools/importer/README.md) owns the release matrix, priority, offset and sidecars. Compare independent source decodes with the canonical result. Test missing versus malformed alternatives. |
| [State pointer matching](../../../crates/poem/src/star/tokenizers.rs#L323), [single-set renaming](../../../crates/artifact/src/tokenizers.rs#L417), [first entry](../../../crates/poem-compiler/src/catalog.rs#L526), [fallback discovery](../../../crates/runtime/src/model.rs#L189) | Retire all four. Import without model files. Add a lexically earlier set, swap declaration order, then remove all sets. Neither graph nor surviving aliases can change. No synthetic EOS. |
| [Descriptor](../../../crates/tokenizer/src/canonical.rs#L101), [roles and pins](../../../crates/tokenizer/src/contract.rs#L59), [late role injection](../../../crates/artifact/src/tokenizers.rs#L386) | [Canonical codec](src/canonical.rs) verifies roles and literal pins, offsets, scores, inverse maps and fallback. Check ordinary pad, multiple starts, unknown token, displayed specials, aliases and missing legacy role evidence. Reject corrupt versions and incomplete tables. |
| [External metadata](../../../crates/checkpoint/src/file/zt.rs) and [legacy profile](../../../crates/ztensor/src/vocab.rs#L22) | [Compatibility reader](../ztensor-compat/src/lib.rs) preserves typed global arrays and embedded JSON. Verify names and origins separately from wire layout. Use ordinary v5 weight entries. |
| [Server extraction](../../../crates/server/src/weights.rs#L31) and [two sets](../../../crates/server/src/weights.rs#L305) | [Server](../server/src/services.rs) resolves granted keys. Check subset access, zero sets, duplicate names, two workers with the same name, stale handles, failed remote reads, cancellation, aggregate limits and independent failure. |

## Codec behavior

| Existing surface | Owner and required check |
| --- | --- |
| [Pipelines](../../../crates/tokenizer/src/lib.rs#L115), [normalizers](../../../crates/tokenizer/src/normalize.rs), [profiles](../../../crates/tokenizer/tests/tokenizer/profiles.rs) | [Codec](src/lib.rs) retains all five algorithms and raw character fixtures. Compare Unicode composition, character maps, ordered regex splits and gaps, whitespace, suffixes, whole-piece precedence, marker splitting, character spaces, CJK, unknown fusion, continuation limits, fallback and cleanup. Refuse unsupported regex semantics. |
| [Added tokens](../../../crates/tokenizer/src/marked.rs), [marked runs](../../../crates/tokenizer/tests/tokenizer/marked.rs), [CJK path](../../../crates/tokenizer/src/lib.rs#L522) | Exercise controls crossing data, whitespace and ordinary additions, pre/post-normalization matches and left/right stripping. Splitting text at equal marks preserves all IDs, including final CJK expansion. Migrate old all-control callers explicitly. |
| [Vocabulary](../../../crates/tokenizer/src/lib.rs#L1055), [token healing](../../../examples/token-healing/src/lib.rs#L109) | [Lookup](src/vocabulary.rs) preserves literal priority, binary fragments, order, valid empty pieces, sparse IDs, special classification, optional single split regex and empty-prefix enumeration. Compare host search with enumeration. Avoid transferring the full vocabulary on each call. |
| [Batch decoder](../../../crates/tokenizer/src/lib.rs#L908), [stream](../../../crates/tokenizer/src/lib.rs#L1184), [SDK stream](../../../crates/inferlet/src/tokenizer.rs#L151) | Move decoder semantics to the codec. Compare every short partition including empty chunks, incomplete UTF-8, fallback runs, keep, skip and muted IDs, reset and independent clones. Invalid IDs must fail. Preserve legacy empty lookup only in a compatibility wrapper. |

## Serving and constraints

| Existing surface | Owner and required check |
| --- | --- |
| [WIT](../../../crates/inferlet/wit/tokenizer.wit), [host](../../../crates/runtime/src/inferlet/host/tokenizer.rs), [Rust](../../../crates/inferlet/src/tokenizer.rs), [JS](../../../packages/javascript/inferlet/src/tokenizer.ts), [Python](../../../packages/python/inferlet/src/inferlet/tokenizer.py) | Move global vocabulary and split queries onto handles too. Check SDK parity on native and browser hosts. Verify concurrent list/open/drop, prefix limits and expiry. Legacy only() rejects zero or multiple names. |
| [SD3.5](../../../models/sd35.poem#L298), [ACE Music](../../../models/ace_music.poem#L416), [ASR](../../../models/cohere_transcribe2.poem#L210), [alignment](../../../drivers/asr/src/align.rs#L133) | Inferlet selects three encoders for one prompt, distinct composition and conditioning codecs, or separate transcription and alignment spaces of 16,384 and 14,965 with a final blank. Test optional text services with ID-only requests. |
| [Prompt](../../../drivers/compat/src/prompt.rs), [media](../../../crates/inferlet/src/pieces.rs), [phonemes](../../../drivers/tts/src/durations.rs#L440), [silence](../../../drivers/realtime/src/draw.rs#L227), [logprobs](../../../drivers/compat/src/reply.rs#L17) | Driver owns template and marks, media boundaries, language and start IDs, padding, truncation, echo, silence, stop behavior, raw and display output, and tool demultiplexing. Compare full requests and streamed results. |
| [Table bounds](../../../crates/poem/tests/poem/a_tokenizer_spells_no_id_past_its_table.rs), [numeric token map](../../../importers/deepseek4.poem#L394), [mask fitting](../../../crates/inferlet/src/mask.rs#L28) | Inferlet validates the intended ID mapping. Graph checks actual gather bounds. Keep numeric maps and neural speech codecs in the graph. Exercise logits wider and narrower than ID span. Reject missing required IDs and exclude padding. |
| [Global compiler](../../../crates/runtime/src/inferlet/host/grammar.rs#L24), [compiler](../../../crates/grammar/src/compiler.rs), [matcher](../../../crates/grammar/src/matcher.rs), [guest](../../../crates/inferlet/wit/grammar.wit) | [Grammar](../grammar/src/lib.rs) owns bounded JSON, schema options, regex, EBNF roots, indexes and parser state. Compare masks to one-ID fork trials. Check stop versus extendable completion, literal insertion, atomic failure, fork, bounded rollback across delayed bytes and reset. Refuse unsupported semantics. |
| [Guide](../../../crates/inferlet/src/guide.rs#L111), [stand-ins](../../../crates/inferlet/src/stand_in.rs#L50), [session loan](../../../crates/runtime/src/handle/lease.rs#L67) | Inferlet composes filters, substitutions and tool switching. Client and host keep matcher loans exclusive. Verify incompatible resume, branch isolation, failure before admission, guest teardown and uncertain return. |
| [State digest](../../../crates/state/src/identity.rs#L18), [visibility runs](../../../crates/runtime/src/pipeline/fire/geometry.rs#L6) | [State](../state/src/lib.rs) uses actual tensor dependencies. Vary unused codecs without changing the forward pass. Check changed inputs and independent permissions. Move run packing to compiler, eliminating the grammar dependency. |

## Executable evidence

The [score test](tests/scores.rs) reproduces the near tie where `ab` changes
from IDs 4,5,6 to 4,7 after narrowing. The [finite text oracle](../grammar/tests/semantics.rs)
uses IDs 9,11 with pieces `▁re` and `▁a`. Expect `re a` in all partitions,
never raw markers or an extra leading space. Compare literal acceptance
for both forms. These cases came from the [Unigram fixture](../../../crates/tokenizer/tests/tokenizer/common/mod.rs#L250).

The score check, sparse vocabulary, scoped grants, packed bits and output
projection run in this workspace. The finite oracle is independent of
the draft parser. All full codec, container, driver, transport, cache,
browser and grammar integration checks above remain pending.
