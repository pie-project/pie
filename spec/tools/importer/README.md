# Import a release

[Model](../../crates/model/README.md) · [Weight planning](../../crates/weights/README.md) · [Container tool](../ztensor/README.md)

`tools/importer` is an offline executable outside the library inventory.
It embeds Starlark so the shipped converter works without Python. Other
producers can write the same canonical artifact. The artifact is the
only interface between conversion and model opening.

1. Accept an explicit recipe, source, conversion options and destination.
   Read foreign headers and release metadata through `ztensor-compat`.
2. Evaluate `importers/<family>.star` with import-only helpers. The recipe
   declares output names, shapes, types, order and transformations. Reject
   missing companions and conflicting inputs. A release cannot supply code.
3. Give the source metadata and output requirements to `weights`.
   Use `plan_conversion` for explicit numerical changes, `plan` for
   value-preserving delivery and `execute` with the tool's resources.
   Store tokenizer tables as named weights.
4. Check the results against the recipe and publish with the `ztensor`
   writer. On failure preserve the prior artifact. A separate consumer
   checks the artifact against a user-selected graph when opening it.

The tool has no dependency on `model`, including through another library.
Reject loads outside the recipe tree, including transitive loads. No
model catalog, evaluated configuration, state, callback or graph may
supply conversion rules. A shared dimension comes from release metadata
or an explicit conversion argument. A recipe never selects a serving variant.

## Tokenizer conversion

A recipe names each set and the exact release resources to use. A source
may supply the pipeline or need explicit rules. Conflicting declarations
fail. Select candidate paths in declared order. Only absence permits a
declared alternative. Pin outside files to the supplied origin and revision.
Never evaluate `s.tokenizer` or rely on the number of sets to derive a name.

| Source | Preserve or supply |
| --- | --- |
| Hugging Face JSON, SentencePiece model | Normalization, splitters, added tokens, character maps, whitespace, unknown and fallback behavior |
| tiktoken, Tekken | Rank bytes, reserved ranges, version-specific special tokens and companion settings |
| GGUF tables or embedded JSON | [Source-global metadata](../../crates/ztensor-compat/src/lib.rs), original scores, token types and merge order |
| Vocabulary list, vocabulary with merges, character map | Explicit encoding, ordering, sidecars, split rules and special IDs |

Apply any shift exactly once, including unknown and reserved IDs. Resolve
ordinary additions, displayed specials, named roles and pinned literals
before [building the codec](../../crates/tokenizer/src/canonical.rs).
Store all its tables under one stable name. Validate an independent reload
without recipes or model code. Reject an unavailable legacy rule or lossy
conversion. See the [audit](../../crates/tokenizer/audit.md).

## Migration checks

- Move conversion and release catalog matching out of the
  [current CLI](../../../tools/ztensor/src/main.rs). Rename recipes,
  local loads and helpers together. Update discovery, packaged catalogs,
  archives and installed trees. Fail if a `.star` entry is missing.
- Seven legacy files load model code directly. Remove unused loads in
  [Qwen](../../../importers/qwen35.poem) and [MiniMax](../../../importers/minimax_h3.poem).
  Preserve [voice order](../../../importers/kokoro.poem), [listener dimensions](../../../importers/qwen3_tts.poem),
  [encoder constants](../../../importers/omnivoice.poem) and [upsampling](../../../importers/moss_sound2.poem)
  using conversion data and [local helpers](../../../importers/lib/vocoder.poem).
  Include all 17 entries that reach these loads.
- Remove the [automatic model lookup](../../../crates/poem/src/star/program.rs#L4551)
  and [injected dimensions](../../../crates/poem/tests/poem/an_importer_is_handed_its_family_s_dimensions.rs)
  across all 127 legacy entry points. Run conversion with no model tree,
  model library or Python. Compare canonical names, types, shapes, values
  and scale associations. Test a forbidden indirect load.
- Remove recipes and open the artifact independently. An incompatible
  variant must fail at opening without changing conversion results.

These acceptance checks are pending the tool migration. Counts describe
the audited legacy tree.
