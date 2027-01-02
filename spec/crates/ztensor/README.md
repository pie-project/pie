# What carries over to ztensor v5?

The [wire specification](https://github.com/pie-project/design/blob/main/ztensor/v5.md)
defines valid files. The Rust contracts define what callers can rely on.
The baseline is [Pie at afa2f16](https://github.com/pie-project/pie/tree/afa2f16b9d4abfd42bad8703acda6b56e5b68e3c/crates/ztensor).
Its parser reads **version 4**, despite the older crate version and README.

## File types

The [header](src/term.rs) holds either a standard [DType](../dtype/README.md)
or a versioned extension ID. Standard terms use the shared parser.
Version 5 admits its own leaf set and at most eight groups per path.
Enforce both rules before reading and writing, including for types built
in code. Layout, compression and extension handling remain local to this
crate. No execution tensor or parameter identity enters the file.

## Signed ternary

`t3` is a standard [leaf](../dtype/src/lib.rs) with values −1, 0 and +1.
`u3` is a three-bit unsigned integer. Both are legal in codes, gains and
offsets. In `g128_t3_f16_n`, 128 codes share one F16 gain. The term
has no information about the layout of the original source.

The [dense layout](src/layout.rs) stores each value plus one as a base-3
digit, least significant first. Pack five digits per byte across rows and
groups. A byte with m digits must be below 3^m. Reset at each array.
The [tests](tests/ternary.rs) cover all byte values for all five tail
lengths, as well as the difference between `t3` and `u3`.

A source that interleaves codes with gains can use the same standard
term and an explicitly supported versioned layout. A dense writer must
repack the values. An encoding can only restore bytes.

## What can a reader trust?

1. Opening a root validates the index and declared ranges. It does not fetch the model.
2. A [location](src/read.rs) identifies raw storage. A direct borrow also requires
   contiguous, stable memory. A checked read verifies the requested bytes against
   the pinned generation. A missing shard can fail one read without affecting another.
3. [Layout checks](src/layout.rs) establish whether those bytes can be used as
   values. Changing a high padding bit and recomputing the checksum still produces
   an invalid u4 tensor. Check CSR pointers before following them.
4. [Weights](../weights/src/lib.rs) resolves model names and versions, checks
   the selected types and transfers each slice with its factors. Only the
   application chooses source locations and supplies resolvers.

## Regression inventory

Each row names a [v4 integration test family](../../../crates/ztensor/tests/ztensor).
The last column describes executable v5 coverage today. **Pending** means the
behavior has a contract but still needs implementation and a test.

| Family | Required behavior or deliberate change | Executable v5 coverage |
| --- | --- | --- |
| container | [Index](src/wire.rs) rejects truncation, corruption, size mismatch and partial aliases. Tied views must each validate. | Footer, bounds and alias rules. Full round trip pending. |
| canonical | Deterministic CBOR, exact UTF-8 names and zero padding. Payload order is independent of key order. | Name comparison and plane ranges. CBOR and padding validation pending. |
| capabilities | [Readers](src/read.rs) distinguish location, borrow, decode, verification and eviction. Corrupt one gain byte and require failure. | Thread sharing checked at compile time. Mapping and corruption pending. |
| profiles | [Recursive types](src/term.rs), CSR, permuted storage, block checks and optional seekable Zstd. Unknown descriptors survive a stored copy or the copy fails. | Plane and block geometry. Interpretation and codec tests pending. |
| content_digest | [Declared content](src/wire.rs) retains shape, type, layout and decoded checksum across relocation and compression. | Comparison tested. Authentication belongs to distribution. |
| sharding | The application resolves IDs. Accept immutable linked payloads, verify table ownership and detect changed shards. | Source isolation and table ranges. Resolver and full audit pending. |
| memfs | Inject a chunked or lazy source per instance. Read through empty and split chunks. Surface fetch errors and respect the supplied cache budget. | Pending. |
| merge | [Weights](../weights/src/lib.rs) keeps each original root after selection and renaming. Reject duplicate primaries and preserve explicit sidecar precedence. | Pending. |
| streaming | [Writer](src/write.rs) accepts planes or a stream. Vary chunk sizes and check identical decoded content. Reject short, long and unfinished streams. | Pending. |
| publish | Interrupt at each seal and commit. Readers observe a complete generation. Prior readers can still resolve their shards. | Pending. |
| append | Build a replacement root from selected old entries and new writes. Dropping the writer discards unpublished work. In-place mutation is retired. | Pending. |

The [range tests](tests/storage.rs) and [v5 vectors](tests/v5.rs) exercise
individual rules. The old unit suites also motivate bounded CBOR decoding,
page exclusivity and lazy fetch tests. Repeat those tests
with live sources when the sketches are replaced.

## Compatibility boundaries

The container and its [CLI](../../tools/ztensor/README.md) have no
Starlark dependency, including through model code. An importer can store
tokenizer tables as ordinary named weights. Only their consumer assigns
meaning to those names.

- **Version dispatch.** Read the common final 16 bytes before choosing a parser.
  [Import](../ztensor-compat/src/lib.rs) handles v4's 40-byte footer, data-only
  shards and optional digests. Rebuild the index for v5's 32-byte footer,
  mandatory decoded checksum, 256-byte payload alignment and power-of-two
  verification blocks of at least 4 KiB. A v4 file is never upgraded by editing
  the version word. Keep any required stronger checks outside the container.
- **Legacy profiles.** Translate `laid` into an explicit permutation or lossless
  repack. Keep tokenizer and config roles with the application. Validate GGUF
  block sizes, codebooks and type associations during import. A custom type
  requires a versioned ID and explicit layout. Refuse an unsupported interpretation.
  A byte-preserving copy alone gives no permission to serve it. The
  [extension contract](src/extensions.rs) keeps application-selected
  handlers local to one reader or writer. Test the same custom ID on two
  isolated readers, with its handler installed on just one.
- **Physical access.** [Browser boot](../../../packages/javascript/server-web/rust/boot.rs)
  needs lazy ranges. [Serving](../../../crates/checkpoint/src/file/serve.rs)
  needs verified blocks and safe page hints. [Model composition](../../../crates/checkpoint/src/file/zt.rs)
  needs root-scoped names. None requires a global path registry, automatic
  directory discovery or a dependency from ztensor on the runtime.
