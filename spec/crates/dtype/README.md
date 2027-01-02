# What an element means

A [dtype](src/lib.rs) is the in-memory structure of a canonical type.
It identifies the codes, grouping, gain and optional bias or zero point.
Each factor has its own type. A new format that uses these building
blocks requires no change to this crate.

For example, `g128_t3_f16_n` groups 128 ternary codes under one F16
gain. A [slice](../tensor/src/layout.rs) covering positions 127 and 128 needs both
original gains. Neither the type nor the slice determines how many bytes
a device must allocate. The [grouping rules](src/grouping.rs) determine
which codes share a factor.

## Type names

Each standard type has one [canonical term](src/grammar.rs).
Use it verbatim in model source, configuration, CLI arguments, API type
fields, serialized names, logs and error signatures. Keep typed APIs
structural. Binary protocols can use their own validated type tags.

- **Input.** A textual parser, including `FromStr`, accepts a name only
  when formatting the result reproduces the exact input. Reject aliases,
  case variants, whitespace and layout suffixes. Never normalize them.
- **Output.** `Display` and `to_string()` emit only the canonical term.
  A layout change preserves that spelling. A debug string is never a
  serialization format.
- **Debugging.** A diagnostic may append a verified label to the term.
  Keep this lookup one-way and outside the type. Omit a label if several
  names fit or if it implies a packing the caller cannot verify. Changing
  the label cannot change equality, hashing, cache keys or kernel choice.

Only [import](../ztensor-compat/src/lib.rs) reads a foreign name under
its source format. A standard type field never accepts that name.
Versioned extension IDs identify separate semantics outside the grammar.

## Boundaries

The [grammar](src/grammar.rs) parses and prints the same structural
type for all callers. [Graph values](../tensor-ir/src/lib.rs) can have
symbolic shapes. [Execution tensors](../tensor/README.md) have concrete
shapes. Both use the same DType.

[ztensor](../ztensor/src/term.rs) restricts the vocabulary and nesting
depth by file version. A new scalar in this crate grants no wire support.
[Weights](../weights/README.md) uses the standard type unchanged and
checks each requested destination layout separately.
