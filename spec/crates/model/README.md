# Model

A [Model](src/lib.rs) binds a checked graph to one immutable source
snapshot. The graph states what to compute. The binding establishes
which declared parameters supply the graph. Multiple models can share
a graph or a reader. Opening one never activates it.

```rust
let model = Model::new(graph, sources)?;
```

The graph is the user's complete startup selection. With the optional
`poem` feature, `Model::from_poem(definition, sources)` takes an explicit
variant and its arguments. The [frontend](src/poem/mod.rs) fixes the
computation and required keys before looking up their versions. Model
code has no access to the schema. Both paths check the same bindings.

## What binding guarantees

- A text variant never acquires vision by finding a projection in the
  package. A vision variant requires every declared weight, even for
  a text-only first request. Missing, ambiguous or incompatible keys
  fail opening. Extra keys cannot enable features.
- Check name, shape, canonical dtype and version against one snapshot.
  Preserve selected weightless components. Never use device support
  to choose a smaller variant.
- Calls can vary inputs, masks and outputs. They cannot supply or
  replace parameters. Start a new worker to change the model. Derive
  identity from the effective computation and binding. State reuse
  also requires compatible history and authorization.
- The shard may fetch only the expert rows used in this batch. Delivery
  verifies the bytes. Reading fewer rows leaves the binding unchanged.

Named tokenizer tables use ordinary [weight sources](../weights/src/sources.rs).
Only explicit graph inputs participate in computation. The host resolves
a guest grant for a particular set and version. The [codec](../tokenizer/README.md)
checks the tables. The inferlet selects the codecs and their ports. Models
with zero or several tokenizers use the same constructor. No model-wide
vocabulary size can substitute for the shape of a selected output.

## Coverage and migration

[Binding tests](src/binding.rs) check exact declarations, unused keys,
partial groups and lookup failures without payloads. The frontend and
service integration checks below remain pending.

| Existing behavior | Required check |
| --- | --- |
| [Optional vision](../../../crates/poem/tests/poem/a_program_serves_the_parts_its_checkpoint_holds.rs) and [exclusive drafters](../../../crates/poem/tests/poem/a_program_serves_one_drafter_of_a_group.rs) | Retire discovery by presence. Reject unspecified, unknown or conflicting variants. Open text with surplus vision keys. Fail vision with zero or partial keys. Preserve selected weightless components. |
| [Deployment](../../../crates/poem-compiler/src/catalog.rs#L67) and [target-specific tracing](../../../crates/poem/src/star/program.rs#L1297) | Record once and compile for two targets. Reject an unsupported signature without changing the model. |
| [Identity and reload](../../../crates/server/src/weights.rs#L63) | Retire live replacement. Compare direct and Poem construction. Refuse a changed snapshot during binding. A new version under the same display name cannot inherit state by name. |
| [Legacy adapter inputs](../tensor-ir/audit.md) | Reject guest parameter declarations, replacement through a call and the old LoRA sink. Ordinary tensors remain legal request inputs. |
| [Two tokenizers](../../../crates/server/src/weights.rs#L305) | Check independent grants and decoder-specific grammar. Breaking one set leaves the other usable. |
| [Kernel configuration](../../../crates/poem/src/star/pattern.rs#L1990) and [import](../../tools/importer/README.md) | Model evaluation cannot install a kernel or execute a recipe. Inspect a bound model with no device or payload reads. |
