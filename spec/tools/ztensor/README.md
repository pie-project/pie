# Inspect a tensor container

The `ztensor` CLI inspects structure, types, ranges and integrity without
a model catalog. `ztensor` owns the wire format. `ztensor-compat` can
provide foreign format inspection. Both the library and CLI must build
without Starlark, Python, Poem, kernel plugins or the serving stack.

[Import](../importer/README.md) owns release conversion and recipe
evaluation without consulting the model frontend. A generic inspection command must
work with the model and recipe directories absent.

Check both library and binary dependency trees, including optional
features and build dependencies. Reject a transitive interpreter dependency.
