# Concrete tensors

A [TensorType](src/lib.rs) pairs a [DType](../dtype/README.md) with
concrete dimensions. It describes a value without owning its bytes.
The [graph](../tensor-ir/README.md) can retain symbolic and value-dependent
lengths. The [compiler](../compiler/src/shape.rs) binds known dimensions.
The device bounds storage before use and checks actual dynamic accesses.
Converting a shape to concrete geometry never proves row correspondence.

Two layers can each have a matrix of shape `[8192, 4096]` and type `bf16`.
Their tensor types compare equal. Their parameters identify different
values. Their buffers can have different layouts.

- [Slices and planes](src/layout.rs) preserve the parent coordinates.
  A cut through a group includes its original factors.
- A destination layout describes how to address values in an execution
  buffer. A record may include codes, factors and padding. Its size alone
  cannot establish support for that packing. File offsets and codecs stay
  with [ztensor](../ztensor/README.md).
- [parameter](src/parameter.rs) identifies an immutable parameter by name
  and version within its owner. A logical projection orders original slices
  and destination windows. The compiler chooses a layout and [checks](tests/projection.rs)
  the resulting assembly against that projection. A ParameterSlice pairs that identity with
  a source box and destination layout. A guest call cannot supply a model parameter. A kernel needs the buffer view, never the parameter name.

[Geometry](tests/geometry.rs), [factor tests](tests/factors.rs) and
[legacy cases](tests/catalog.rs) check these distinctions. General
planar span validation remains a sketch.
