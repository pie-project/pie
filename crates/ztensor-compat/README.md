# ztensor-compat

Projects foreign tensor formats into a [`ztensor::Source`](../ztensor).

```rust
let src = ztensor_compat::open("model.safetensors")?;
let bytes = src.tensor("layer.weight")?.map()?;
# Ok::<(), ztensor::Error>(())
```

Reads `.safetensors`, `.gguf`, `.npz`, PyTorch `.pt`, HDF5 and ONNX as they
are stored (no dequantization). `Writer::ingest` converts any source to `.zt`.

Features: `safetensors`, `gguf` (default); `npz`, `pickle`, `hdf5`, `onnx`.
MIT licensed.
