# inferlet (Python)

Python SDK for writing Pie inferlets.

```bash
pip install inferlet
```

Greedy completion, one forward pass per token:

```python
from inferlet import model
from inferlet.eta import ForwardPass, Pipeline, StateGeometry, WorkingSet, intrinsics, reduce_argmax


async def main(input: dict) -> dict:
    bos = model.role("bos")
    tokens = ([] if bos is None else [bos]) + model.encode(input.get("prompt", "Hello"))
    max_tokens = int(input.get("max_tokens", 8))
    ws = WorkingSet()
    pipe = Pipeline()

    done = 0
    for _ in range(max_tokens):
        fwd = ForwardPass()
        fwd.embed(tokens[done:])
        fwd.state([ws], StateGeometry.folding())
        out = fwd.epilogue(lambda: reduce_argmax(intrinsics.output(0, "logits")))
        pipe.submit(fwd)
        done = len(tokens)
        tokens.append(await out)
    pipe.close()

    return {"text": model.decode(tokens[-max_tokens:])}
```

```bash
pie run main.py -- --prompt "The capital of France is"
```

Modules: `eta` (forward passes and device epilogues), `model`, `tokenizer`,
`grammar`, `mask`, `chat`, `media`, `frames`, `session`, `system` (`shared`: a
file a driver ships beside its module, `mine.wasm`'s in `mine.share/`; an
inferlet installed or run by a client has none).

## Test

```bash
./generate-bindings.sh   # after a change to crates/inferlet/wit
PYTHONPATH=src python -m pytest tests
```
