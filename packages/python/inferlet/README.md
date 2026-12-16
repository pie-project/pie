# inferlet (Python)

Python SDK for writing Pie inferlets.

```python
from inferlet import model
from inferlet.eta import ForwardPass, Pipeline, StateGeometry, WorkingSet, intrinsics, reduce_argmax


async def main(input: dict) -> dict:
    prompt = input.get("prompt", "The capital of France is")
    bos = model.role("bos")  # the token the model opens on, where it has one
    tokens = ([] if bos is None else [bos]) + model.encode(prompt)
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

## Modules

- `inferlet.eta`: tensor eDSL (`Tensor`, `Channel`, `WorkingSet`, `StateGeometry`, `ForwardPass`, `Pipeline`); emits trace bytes identical to the Rust [`inferlet`](../../../crates/inferlet) crate.
- `inferlet.model` / `inferlet.tokenizer`: model metadata and tokenization; `tokenizer.get(name)` for a model of several tokenizers.
- `inferlet.grammar` / `inferlet.mask`: JSON Schema, regex, and EBNF constraints.
- `inferlet.chat`: a model's chat format by name (`chat.Format.named("chatml/qwen3")`), the prompt its template writes and its stop tokens. `inferlet.reasoning` / `inferlet.tools`: thinking blocks and tool calls.
- `inferlet.media`: multimodal image, video, and audio spans.
- `inferlet.frames`: pictures and sound the host encodes (PNG, WAV, ...).
- `inferlet.session`: client streaming and messaging, files, and `send_frames` / `send_pcm`.

## Run & test

```bash
pie run main.py
PYTHONPATH=src python -m pytest tests
```
