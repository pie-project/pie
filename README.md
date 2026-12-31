<div align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset=".github/assets/pie-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset=".github/assets/pie-light.svg">
    <img alt="Pie: Programmable inference engine"
         src=".github/assets/pie-light.svg"
         width="30%">
    <p></p>
  </picture>

[Website] | [Docs] | [Playground] | [Benchmarks] | [Paper (SOSP'25)]
</div>

[Website]: https://pie-project.org/
[Docs]: https://pie-project.org/docs
[Playground]: https://pie-project.org/playground
[Benchmarks]: https://benchmarks.pie-project.org/
[Paper (SOSP'25)]: https://ingim.org/papers/gim2025pie.pdf

**Pie** is a programmable inference engine that runs WebAssembly programs
([*inferlets*](examples)) alongside your model. Inferlets control the forward
pass and KV/model state directly, letting you write custom decoding, sampling,
caching, and agent loops in Python, JavaScript, or Rust. Models are defined in
[Poem](models) and run on CUDA, Metal, Vulkan, WebGPU, ROCm, and XLA.

## Quickstart

### Install

```bash
curl -fsSL https://pie-project.org/install.sh | bash        # Linux, macOS, WSL
irm https://pie-project.org/install.ps1 | iex               # Windows PowerShell
```

<details>
<summary>Build from source (<code>main</code>)</summary>

Requires [Rust](https://rustup.rs) (and [`slangc`](https://github.com/shader-slang/slang/releases)
for `vulkan`/`wgpu`):

```bash
git clone https://github.com/pie-project/pie && cd pie
cargo build --release -p pie-server --features metal   # or: cuda, vulkan, wgpu, rocm, xla
cargo build --release -p pie -p ztensor-cli
bash scripts/build-share.sh target/share/pie
export PATH="$PWD/target/release:$PATH"
```

</details>

### Import and serve a model

```bash
hf download Qwen/Qwen3.5-0.8B --local-dir qwen3.5-0.8b
ztensor import qwen3.5-0.8b --arch qwen35.poem -a size=d0p8b -o qwen3.5-0.8b.zt
pie-server --weights qwen3.5-0.8b.zt
```

`pie-server` exposes OpenAI, Anthropic, and Gemini-compatible endpoints out of
the box:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="unused")
resp = client.chat.completions.create(
    model="default",
    messages=[{"role": "user", "content": "Hi"}],
)
print(resp.choices[0].message.content)
```

## Write an inferlet

Greedy decoding in Python ([`examples/quickstart-py`](examples/quickstart-py);
also available in [JavaScript](examples/quickstart-js) and [Rust](crates/inferlet)):

```python
from inferlet import model
from inferlet.eta import ForwardPass, Pipeline, StateGeometry, WorkingSet, intrinsics, reduce_argmax


async def main(input: dict) -> dict:
    prompt = input.get("prompt", "The capital of France is")
    bos = model.role("bos")
    tokens = ([] if bos is None else [bos]) + model.encode(prompt)
    max_tokens = int(input.get("max_tokens", 8))

    ws = WorkingSet()
    pipe = Pipeline()
    done = 0

    for _ in range(max_tokens):
        fwd = ForwardPass()
        fwd.embed(tokens[done:])
        fwd.state([ws], StateGeometry.folding())
        out = fwd.epilogue(lambda: reduce_argmax(intrinsics.output(0, "logits")))  # compiled to GPU kernel
        pipe.submit(fwd)
        done = len(tokens)
        tokens.append(await out)

    pipe.close()
    return {"text": model.decode(tokens[-max_tokens:])}
```

Run it against a running `pie-server`:

```bash
pie run main.py -- --prompt "The capital of France is"
```

## Highlights

- **Programmable serving**: Run custom decoding, speculative decoding, and agent loops as sandboxed WebAssembly inferlets ([`examples/`](examples)).
- **Forkable state**: Persist and branch KV/model working sets across requests ([`examples/working-set-handles`](examples/working-set-handles)).
- **Adapters & quantization**: Serve batched PEFT LoRA or custom `.poem` adapters, and import quantized weights or GGUF checkpoints directly.
- **SDKs & embeddings**: [`pie-client`](packages/python/client) and [`pie-server`](packages/python/server) (Python), [`@pie-project/server`](packages/javascript/server) (Node & browser), plus C/Swift/Kotlin bindings.

See the [documentation](https://pie-project.org/docs) for full guides on model
importing, quantization, adapters, deployment, and configuration.

## Community & License

[Discord](https://discord.gg/R62Udyzum) ·
[Issues](https://github.com/pie-project/pie/issues) ·
[Discussions](https://github.com/pie-project/pie/discussions) ·
[Contributing](CONTRIBUTING.md)

[Apache License 2.0](LICENSE) ([NOTICE](NOTICE)).
