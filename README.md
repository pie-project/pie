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

Pie runs WebAssembly programs ([*inferlets*](examples)) next to the model.
An inferlet drives the forward pass and owns its state, so decoding, sampling,
caching and agent loops are written per application in Python, JavaScript or
Rust. Models are [Poem](models) programs; Pie ships as one binary for CUDA,
ROCm, Metal, Vulkan, XLA and WebGPU.

## Install

This README describes `main`, built from source with
[Rust](https://rustup.rs):

```bash
git clone https://github.com/pie-project/pie && cd pie
cargo build --release -p pie-server --features metal   # or: cuda, vulkan, wgpu, rocm, xla
cargo build --release -p pie -p ztensor-cli
bash scripts/build-share.sh target/share/pie           # policies, drivers, models, importers
export PATH="$PWD/target/release:$PATH"
```

The install script installs the last release, whose commands differ from the
ones below: follow the [install guide](https://pie-project.org/docs/install)
with it.

```bash
curl -fsSL https://pie-project.org/install.sh | bash        # Linux, macOS, WSL
irm https://pie-project.org/install.ps1 | iex               # Windows PowerShell
```

Import a checkpoint for an architecture (a file in `share/pie/models`;
`ztensor families` lists them), then serve it (`hf` is
`pip install huggingface_hub`'s):

```bash
hf download Qwen/Qwen3.5-0.8B --local-dir qwen3.5-0.8b
ztensor import qwen3.5-0.8b --arch qwen35.poem -a size=d0p8b -o qwen3.5-0.8b.zt
pie-server --arch qwen35.poem -a size=d0p8b --weights qwen3.5-0.8b.zt --driver chatml.wasm
```

`--precision u4g64` imports its weights at 4 bits, each group as the model's
`precisions(target)` states; the artifact is served as it is.

## Write an inferlet

Greedy completion, one forward pass per token
([`examples/quickstart-py`](examples/quickstart-py); also in
[JavaScript](examples/quickstart-js) and [Rust](crates/inferlet)):

```python
from inferlet import model
from inferlet.eta import ForwardPass, Pipeline, StateGeometry, WorkingSet, intrinsics, reduce_argmax


async def main(input: dict) -> dict:
    prompt = input.get("prompt", "The capital of France is")
    bos = model.role("bos")  # the token the model opens on, where it has one
    tokens = ([] if bos is None else [bos]) + model.encode(prompt)
    max_tokens = int(input.get("max_tokens", 8))
    ws = WorkingSet()  # the sequence's state, whatever the model keeps
    pipe = Pipeline()

    done = 0  # tokens already in the working set
    for _ in range(max_tokens):
        fwd = ForwardPass()
        fwd.embed(tokens[done:])                        # the new tokens
        fwd.state([ws], StateGeometry.folding())        # appended, and final
        out = fwd.epilogue(lambda: reduce_argmax(intrinsics.output(0, "logits")))  # runs on the device
        pipe.submit(fwd)
        done = len(tokens)
        tokens.append(await out)
    pipe.close()

    return {"text": model.decode(tokens[-max_tokens:])}
```

`epilogue` is compiled into a GPU kernel; the host sees only its result. More
in [`examples/`](examples).

## Run

Built from source, a Python or JavaScript inferlet needs its language
component first (`uv tool install componentize-py`; Node for JavaScript):

```bash
bash scripts/build-languages.sh target/languages
tar -C target/share/pie -xzf target/languages/pie-language-python.tar.gz
```

With `pie-server` running:

```bash
pie run main.py -- --prompt "The capital of France is"
```

`pie-server` also serves the OpenAI, Anthropic and Gemini APIs through the
model's [driver](drivers/README.md) (`--driver` above, or `[routes]` in the
config); without one they answer 404. Pie's own endpoints are under `/_pie/`.

```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="unused")
print(client.chat.completions.create(model="default", messages=[{"role": "user", "content": "Hi"}]).choices[0].message.content)
```

A client can hold an inferlet's state between runs and fork it
([`examples/working-set-handles`](examples/working-set-handles)):

```python
ws = await client.working_set()
await (await client.run("chat", ws=ws, prompt="Hi")).result()
checkpoint = await ws.fork()
await (await client.run("chat", ws=checkpoint, prompt="Instead...")).result()
```

Clients and embeddings: [`pie-client`](packages/python/client),
[`pie-server`](packages/python/server) (Python),
[`@pie-project/server`](packages/javascript/server) (Node, browsers).

## Community & License

[Discord](https://discord.gg/R62Udyzum) ·
[Issues](https://github.com/pie-project/pie/issues) ·
[Discussions](https://github.com/pie-project/pie/discussions) ·
[Contributing](CONTRIBUTING.md)

[Apache License 2.0](LICENSE) ([NOTICE](NOTICE)).
