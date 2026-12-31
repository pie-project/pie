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
Rust. Models are [Poem](models) programs. Each release has a build for CUDA,
for Metal, for Vulkan and for WebGPU; ROCm and XLA are built from source.

## Install

This README describes `main`, built from source with
[Rust](https://rustup.rs), and with
[`slangc`](https://github.com/shader-slang/slang/releases) on the `PATH` for
`vulkan` and `wgpu`:

```bash
git clone https://github.com/pie-project/pie && cd pie
cargo build --release -p pie-server --features metal   # or: cuda, vulkan, wgpu, rocm, xla
cargo build --release -p pie -p ztensor-cli
bash scripts/build-share.sh target/share/pie           # policies, drivers, models, importers
export PATH="$PWD/target/release:$PATH"
```

The install script installs the last release, whose commands may differ from
those of `main` below: the [install guide](https://pie-project.org/docs/install)
goes with it.

```bash
curl -fsSL https://pie-project.org/install.sh | bash        # Linux, macOS, WSL
irm https://pie-project.org/install.ps1 | iex               # Windows PowerShell
```

Import a release from its folder, then serve it (`hf` is
`pip install huggingface_hub`'s):

```bash
hf download Qwen/Qwen3.5-0.8B --local-dir qwen3.5-0.8b
ztensor import qwen3.5-0.8b --arch qwen35.poem -a size=d0p8b -o qwen3.5-0.8b.zt
pie-server --weights qwen3.5-0.8b.zt
```

`pie-server` runs all of pie on one machine. A cluster runs the same parts
apart, as `pie-controller`, `pie-gateway` and `pie-worker`.

`--arch` names an architecture and `-a` its arguments (`ztensor families`
lists them with their sizes). Left out, the import tells them by the release,
and names the choices where it cannot. A GGUF is imported by its file's path.

With `--arch` named, `--precision u4g64` imports its layers' weights at 4
bits; the artifact is served as it is. A weight its release stores quantized
keeps its codes, and with `--recode` is quantized again too.

`-a drafter=mtp` takes the draft head a release holds, and `--aux <folder>`
one released apart, its drafter and the model's size named. `--without vision`
imports a release that lacks a part its model has; `-a vision=false`, here or to
`pie-server`, leaves out one it holds, where the model takes that argument.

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
component first (built with [uv](https://docs.astral.sh/uv/) for Python, Node
for JavaScript):

```bash
bash scripts/build-languages.sh target/languages python   # or: javascript
tar -C target/share/pie -xzf target/languages/pie-language-python.tar.gz
```

With `pie-server` running:

```bash
pie run main.py -- --prompt "The capital of France is"
```

`pie-server` also serves the OpenAI, Anthropic and Gemini APIs through the
model's [driver](drivers/README.md), which its artifact names (`--driver`, or
`[routes]` in the config, serves by another); without one they answer 404.
Pie's own endpoints are under `/_pie/`.

```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="unused")
print(client.chat.completions.create(model="default", messages=[{"role": "user", "content": "Hi"}]).choices[0].message.content)
```

A `seed` repeats the draws, not the rounding: the same request can give
another answer beside other requests, on another budget or machine, or as a
server's first.

LoRA adapters are served beside the model from the folders PEFT writes. A
request's `model` names one, and requests to several share a batch:

```toml
[[adapters]]
name = "terse"
path = "/adapters/terse"
```

A correction of another kind is a file: what an adapter holds beside each
matrix, and what it makes of the matrix's answer. This is all of `ia3.poem`:

```python
def banks(in_dim, out_dim, rank):
    return struct(scale = adapter_weight([out_dim]))

def forward(s, x, y):
    return y * s.scale
```

`method = "ia3.poem"` beside the `path` serves one (or `"./mine.poem"`, your
own), its folder's `adapter_model.safetensors` holding `<module>.scale` for
each module it corrects.

A client can hold an inferlet's state between runs and fork it
([`examples/working-set-handles`](examples/working-set-handles)):

```python
ws = await client.working_set()
await (await client.run("chat", ws=ws, prompt="Hi")).result()
checkpoint = await ws.fork()
await (await client.run("chat", ws=checkpoint, prompt="Instead...")).result()
```

Asked to stop, the server gives running requests 5 seconds and then cuts them
off: a picture or a clip still being drawn is lost. If yours take longer, raise
`drain`, and raise the limit of whatever stops the server to a few seconds more
than that: Docker kills it after 10 s (`stop_grace_period`), systemd after 90 s
(`TimeoutStopSec`).

```toml
[server]
drain = "2m"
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
