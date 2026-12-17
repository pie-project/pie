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

Pie runs WebAssembly programs—[*inferlets*](examples)—directly next to the
model. An inferlet drives the forward pass, owns its state, and compiles custom
epilogues to GPU kernels, so decoding, sampling, caching, and agent loops are
written per application in Python, JavaScript, or Rust.

Models are programs too, written in [Poem](models) across language, vision,
image, and video. Everything ships as one ~60 MB binary with no Python or
PyTorch runtime, running on CUDA, ROCm, Metal, Vulkan, XLA (TPUs), and WebGPU.

## Install

```bash
curl -fsSL https://pie-project.org/install.sh | bash        # Linux, macOS, WSL
irm https://pie-project.org/install.ps1 | iex               # Windows PowerShell
```

Import a checkpoint into a `.zt` artifact for the architecture that serves it
(a model file among `share/pie/models`, and its arguments), then serve it:

```bash
hf download Qwen/Qwen3.5-0.8B --local-dir qwen3.5-0.8b
ztensor import qwen3.5-0.8b --arch qwen35.poem -a size=d0p8b -o qwen3.5-0.8b.zt
pie-server --arch qwen35.poem -a size=d0p8b --weights qwen3.5-0.8b.zt
```

`ztensor families` lists the architectures; where two store their weights
alike, as Qwen 3.6 and Qwen 3.8 27B do, `--arch` and `-a` say which one:

```bash
ztensor import qwen3.8-27b --arch qwen35.poem -a size=3p8_27b -o qwen3.8-27b.zt
```

See the [install guide](https://pie-project.org/docs/install) for manual
archives and GPU flavors, or run Pie in your browser on the [Playground].

## Write an inferlet

Greedy text completion in Python ([`examples/quickstart-py`](examples/quickstart-py)),
one forward pass per token (also in [JavaScript](examples/quickstart-js) and
[Rust](crates/inferlet)):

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

`epilogue` is traced once and compiled into a GPU kernel; the host only sees
the token it publishes. More in [`examples/`](examples):
[device loop-carried decode](examples/text-completion),
[speculative decoding](examples/mtp-speculative-decoding),
[beam search](examples/beam-search),
[KV eviction](examples/snapkv-eviction) and
[prefix sharing](examples/prefix-tree-kv-cache),
[constrained decoding](examples/json-schema-constrained-decoding),
[custom samplers](examples/top-a-sampling),
[watermarking](examples/synthid-tournament-sampling), and
[media generation](examples/text-to-media).

## Run & serve

Run an inferlet on a running `pie-server` with `pie`, or with
[`pie-client`](https://pypi.org/project/pie-client/):

```bash
pie run main.py -- --prompt "The capital of France is"
pie-client submit --path main.py -- --prompt "The capital of France is"
```

`pie-server` also speaks the OpenAI, Anthropic, and Gemini APIs on the same
port, through the [driver](drivers/README.md) mounted at a path prefix
(`--driver <name>` for `/`, or `[routes]` in the configuration). Pie's own
endpoints are under `/_pie/`; with no driver mounted, every other path answers
404:

```python
from openai import OpenAI
client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="unused")
print(client.chat.completions.create(model="default", messages=[{"role": "user", "content": "Hi"}]).choices[0].message.content)
```

A program is short and its state need not be. A client can own the state, and
run a new program on it each turn: nothing stays loaded between turns, a fork
costs no device memory, and a turn resumes exactly where the last one stopped.

```python
ws = await client.working_set()                    # a name; nothing exists yet
await (await client.run("chat", ws=ws, prompt="Hi")).result()
checkpoint = await ws.fork()                       # to come back to
await (await client.run("chat", ws=ws, prompt="Go on")).result()
await (await client.run("chat", ws=checkpoint, prompt="Instead...")).result()
```

The inferlet finds the handle in its input and gives it back:

```python
async def main(input: dict) -> dict:
    ws = input["ws"]                     # a WorkingSet, moved in
    ...
    ws.give("ws")
    return {"text": text}
```

A handle is in one place at a time, so the client's next use waits for the
program to give it back. It lives as long as the client's connection, on one
worker, and the planner may move it off the device while it rests. If that
worker is lost the connection closes and says so; a turn is never run again on
what no longer exists. A `client.matcher(json_schema=...)` moves the same way,
beside the working set it constrains.

Pictures and sound work the same: a program gives them to the client, which
saves them in the format it wants, or moves them on to another program with no
bytes crossing the client:

```python
out = await client.frames()
await (await client.run("image-gen", out=out, prompt="a cat")).result()
await out.save("cat.png")
await (await client.run("caption", image=out)).result()
```

See
[`examples/working-set-handles`](examples/working-set-handles).

To embed in a process, use [`pie-server`](https://pypi.org/project/pie-server/)
(Python) or [`@pie-project/server`](https://www.npmjs.com/package/@pie-project/server)
(Node and WebGPU browsers).

## Build from source

```bash
cargo build --release -p pie-server --features metal   # or: cuda, vulkan, wgpu, rocm, xla
cargo build --release -p pie -p ztensor-cli
```

## Community & License

[Discord](https://discord.gg/R62Udyzum) ·
[Issues](https://github.com/pie-project/pie/issues) ·
[Discussions](https://github.com/pie-project/pie/discussions) ·
[Contributing](CONTRIBUTING.md)

[Apache License 2.0](LICENSE) ([NOTICE](NOTICE)).
