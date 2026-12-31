# pie-server

Runs Pie inside a Python process.

```bash
pip install pie-server
```

On Linux and Windows, `cuda` needs NVIDIA driver 580 or newer and the CUDA 13
toolkit's libraries (`libcudart`, `libnvrtc`, `libcublas`, `libcublasLt`);
`vulkan` needs the driver only.

```python
import asyncio
from pie.config import Config, EngineConfig, ModelConfig, Route
from pie.server import Server

async def main():
    cfg = Config(
        model=ModelConfig(arch="qwen35.poem", args={"size": "d0p8b"}, weights="./qwen35-0.8b.zt"),
        routes={"/": Route(driver="chatml.wasm")},
        engine=EngineConfig(type="cuda", device=["cuda:0"]),
    )
    async with Server(cfg) as server:
        client = await server.connect()
        answer = await client.serve(
            "/v1/chat/completions",
            {"messages": [{"role": "user", "content": "Hello"}]},
        )
        print(answer.body.decode())

asyncio.run(main())
```

`routes` mounts the HTTP APIs, which `client.serve` asks in-process, with no
listener; see [drivers](https://github.com/pie-project/pie/blob/main/drivers/README.md).

Every HTTP client takes an open file, and the process keeps its own limit of them.
macOS starts it with 256: run `ulimit -n 4096` first to serve a crowd.

## Build from source

```bash
../../../scripts/build-share.sh python/pie/share/pie
uv run --with maturin maturin develop --features cuda   # or metal, vulkan, wgpu
```
