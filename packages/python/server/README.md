# pie-server

Runs Pie inside a Python process.

```bash
pip install pie-server
```

```python
import asyncio
from pie.config import Config, EngineConfig, ModelConfig, Route
from pie.server import Server

async def main():
    cfg = Config(
        model=ModelConfig(arch="qwen35.poem", args={"size": "d0p8b"}, weights="./qwen35-0.8b.zt"),
        routes={"/": Route(driver="chatml.wasm", args={"format": "qwen35"})},
        engine=EngineConfig(type="cuda", device=["cuda:0"]),
    )
    async with Server(cfg) as server:
        client = await server.connect()
        proc = await client.launch_process("text-completion", input={"prompt": "Hello"})
        print(await proc.result())

asyncio.run(main())
```

`routes` mounts the HTTP APIs; see [drivers](https://github.com/pie-project/pie/blob/main/drivers/README.md).

## Build from source

```bash
../../../scripts/build-share.sh python/pie/share/pie
uv run --with maturin maturin develop --features cuda   # or metal, vulkan, wgpu
```
