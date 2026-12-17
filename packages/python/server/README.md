# pie-server

Embeds `pie serve` inside a Python process on the native GPU backends.

```python
import asyncio
from pie.config import Config, EngineConfig, ModelConfig, Route, ServerConfig
from pie.server import Server

async def main():
    cfg = Config(
        server=ServerConfig(listen="127.0.0.1:0"),
        # ztensor import --arch qwen35.poem -a size=d0p8b ./Qwen3.5-0.8B -o ./qwen35-0.8b.zt
        model=ModelConfig(arch="qwen35.poem", args={"size": "d0p8b"}, weights="./qwen35-0.8b.zt"),
        routes={"/": Route(driver="chatml.wasm", args={"format": "qwen35"})},
        engine=EngineConfig(type="cuda", device=["cuda:0"]),
    )
    async with Server(cfg) as server:
        client = await server.connect()   # PieClient over WebSocket
        print(server.http_url)            # OpenAI / Anthropic / Gemini routes

asyncio.run(main())
```

## Build from source

```bash
../../../scripts/build-share.sh python/pie/share/pie  # shipped in the wheel, loaded at boot
uv run --with maturin maturin develop --features cuda   # or metal, vulkan, wgpu
```
