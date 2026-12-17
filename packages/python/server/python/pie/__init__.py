"""`pie`: what `pie serve` boots, inside a Python script — the Python twin
of `@pie-project/server`.

    import asyncio
    from pie.server import Server
    from pie.config import Config, ServerConfig, ModelConfig, EngineConfig, Route

    cfg = Config(
        server=ServerConfig(listen="127.0.0.1:0"),  # port 0: a free one; see server.url
        model=ModelConfig(arch="qwen35.poem", args={"size": "d0p8b"}, weights="./qwen35-0.8b.zt"),
        routes={"/": Route(driver="chatml.wasm", args={"format": "qwen35"})},
        engine=EngineConfig(type="cuda", device=["cuda:0"]),
    )

    async def main():
        async with Server(cfg) as server:
            client = await server.connect()
            proc = await client.launch_process("text-completion", input={"prompt": "Hello"})
            event, value = await proc.recv()
            print(value)

    asyncio.run(main())
"""

from pie.server import Server  # noqa: F401
from pie import config  # noqa: F401
