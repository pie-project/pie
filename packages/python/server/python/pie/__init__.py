"""`pie`: what `pie-server` boots, inside a Python script — the Python twin
of `@pie-project/server`.

    import asyncio
    from pie.server import Server
    from pie.config import Config, ModelConfig, EngineConfig, Route

    cfg = Config(
        model=ModelConfig(arch="qwen35.poem", args={"size": "d0p8b"}, weights="./qwen35-0.8b.zt"),
        routes={"/": Route(driver="chatml.wasm")},
        engine=EngineConfig(type="cuda", device=["cuda:0"]),
    )

    async def main():
        async with Server(cfg) as server:
            client = await server.connect()
            answer = await client.serve(
                "/v1/chat/completions",
                {"messages": [{"role": "user", "content": "Hello"}]},
            )
            print(answer.body.decode())

    asyncio.run(main())
"""

from pie.server import Server  # noqa: F401
from pie import config  # noqa: F401
