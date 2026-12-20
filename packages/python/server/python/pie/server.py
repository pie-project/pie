"""`pie.server.Server`: embedded Pie runtime as an async context manager.

    async with Server(cfg) as server:
        client = await server.connect()
        ...

`__aenter__` renders the `Config` to TOML and hands it to `pie._engine.bootstrap`,
off-thread since the boot blocks. `connect()` opens an in-process session with
zero network sockets. `__aexit__` closes the clients from `connect()` and shuts
the engine down; the handle's own `Drop` does the same if `__aexit__` never runs.
"""

from __future__ import annotations

import asyncio
import copy
import importlib
import importlib.util
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pie.config import Config

if TYPE_CHECKING:
    from pie_client import PieClient


# What the runtime loads from disk (policies, drivers and models), shipped in the
# wheel. A source build (`maturin develop`) has none staged unless
# `scripts/build-share.sh` was run into it.
_SHARE_DIR = Path(__file__).parent / "share" / "pie"


class _InProcessSocket:
    def __init__(self, handle: Any, session: int) -> None:
        self._handle = handle
        self._session = session
        self._closed = False

    def __aiter__(self):
        return self._frames()

    async def _frames(self):
        while not self._closed:
            frames = await asyncio.to_thread(
                self._handle.recv_frames, self._session, 1000, 64
            )
            if not frames and not self._handle.is_running():
                break
            for frame in frames:
                if self._closed:
                    return
                yield frame

    async def send(self, data: bytes) -> None:
        if self._closed:
            raise ConnectionError("session is closed")
        await asyncio.to_thread(self._handle.send_frame, self._session, data)

    async def close(self) -> None:
        if not self._closed:
            self._closed = True
            await asyncio.to_thread(self._handle.close_session, self._session)


class Server:
    def __init__(self, config: Config, cache_dir: str | os.PathLike[str] | None = None):
        self._config = copy.deepcopy(config)
        if cache_dir is not None and self._config.runtime.cache_dir is None:
            self._config.runtime.cache_dir = str(cache_dir)
        self._handle: Any = None
        self._clients: list[Any] = []

    @property
    def config(self) -> Config:
        return self._config

    @property
    def url(self) -> str:
        """`pie://local` for the embedded in-process engine."""
        return "pie://local"

    @property
    def running(self) -> bool:
        """True until `shutdown()` returns."""
        return self._handle is not None and self._handle.is_running()

    async def __aenter__(self) -> "Server":
        try:
            from pie import _engine
        except ImportError as error:
            raise ImportError(
                f"pie.server: the embedded engine (pie._engine) did not load: {error}; "
                "build the wheel with `maturin develop` in packages/python/server"
            ) from error
        self._handle = await asyncio.to_thread(
            _engine.bootstrap,
            self._config.to_toml(),
            str(_SHARE_DIR) if _SHARE_DIR.is_dir() else None,
        )
        # `pip install "pie-server[python,javascript]"`: a language package that
        # is importable is installed, so its inferlets run.
        for language in ("python", "javascript"):
            if importlib.util.find_spec(f"pie_language_{language}") is not None:
                component = importlib.import_module(f"pie_language_{language}")
                await self.install_language(language, component.read())
        return self

    async def __aexit__(self, exc_type, exc, tb):
        await self.shutdown()
        return False

    async def install_language(self, language: str, component: bytes) -> str:
        """Hand the runtime a language component (`python`, `javascript`) from bytes;
        a script inferlet in that language runs once this returns."""
        return await asyncio.to_thread(self._alive().install_language, language, component)

    async def install(
        self,
        source: str | os.PathLike[str] | bytes,
        file: str | None = None,
    ) -> str:
        if isinstance(source, bytes):
            if file is None:
                raise TypeError("install(bytes) needs `file`, the name the bytes install under")
        else:
            from pie_client import program_file

            path = Path(source)
            if file is None:
                file = program_file(path)
            source = path.read_bytes()
        return await asyncio.to_thread(self._alive().install, source, file)

    async def connect(self) -> "PieClient":
        """A `PieClient` connected in-process to this engine; closed by `shutdown()`."""
        handle = self._alive()
        from pie_client import PieClient

        session = await asyncio.to_thread(handle.open_session)
        client = PieClient(self.url)
        client.ws = _InProcessSocket(handle, session)
        client.listener_task = asyncio.create_task(client._listen_to_server())
        self._clients.append(client)
        return client

    def _alive(self) -> Any:
        if not self.running:
            raise RuntimeError("server is not started; use `async with Server(cfg) as server:`")
        return self._handle

    async def shutdown(self) -> None:
        """Close the clients from `connect()`, then stop the engine. Idempotent."""
        for client in self._clients:
            try:
                await client.close()
            except Exception:
                pass
        self._clients.clear()
        if self._handle is not None:
            handle, self._handle = self._handle, None
            await asyncio.to_thread(handle.shutdown)
