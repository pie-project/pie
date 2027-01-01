"""Config dataclasses for `pie.server.Server`.

They mirror the worker's `config::*` types; `Config.to_toml()` renders the
document `pie-server --config` reads, so the
file and the embedded server share one schema. Fields default to `None`
and are left out of the TOML, so the Rust side supplies its own defaults.
"""

from __future__ import annotations

import io
import json
import os
from dataclasses import dataclass, field, fields, is_dataclass
from typing import Optional

os.environ.setdefault("CUDA_DEVICE_MAX_CONNECTIONS", "32")


@dataclass
class ServerConfig:
    listen: Optional[str] = None  # "host:port"; port 0 asks the OS for a free one
    verbose: Optional[bool] = None
    worker_threads: Optional[int] = None
    max_upload_mb: Optional[int] = None
    # False: clients run only the built-ins and what the operator installed.
    allow_upload: Optional[bool] = None
    # True: a client may write new weights over the served model's.
    allow_weight_reload: Optional[bool] = None
    # How long a stop waits for running requests ("5s").
    drain: Optional[str] = None


@dataclass
class TelemetryConfig:
    # An OTLP collector; unset exports none.
    endpoint: Optional[str] = None
    service_name: Optional[str] = None


@dataclass
class RuntimeConfig:
    # Frame geometry; absent means the engine's own defaults. These exist so
    # a measurement can hold the geometry fixed while something else varies.
    frame_size: Optional[int] = None
    frame_dispatch_depth: Optional[int] = None
    max_concurrent_processes: Optional[int] = None
    # The worker-plane policy: a stock policy's file ("fair.wasm") or a
    # path. None: the server's default ("default.wasm"); "noop.wasm" writes
    # no rows.
    worker_policy: Optional[str] = None
    # Whether prompt checkpoints are kept for prefix reuse. None: the
    # server's default (True); False matches vLLM's --no-enable-prefix-caching.
    prefix_caching: Optional[bool] = None
    # Whether tokens may be taken back (drafts, beams, retraction) on a model
    # of short convolutions alone. None: the server's default (False).
    retraction: Optional[bool] = None
    cache_dir: Optional[str | os.PathLike[str]] = None
    models_dir: Optional[str | os.PathLike[str]] = None
    languages_dir: Optional[str | os.PathLike[str]] = None
    inferlets_dir: Optional[str | os.PathLike[str]] = None
    snapshot_dir: Optional[str | os.PathLike[str]] = None
    snapshot_budget: Optional[str] = None


@dataclass
class SandboxConfig:
    max_instances: Optional[int] = None
    max_memory_mb: Optional[int] = None
    warm_memory_mb: Optional[int] = None
    warm_slots: Optional[int] = None
    allow_fs: Optional[bool] = None
    scratch_dir: Optional[str] = None
    allow_network: Optional[bool] = None
    network_allowed_hosts: Optional[list[str]] = None


@dataclass
class ClusterConfig:
    controller: Optional[str] = None
    role: Optional[str] = None
    gateways: Optional[list[str]] = None


@dataclass
class MemoryConfig:
    """`[engine.memory]`: optional caps for sharing a machine. Empty, the
    engine measures the device and uses all of it."""
    # The most device memory the load takes ("20GiB"), per device.
    budget_device: Optional[str] = None
    # The kv tokens the device holds exactly (cuda); omit to fill the device.
    kv_device_tokens: Optional[int] = None
    # Pinned host bytes for suspended kv; omit for every seat at full context.
    budget_host: Optional[str] = None
    # Pinned host bytes for routed experts vulkan reads in place ("0": none);
    # omit for at most half of the host's free memory.
    pinned_experts: Optional[str] = None
    # False refuses a load that would stream weights the device has no room to
    # hold (cuda); omit to let it stream.
    stream_weights: Optional[bool] = None
    # Disk bytes suspended kv spills to below the host (the only tier on metal
    # and vulkan); omit for the engine's default. The tier is always on.
    budget_disk: Optional[str] = None
    disk_path: Optional[str] = None
    # `yield` in [0, 1]: how much of the device budget goes back to the OS's
    # memory pressure (device target = floor + (budget - floor) *
    # (1 - yield * pressure)); 0 holds the whole budget. Written as `yield`.
    yield_: Optional[float] = field(default=None, metadata={"key": "yield"})


@dataclass
class EngineConfig:
    """`[engine]`: `type` and `device` are required; `options` are the
    engine's own knobs, written beside the common keys."""
    type: str = "cuda"
    device: list[str] = field(default_factory=list)
    tensor_parallel_size: Optional[int] = None
    # The longest sequence one lane holds; omit for the model's own context.
    max_context: Optional[int] = None
    # The most patches of pictures one fire reads: a larger picture is scaled down.
    max_patches: Optional[int] = None
    # The most sequences one fire carries; fewer load faster and hold less memory.
    max_lanes: Optional[int] = None
    measure: Optional[bool] = None
    profile: Optional[str | os.PathLike[str]] = None
    kernels_dir: Optional[str | os.PathLike[str]] = None
    memory: MemoryConfig = field(default_factory=MemoryConfig)
    options: dict = field(default_factory=dict)


@dataclass
class OffloadConfig:
    prefill_min_suffix_tokens: Optional[int] = None
    listen: Optional[str] = None


@dataclass
class ModelConfig:
    name: str = "default"
    # The architecture serving the weights: a model file ("qwen35.poem", one
    # of share/pie/models) or a path to one ("./my_model.poem"). Required: the
    # server serves no artifact whose architecture is unstated.
    arch: Optional[str] = None
    # Its arguments ({"size": "d0p8b", "kv_dtype": "e4m3"}), as `-a` states each.
    args: Optional[dict] = None
    # The `.zt` artifact served, as `ztensor import` wrote it.
    weights: str | os.PathLike[str] = ""


@dataclass
class Route:
    # The driver mounted at a route: a file name ("chatml.wasm", one of
    # share/pie/drivers) or a path ("./my_driver.wasm"), and the knobs
    # carried to it as they are.
    driver: str
    args: Optional[dict] = None


@dataclass
class Config:
    server: ServerConfig = field(default_factory=ServerConfig)
    telemetry: TelemetryConfig = field(default_factory=TelemetryConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    # The drivers mounted by URL prefix: {"/": Route(driver="chatml.wasm")}.
    # With none, the HTTP API routes answer 404.
    routes: dict = field(default_factory=dict)
    engine: EngineConfig = field(default_factory=EngineConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    sandbox: SandboxConfig = field(default_factory=SandboxConfig)
    cluster: ClusterConfig = field(default_factory=ClusterConfig)
    offload: OffloadConfig = field(default_factory=OffloadConfig)

    def to_toml(self) -> str:
        """The document `pie-server --config` reads: one table a section,
        `[engine]` with the engine's options beside its common keys."""
        def put(table: dict, key: str, value) -> None:
            if value is not None:
                table[key] = value

        m = self.model
        model: dict = {"name": m.name}
        put(model, "arch", m.arch)
        put(model, "args", m.args)
        model["weights"] = os.fspath(m.weights)
        routes = {
            prefix: _block(route) if is_dataclass(route) else route
            for prefix, route in self.routes.items()
        }
        memory = _block(self.engine.memory)
        if "budget_host" not in memory:
            env_hkv = os.environ.get("PIE_HOST_KV_BUDGET")
            if env_hkv:
                memory["budget_host"] = env_hkv
        if "budget_device" not in memory:
            env_device = os.environ.get("PIE_BUDGET_DEVICE")
            if env_device:
                memory["budget_device"] = env_device

        e = self.engine
        engine: dict = {"type": e.type, "device": e.device}
        put(engine, "tensor_parallel_size", e.tensor_parallel_size)
        put(engine, "max_context", e.max_context)
        put(engine, "max_patches", e.max_patches)
        put(engine, "max_lanes", e.max_lanes)
        put(engine, "measure", e.measure)
        put(engine, "profile", e.profile)
        put(engine, "kernels_dir", e.kernels_dir)
        for key, value in e.options.items():
            if key in engine or key == "memory":
                raise ValueError(f"engine option {key!r} collides with a common [engine] key")
            engine[key] = value
        if "max_context" not in engine:
            env_context = os.environ.get("PIE_MAX_CONTEXT")
            if env_context:
                engine["max_context"] = int(env_context)

        cluster = _block(self.cluster)
        offload = _block(self.offload)

        buf = io.StringIO()
        _emit_table(buf, "server", _block(self.server))
        _emit_table(buf, "telemetry", _block(self.telemetry), leading_newline=True)
        _emit_table(buf, "model", model, leading_newline=True)
        _emit_table(buf, "routes", routes, leading_newline=True)
        _emit_table(buf, "engine", engine, leading_newline=True)
        _emit_table(buf, "engine.memory", memory, leading_newline=True)
        _emit_table(buf, "runtime", _block(self.runtime), leading_newline=True)
        _emit_table(buf, "sandbox", _block(self.sandbox), leading_newline=True)
        _emit_table(buf, "cluster", cluster, leading_newline=True)
        _emit_table(buf, "offload", offload, leading_newline=True)
        return buf.getvalue().lstrip("\n")


def _block(obj) -> dict:
    """A dataclass as `{key: value}` without its `None`s. `*_mb` fields are
    counts here and size strings in the file (`warm_memory_mb=64` ->
    `warm_memory="64MiB"`)."""
    out = {}
    if not is_dataclass(obj):
        return out
    for f in fields(obj):
        v = getattr(obj, f.name)
        if v is None:
            continue
        key = f.metadata.get("key", f.name)
        if key.endswith("_mb"):
            out[key[: -len("_mb")]] = _mib(v)
        else:
            out[key] = v
    return out


def _mib(value: Optional[int]) -> Optional[str]:
    return None if value is None else f"{value}MiB"


def _emit_table(buf, name: str, kv: dict, leading_newline: bool = False) -> None:
    if not kv:
        return
    if leading_newline:
        buf.write("\n")
    buf.write(f"[{name}]\n")
    for k, v in kv.items():
        buf.write(f"{_key(k)} = {_render(v)}\n")


def _key(name: str) -> str:
    bare = name and all(c.isascii() and (c.isalnum() or c in "_-") for c in name)
    return name if bare else json.dumps(name, ensure_ascii=False)


def _render(v) -> str:
    if is_dataclass(v):
        v = _block(v)
    if isinstance(v, os.PathLike):
        v = os.fspath(v)
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, float)):
        return str(v)
    if isinstance(v, str):
        # A JSON string is a TOML basic string.
        return json.dumps(v, ensure_ascii=False)
    if isinstance(v, list):
        return "[" + ", ".join(_render(x) for x in v) + "]"
    if isinstance(v, dict):
        items = ", ".join(f"{_key(k)} = {_render(val)}" for k, val in v.items() if val is not None)
        return "{ " + items + " }"
    raise TypeError(f"cannot render {type(v).__name__} as TOML: {v!r}")
