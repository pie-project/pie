"""
Model — global accessors for ``pie:inferlet/model``.

The engine serves exactly one model, so these are module-level functions
over that single bound model (no ``model`` resource handle)::

    from inferlet import model

    print(model.name())

The tokenizer surface (encode/decode/vocabs/special_tokens/split_regex)
lives in the sibling :mod:`inferlet.tokenizer` module and is re-exported
here, so ``model.encode``/``model.decode`` read off ``model`` in inferlet
source the way they do in the Rust `inferlet` crate.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from enum import Enum

from wit_world.imports import forward as _forward
from wit_world.imports import model as _model

InputAxis = _model.InputAxis
InputDecl = _model.InputDecl
LaneDecl = _model.LaneDecl
OutputDecl = _model.OutputDecl
RowCount = _model.RowCount
RowCount_Exact = _model.RowCount_Exact
RowCount_Multiple = _model.RowCount_Multiple
RowCount_PatchesPlus = _model.RowCount_PatchesPlus
RowCount_Most = _model.RowCount_Most
RowCount_MultipleUpTo = _model.RowCount_MultipleUpTo
SwitchDecl = _model.SwitchDecl

from .tokenizer import (  # noqa: F401 — re-exported, as the Rust `model` module does
    encode,
    decode,
    vocabs,
    split_regex,
    special_tokens,
    role,
    token_bytes,
    tokens_with_prefix,
)


def name() -> str:
    """Name of the bound model."""
    return _model.name()


def meta() -> dict:
    """What the bound model publishes of itself to its guests: its
    program's ``model(..., meta = ...)``, parsed; ``{}`` where it states none."""
    try:
        stated = json.loads(_model.meta())
    except ValueError:
        return {}
    return stated if isinstance(stated, dict) else {}


def _at(stated: dict, *path: str):
    for key in path:
        if not isinstance(stated, dict):
            return None
        stated = stated.get(key)
    return stated


def _int(v) -> int | None:
    return v if isinstance(v, int) and not isinstance(v, bool) else None


def _float(v) -> float | None:
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


@dataclass(frozen=True)
class BlockDrafter:
    """What a guest needs to seed a BLOCK drafter's draft pass."""

    rows: int
    mask_token: int
    proposals_from: int


def draft_block() -> BlockDrafter | None:
    """The bound model's block drafter (its meta's ``draft.block``), where
    it states one and its deployment serves it (its ``reading`` switch reads
    a ``draft``)."""
    reading = switch("reading")
    if reading is None or "draft" not in reading.values:
        return None
    block = _at(meta(), "draft", "block")
    if not isinstance(block, dict):
        return None
    rows = _int(block.get("rows"))
    mask_token = _int(block.get("mask_token"))
    proposals_from = _int(block.get("proposals_from"))
    if not rows or mask_token is None or proposals_from is None:
        return None
    return BlockDrafter(rows, mask_token, proposals_from)


def draft_depth() -> int:
    """Tokens the model's draft head chains in one pass (its meta's
    ``draft.depth``); 0 with no head."""
    return _int(_at(meta(), "draft", "depth")) or 0


def run_ahead_window() -> int:
    """Fires one lane may have submitted and not yet taken."""
    return _model.run_ahead_window()


def output_vocab_size() -> int:
    """Logits/output dimension. May exceed the tokenizer's vocabulary size."""
    return _model.output_vocab_size()


def kv_page_size() -> int:
    """Tokens per KV page for the bound model/engine."""
    return _model.kv_page_size()


def frame_size() -> int:
    """Waves per frame (k). A submit takes exactly this many ordered slots."""
    return _model.frame_size()


def channel_capacity() -> int:
    """Host-reader channel capacity, in cells, that sustains the engine's
    run-ahead. Read it per run — unlike :func:`frame_size` it is not
    promised static."""
    return _model.channel_capacity()


def rs_state_size() -> int:
    """Bytes in one folded recurrent-state object. 0 for pure attention."""
    return _model.rs_state_size()


# -- lanes and what a model publishes -----------------------------------------


def adapters() -> list[str]:
    """The adapters served beside the model, by the names `adapter` takes."""
    return _model.adapters()


def adapter(name: str | None) -> None:
    """Compute every working set made from here on, and every pass binding
    none, with the served adapter ``name``; with ``None``, by the model
    alone. Raises where none of the name is served."""
    _forward.adapter(name)


def switches() -> list[SwitchDecl]:
    """Every switch the bound model declares; each value list's first is its default."""
    return _model.switches()


def switch(name: str) -> SwitchDecl | None:
    """The switch `name` the model declares, or ``None``."""
    return next((d for d in _model.switches() if d.name == name), None)


def lane(switches: list[tuple[str, str]]) -> LaneDecl:
    """The lane of these ``(name, value)`` switches; unset ones take their defaults."""
    return _model.lane(list(switches))


@dataclass(frozen=True)
class LatentSpace:
    """The VAE's ``[t, h, w, channels]`` latent; latent frame 0 covers
    ``first_frames`` pixel frames, each later one ``temporal_compression``."""

    channels: int
    spatial_compression: int
    temporal_compression: int
    first_frames: int


class ScheduleKind(Enum):
    """The prediction target a schedule's velocity is."""

    FLOW = 0
    EPSILON = 1
    V = 2


@dataclass(frozen=True)
class StreamShift:
    """The shift one stream's sigma grid is built at."""

    lane: str
    shift: float


@dataclass(frozen=True)
class ScheduleFact:
    """The noise schedule the denoiser was trained under."""

    kind: ScheduleKind
    shift: float
    train_steps: int
    boundary: float | None = None
    pinned_sigmas: list[float] = field(default_factory=list)
    stream_shifts: list[StreamShift] = field(default_factory=list)


def latent() -> LatentSpace | None:
    """The latent space a denoiser works in (its meta's ``latent``), or ``None``."""
    stated = _at(meta(), "latent")
    if not isinstance(stated, dict):
        return None
    values = [
        _int(stated.get(name))
        for name in ("channels", "spatial_compression", "temporal_compression", "first_frames")
    ]
    return None if None in values else LatentSpace(*values)


_KINDS = {"flow": ScheduleKind.FLOW, "epsilon": ScheduleKind.EPSILON, "v": ScheduleKind.V}


def schedule() -> ScheduleFact | None:
    """The schedule the denoiser was trained under (its meta's
    ``schedule``), or ``None`` when nothing states one."""
    stated = _at(meta(), "schedule")
    if not isinstance(stated, dict):
        return None
    word = stated.get("kind")
    kind = _KINDS.get(word) if isinstance(word, str) else None
    shift = _float(stated.get("shift"))
    train_steps = _int(stated.get("train_steps"))
    if kind is None or shift is None or train_steps is None:
        return None
    pinned = stated.get("pinned_sigmas")
    shifts = stated.get("stream_shifts")
    return ScheduleFact(
        kind,
        shift,
        train_steps,
        _float(stated.get("boundary")),
        [float(x) for x in pinned] if isinstance(pinned, list) else [],
        [StreamShift(lane, float(v)) for lane, v in shifts.items()] if isinstance(shifts, dict) else [],
    )


def max_pass_rows() -> int:
    """The most rows one pass may bind, across all its lanes."""
    return _model.max_pass_rows()


def max_pass_clips() -> int:
    """The voxel clips one fire binds; 0 for no bound."""
    return _model.max_pass_clips()


def max_pass_voxels(switches: list[tuple[str, str]]) -> int:
    """The voxel rows one pass of lanes of these ``(name, value)`` switches
    binds, across all its clips; 0 for a lane that reads none."""
    return _model.max_pass_voxels(list(switches))
