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

from dataclasses import dataclass, field
from enum import Enum

from wit_world.imports import model as _model

Fact = _model.Fact
InputAxis = _model.InputAxis
InputDecl = _model.InputDecl
LaneDecl = _model.LaneDecl
OutputDecl = _model.OutputDecl
RowCount = _model.RowCount
RowCount_Exact = _model.RowCount_Exact
RowCount_Multiple = _model.RowCount_Multiple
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


def architecture() -> str:
    """Model architecture identifier (e.g. ``"gemma4"``, ``"qwen3_6"``)."""
    return _model.architecture()


@dataclass(frozen=True)
class BlockDrafter:
    """What a guest needs to seed a BLOCK drafter's draft pass."""

    rows: int
    mask_token: int
    proposals_from: int


def draft_block() -> BlockDrafter | None:
    """The bound model's block drafter (its ``draft.*`` facts), if it carries one."""
    stated = facts()
    rows = _int(stated, "draft.rows")
    mask_token = _int(stated, "draft.mask_token")
    proposals_from = _int(stated, "draft.proposals_from")
    if not rows or mask_token is None or proposals_from is None:
        return None
    return BlockDrafter(rows, mask_token, proposals_from)


def draft_depth() -> int:
    """Tokens the model's draft head chains in one pass; 0 with no head."""
    return _model.draft_depth()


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


# -- generative facts ----------------------------------------------------------


def switches() -> list[SwitchDecl]:
    """Every switch the bound model declares; each value list's first is its default."""
    return _model.switches()


def switch(name: str) -> SwitchDecl | None:
    """The switch `name` the model declares, or ``None``."""
    return next((d for d in _model.switches() if d.name == name), None)


def lane(switches: list[tuple[str, str]]) -> LaneDecl:
    """The lane of these ``(name, value)`` switches; unset ones take their defaults."""
    return _model.lane(list(switches))


def facts() -> list[Fact]:
    """Every fact the bound model states by name, in name order: what its
    program states (``model(..., facts = ...)``) and the block drafter the
    engine seeds (``draft.*``)."""
    return _model.facts()


def fact(name: str):
    """The value of the fact ``name`` the bound model states (``int``,
    ``float``, ``bool``, ``str``, or a list of numbers), or ``None``."""
    return _find(facts(), name)


def _find(stated: list[Fact], name: str):
    return next((f.value.value for f in stated if f.name == name), None)


def _int(stated: list[Fact], name: str) -> int | None:
    v = _find(stated, name)
    return v if isinstance(v, int) and not isinstance(v, bool) else None


def _float(stated: list[Fact], name: str) -> float | None:
    v = _find(stated, name)
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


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
    """The latent space a denoiser works in (its ``latent.*`` facts), or ``None``."""
    stated = facts()
    values = [
        _int(stated, f"latent.{name}")
        for name in ("channels", "spatial_compression", "temporal_compression", "first_frames")
    ]
    return None if None in values else LatentSpace(*values)


_KINDS = {"flow": ScheduleKind.FLOW, "epsilon": ScheduleKind.EPSILON, "v": ScheduleKind.V}
_STREAM = "schedule.stream_shift."


def schedule() -> ScheduleFact | None:
    """The schedule the denoiser was trained under (its ``schedule.*``
    facts), or ``None`` when nothing states one."""
    stated = facts()
    word = _find(stated, "schedule.kind")
    kind = _KINDS.get(word) if isinstance(word, str) else None
    shift = _float(stated, "schedule.shift")
    train_steps = _int(stated, "schedule.train_steps")
    if kind is None or shift is None or train_steps is None:
        return None
    pinned = _find(stated, "schedule.pinned_sigmas")
    return ScheduleFact(
        kind,
        shift,
        train_steps,
        _float(stated, "schedule.boundary"),
        [float(x) for x in pinned] if isinstance(pinned, list) else [],
        [StreamShift(f.name[len(_STREAM):], float(f.value.value)) for f in stated if f.name.startswith(_STREAM)],
    )


def max_pass_rows() -> int:
    """The most rows one pass may bind, across all its lanes."""
    return _model.max_pass_rows()
