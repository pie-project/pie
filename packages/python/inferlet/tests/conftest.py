"""
Mock WIT bindings for unit-testing the inferlet library outside a componentize-py
build.

The real `wit_world` package only exists inside such a build, so importing
`inferlet` on a plain interpreter fails. These stubs stand in for the imports
the hand-written layer actually uses, and nothing else.

SCOPE: the non-forward interfaces only, which is the whole of the inferlet library's
hand-written layer today. The forward-pass surface has no Python counterpart
yet -- see `inferlet/__init__.py` and `scripts/check-inferlet-interfaces.sh`. When
it lands, the channel / working-set / pipeline / forward* stubs belong here.

These are stubs, not a simulator: enough to prove the wrapper layer calls the
right binding and marshals the result, and no more. That the inferlet library matches the
REAL world is proven by actually building a component --

    componentize-py -d crates/inferlet/wit -w inferlet componentize \\
        -p . -p packages/python/inferlet/src -p packages/python/inferlet/src/inferlet/bindings app

-- which is the check `release-pypi.yml` notes it cannot run. A stub can be
made to agree with a world that does not exist.
"""

from __future__ import annotations

import enum
import sys
import types
from dataclasses import dataclass
from enum import Enum


# ---------------------------------------------------------------------------
# pie:inferlet/model
# ---------------------------------------------------------------------------


class InputAxis(Enum):
    LANE = 0
    ROW = 1
    VOXEL = 2


def _make_model() -> types.ModuleType:
    m = types.ModuleType("wit_world.imports.model")
    m.InputAxis = InputAxis
    m.InputDecl = InputDeclStub
    m.LaneDecl = LaneDeclStub
    m.OutputDecl = OutputDeclStub
    m.RowCount_Exact = RowCountExactStub
    m.RowCount_Multiple = RowCountMultipleStub
    m.RowCount_PatchesPlus = RowCountPatchesPlusStub
    m.RowCount_Most = RowCountMostStub
    m.RowCount_MultipleUpTo = RowCountMultipleUpToStub
    m.RowCount = (
        RowCountExactStub
        | RowCountMultipleStub
        | RowCountPatchesPlusStub
        | RowCountMostStub
        | RowCountMultipleUpToStub
    )
    m.SwitchDecl = SwitchDeclStub
    m.name = lambda: "mock-model"
    m.meta = lambda: "{}"
    m.output_vocab_size = lambda: 151936
    m.kv_page_size = lambda: 16
    m.frame_size = lambda: 1
    m.channel_capacity = lambda: 8
    m.rs_state_size = lambda: 4096
    m.run_ahead_window = lambda: 4
    m.switches = lambda: [SwitchDeclStub("mode", ["encode", "denoise"])]
    m.lane = _lane
    return m




@dataclass
class RowCountExactStub:
    value: int


@dataclass
class RowCountMultipleStub:
    value: int


@dataclass
class RowCountPatchesPlusStub:
    value: object


@dataclass
class RowCountMostStub:
    value: int


@dataclass
class RowCountMultipleUpToStub:
    value: object


@dataclass
class SwitchDeclStub:
    name: str
    values: list[str]


@dataclass
class InputDeclStub:
    name: str
    axis: InputAxis
    width: int
    dtype: object
    rows: int | None


@dataclass
class OutputDeclStub:
    name: str
    axis: InputAxis
    width: int
    dtype: object
    layers: int
    max_rows: int
    readout: bool
    planes: list[int]


@dataclass
class LaneDeclStub:
    inputs: list
    state: bool
    embeds: bool
    outputs: list[OutputDeclStub]


def _lane(switches) -> LaneDeclStub:
    denoise = ("mode", "denoise") in switches
    inputs = [InputDeclStub("self_cond_ids", InputAxis.ROW, 4, "i32", None)] if denoise else []
    logits = OutputDeclStub("logits", InputAxis.ROW, 151936, Dtype.F32, 0, 256, True, [])
    return LaneDeclStub(inputs, True, True, [logits])


# ---------------------------------------------------------------------------
# pie:inferlet/tokenizer
# ---------------------------------------------------------------------------


@dataclass
class _Token:
    id: int
    bytes: bytes


class _Mark(enum.Enum):
    CONTROL = 0
    DATA = 1


@dataclass
class _Piece:
    mark: _Mark
    text: str


class _Handle:
    """A byte-identity codec with one added token, ``<eos>``."""

    def encode(self, text):
        return self.encode_marked([_Piece(_Mark.CONTROL, text)])

    def encode_marked(self, run):
        ids = []
        for piece in run:
            parts = piece.text.split("<eos>") if piece.mark is _Mark.CONTROL else [piece.text]
            for i, part in enumerate(parts):
                ids += ([256] if i else []) + [ord(c) for c in part]
        return ids

    def decode(self, tokens):
        return "".join("<eos>" if t == 256 else chr(t) for t in tokens)

    def token_id(self, literal):
        return 256 if literal == "<eos>" else None

    def token_bytes(self, tokens):
        return [self.decode([t]).encode() for t in tokens]

    def tokens_with_prefix(self, prefix):
        return list(prefix)

    def special_tokens(self):
        return [_Token(256, b"<eos>")]

    def vocab_size(self):
        return 257

    def role(self, name):
        return 256 if name == "eos" else None


def _make_tokenizer() -> types.ModuleType:
    m = types.ModuleType("wit_world.imports.tokenizer")
    # Byte-identity codec: keeps assertions readable while still exercising
    # the list()/str marshalling the wrapper does.
    m.encode = lambda text: [ord(c) for c in text]
    m.decode = lambda tokens: "".join(chr(t) for t in tokens)
    m.Token = _Token
    m.Mark = _Mark
    m.Piece = _Piece
    m.list = lambda: ["tokenizer", "tokenizer_2"]
    m.get = lambda name: _Handle() if name in m.list() else None
    m.vocabs = lambda: [_Token(0, b"a"), _Token(1, b"b")]
    m.split_regex = lambda: r"\w+"
    m.special_tokens = lambda: [_Token(2, b"<eos>")]
    m.token_bytes = lambda tokens: [bytes([t]) for t in tokens]
    m.tokens_with_prefix = lambda prefix: list(prefix)
    return m


# ---------------------------------------------------------------------------
# pie:inferlet/session
# ---------------------------------------------------------------------------


class SessionSpy:
    """Records what the session wrapper sent; scripts what it receives."""

    def __init__(self) -> None:
        self.sent: list[str] = []
        self.sent_files: list[tuple[bytes, str | None]] = []
        self.to_receive: list[str | None] = []
        self.files_to_receive: list[bytes | None] = []
        # What the launch moved in, by name: (kind, handle).
        self.moved_in: dict[str, tuple[object, object]] = {}
        self.given: list[tuple[str, object]] = []

    def reset(self) -> None:
        self.sent.clear()
        self.sent_files.clear()
        self.to_receive.clear()
        self.files_to_receive.clear()
        self.moved_in.clear()
        self.given.clear()


SESSION_SPY = SessionSpy()


def _make_session(spy: SessionSpy) -> types.ModuleType:
    m = types.ModuleType("wit_world.imports.session")

    def send(message: str) -> None:
        spy.sent.append(message)

    async def receive() -> str | None:
        return spy.to_receive.pop(0) if spy.to_receive else None

    def send_file(data, name: str | None) -> None:
        spy.sent_files.append((data.bytes(), name))

    async def receive_file():
        return BlobStub(spy.files_to_receive.pop(0)) if spy.files_to_receive else None

    m.HandleKind = enum.Enum("HandleKind", ["WORKING_SET", "MATCHER", "FRAMES", "PCM"])
    for case in ("WorkingSet", "Matcher", "Frames", "Pcm"):
        setattr(m, f"Handle_{case}", dataclass(type(f"Handle_{case}", (), {"__annotations__": {"value": object}})))

    def take(name: str, kind):
        held = spy.moved_in.get(name)
        if held is None or held[0] != kind:
            return None
        del spy.moved_in[name]
        return held[1]

    def give(name: str, h) -> None:
        spy.given.append((name, h))

    m.send = send
    m.receive = receive
    m.send_file = send_file
    m.receive_file = receive_file
    m.take = take
    m.give = give
    return m


def _make_system() -> types.ModuleType:
    m = types.ModuleType("wit_world.imports.system")

    async def shared(name: str):
        if "/" in name:
            from componentize_py_types import Err

            raise Err("a name is one file's, not a path")
        return BlobStub(b"read") if name == "words" else None

    m.shared = shared
    return m


# ---------------------------------------------------------------------------
# The forward-pass surface: pie:inferlet/{types, channel, pipeline,
# working-set, forward} + the
# componentize-py `Err` type. Enough for `inferlet.eta.bridge` to import and
# for its host-side plumbing to be exercised without a device: a `Channel`
# remembers what was put; `take()` hands it back.
# ---------------------------------------------------------------------------


class Dtype(Enum):
    F32 = 0
    I32 = 1
    U32 = 2
    BOOL = 3


class WitErr(Exception):
    def __init__(self, value) -> None:
        super().__init__(value)
        self.value = value


def _make_componentize_py_types() -> types.ModuleType:
    m = types.ModuleType("componentize_py_types")
    m.Err = WitErr
    m.Ok = type("Ok", (), {"__init__": lambda self, value: setattr(self, "value", value)})
    m.Result = object
    m.Some = type("Some", (), {"__init__": lambda self, value: setattr(self, "value", value)})
    return m


def _make_types() -> types.ModuleType:
    m = types.ModuleType("wit_world.imports.pie_inferlet_types")
    m.Dtype = Dtype
    return m


class ChannelStub:
    created: list["ChannelStub"] = []

    def __init__(self, shape, dtype, capacity) -> None:
        self.shape, self.dtype, self.capacity = list(shape), dtype, capacity
        self.cells: list[bytes] = []
        ChannelStub.created.append(self)

    def put(self, value: bytes) -> None:
        self.cells.append(bytes(value))

    def set(self, value: bytes) -> None:
        if not self.cells:
            raise WitErr("set on an empty channel")
        self.cells[0] = bytes(value)

    async def take(self) -> bytes:
        if not self.cells:
            raise WitErr("take on an empty channel (stub)")
        return self.cells.pop(0)

    async def read(self) -> bytes:
        if not self.cells:
            raise WitErr("read on an empty channel (stub)")
        return self.cells[0]


def _make_channel() -> types.ModuleType:
    m = types.ModuleType("wit_world.imports.channel")
    m.Channel = ChannelStub
    return m


class PipelineStub:
    def __init__(self) -> None:
        self.closed = False

    def close(self) -> None:
        self.closed = True

    def retract(self, fires: int) -> None:
        pass


def _make_pipeline() -> types.ModuleType:
    m = types.ModuleType("wit_world.imports.pipeline")
    m.Pipeline = PipelineStub
    return m


class WorkingSetStub:
    def reserve(self, end: int) -> None:
        pass

    def folded(self) -> int:
        return 0

    def fork(self, on):
        return WorkingSetStub()

    def share(self, scope) -> None:
        pass

    def hold(self, on, prefix) -> int:
        self.asked = prefix
        return 7


def _make_working_set() -> types.ModuleType:
    m = types.ModuleType("wit_world.imports.working_set")
    m.WorkingSet = WorkingSetStub
    m.Run_Tokens = lambda value: ("tokens", value)
    m.Run_Heard = lambda value: ("heard", value)
    m.HeardRun = lambda clip, rows, switches, how: (clip, rows, switches, how)
    return m


@dataclass
class StateGeometry:
    positions: object
    slots: object
    kv_len: object
    fold: object
    parents: object
    parents_end: object


class ForwardPassStub:
    """Records what a pass was given; `program` keeps the container bytes."""

    submitted: list[tuple[object, list]] = []

    def __init__(self) -> None:
        self.embedded = None
        self.state_args = None
        self.checkpoint_slots = None
        self.program_bytes: bytes | None = None
        self.program_channels: list | None = None
        self.switches: list[tuple[int, str, str]] = []
        self.final_stated = 0

    def embed(self, tokens, indptr) -> None:
        self.embedded = (tokens, indptr)

    def readout(self, indices) -> None:
        self.readout_ch = indices

    def state(self, lanes, geom) -> None:
        self.state_args = (list(lanes), geom)

    def checkpoints(self, slots) -> None:
        self.checkpoint_slots = list(slots)

    final_refusal: str | None = None

    def final_rows(self) -> None:
        if self.final_refusal:
            raise WitErr(self.final_refusal)
        self.final_stated += 1

    def media(self, lane: int, spans) -> None:
        self.spans = (lane, spans)

    def heard(self, lane: int, clip, first: int, how: bytes) -> None:
        self.heard_clip = (lane, clip, first, how)

    def switch(self, lane: int, name: str, value: str) -> None:
        self.switches.append((lane, name, value))

    def program(self, container_bytes: bytes, channels) -> None:
        self.program_bytes = bytes(container_bytes)
        self.program_channels = list(channels)


def _make_forward() -> types.ModuleType:
    m = types.ModuleType("wit_world.imports.forward")
    m.ForwardPass = ForwardPassStub
    m.StateGeometry = StateGeometry
    m.MediaSpan_Image = lambda v: ("image", v)
    m.MediaSpan_Audio = lambda v: ("audio", v)
    m.MediaSpan_Stills = lambda v: ("stills", v)
    m.MediaAt = lambda at, span: (at, span)

    def submit(on, slots) -> None:
        ForwardPassStub.submitted.append((on, list(slots)))

    m.submit = submit
    m.park = lambda on: None
    return m


# ---------------------------------------------------------------------------
# pie:inferlet/grammar, media — enough for the wrappers to import and
# marshal; a grammar "matches" everything and terminates after 3 tokens.
# ---------------------------------------------------------------------------


class GrammarStub:
    def __init__(self, source: str) -> None:
        self.source = source

    @classmethod
    def from_json_schema(cls, schema: str):
        if schema == "bad":
            raise WitErr("not a schema")
        return cls(schema)

    @classmethod
    def json(cls):
        return cls("json")

    @classmethod
    def from_regex(cls, pattern: str):
        return cls(pattern)

    @classmethod
    def from_ebnf(cls, ebnf: str):
        return cls(ebnf)

    def to_string(self) -> str:
        return self.source


class MatcherStub:
    def __init__(self, grammar, stop_tokens) -> None:
        self.grammar = grammar
        self.stop_tokens = stop_tokens
        self.accepted: list[int] = []

    def accept_tokens(self, ids) -> None:
        if 999 in ids:
            raise WitErr("token 999 is not allowed")
        self.accepted.extend(ids)

    def mask(self):
        return [0b101]

    def is_terminated(self) -> bool:
        return len(self.accepted) >= 3

    def reset(self) -> None:
        self.accepted.clear()

    def fork(self):
        m = MatcherStub(self.grammar, self.stop_tokens)
        m.accepted = list(self.accepted)
        return m

    def rollback(self, n: int) -> None:
        del self.accepted[len(self.accepted) - n :]

    def rollback_capacity(self) -> int:
        return len(self.accepted)


def _make_grammar() -> types.ModuleType:
    m = types.ModuleType("wit_world.imports.grammar")
    m.Grammar = GrammarStub
    m.Matcher = MatcherStub
    return m


@dataclass
class MergedGridStub:
    t: int
    h: int
    w: int


class ImageStub:
    @classmethod
    def decode(cls, b):
        if not b.data:
            raise WitErr("empty audio")
        return cls()

    @classmethod
    def from_frames(cls, frames):
        if frames is None:
            raise WitErr("no frames")
        return cls()

    def digest(self):
        return b"\x01\x02"

    def token_count(self):
        return 3

    def position_span(self):
        return 1

    def grid(self):
        return MergedGridStub(1, 2, 3)


class AudioStub:
    @classmethod
    def decode(cls, b):
        if not b.data:
            raise WitErr("empty audio")
        return cls()

    def digest(self):
        return b"\x01\x02"

    def mels(self):
        return 128

    def frames(self):
        return 3

    def seconds(self):
        return 0.03


def _make_media() -> types.ModuleType:
    m = types.ModuleType("wit_world.imports.media")
    m.MergedGrid = MergedGridStub
    m.Image = ImageStub
    m.Audio = AudioStub
    m.Strided = lambda offset, stride: (offset, stride)
    m.Place = lambda row, col: (row, col)
    m.Lay_At = lambda value: ("at", value)
    m.Lay_Placed = lambda value: ("placed", value)
    m.LaidStill = lambda still, laid, time: (still, laid, time)
    m.StillsRun = lambda rows, stills, row_ends, ends, text: (
        rows,
        stills,
        row_ends,
        ends,
        text,
    )
    m.stills_digest = lambda run: b"\x03\x04"
    return m


def _make_frames() -> types.ModuleType:
    m = types.ModuleType("wit_world.imports.frames")
    m.ImageFormat = Enum("ImageFormat", "PNG JPEG WEBP RAW_RGB8 Y4M MP4_H264")
    m.AudioFormat = Enum("AudioFormat", "WAV RAW_F32")
    m.Filter = Enum("Filter", "BOX BILINEAR HAMMING BICUBIC LANCZOS BILINEAR_NO_ANTIALIAS BICUBIC_NO_ANTIALIAS")
    for name in ("FrameBounds", "Encodes", "Encodes_Any", "Encodes_Within", "Encodes_Nothing"):
        setattr(m, name, type(name, (), {}))
    m.Frames = type("Frames", (), {})
    m.Pcm = type("Pcm", (), {})
    return m


def _make_blob() -> types.ModuleType:
    m = types.ModuleType("wit_world.imports.blob")
    m.Blob = BlobStub
    return m


class BlobStub:
    def __init__(self, data: bytes = b"") -> None:
        self.data = data

    @classmethod
    def from_bytes(cls, data: bytes, content_type: str):
        return cls(bytes(data))

    def bytes(self) -> bytes:
        return self.data


# ---------------------------------------------------------------------------
# Installation
# ---------------------------------------------------------------------------


def install() -> None:
    """Register the stub `wit_world` package in `sys.modules`.

    Import-time, not fixture-time: `inferlet`'s modules bind their WIT imports
    at module scope, so the stubs must be in place before the first
    `import inferlet` anywhere in the session.
    """
    if "wit_world" in sys.modules:
        return

    wit_world = types.ModuleType("wit_world")
    imports = types.ModuleType("wit_world.imports")
    wit_world.imports = imports

    submodules = {
        "model": _make_model(),
        "tokenizer": _make_tokenizer(),
        "session": _make_session(SESSION_SPY),
        "system": _make_system(),
        "pie_inferlet_types": _make_types(),
        "channel": _make_channel(),
        "pipeline": _make_pipeline(),
        "working_set": _make_working_set(),
        "forward": _make_forward(),
        "grammar": _make_grammar(),
        "media": _make_media(),
        "frames": _make_frames(),
        "blob": _make_blob(),
    }
    sys.modules.setdefault("componentize_py_types", _make_componentize_py_types())

    sys.modules["wit_world"] = wit_world
    sys.modules["wit_world.imports"] = imports
    for name, module in submodules.items():
        setattr(imports, name, module)
        sys.modules[f"wit_world.imports.{name}"] = module


install()
