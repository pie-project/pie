"""
Chat formats: the prompt a release's template writes, by the format's name.

A model's chat format is named as ``drivers/README.md`` names it,
``<driver>/<format>`` (``chatml/qwen3``); a bare format names the one driver
that has it. The formats are the drivers' own (``drivers/compat/src/formats`` in the Pie
repository), written out as data in ``formats.json`` beside this module. A
test there checks this table against them::

    from inferlet import chat

    fmt = chat.Format.named(input["format"])
    prompt = fmt.prompt("You are terse.", "Count from one.")
    stops = set(fmt.stop_tokens())

A raw completion prompt is ``fmt.prefix() + model.encode(text)``.
"""

from __future__ import annotations

import datetime
import json
import pathlib

from . import tokenizer as _tokenizer
from .tokenizer import control, data

_TABLE: dict = json.loads(
    pathlib.Path(__file__).with_name("formats.json").read_text(encoding="utf-8")
)

#: Every chat format, ``<driver>/<format>``.
NAMES: list[str] = sorted(_TABLE["formats"])


def resolve(name: str) -> str:
    """The full name ``name`` stands for: itself, or the one full name a bare
    format has. Raises :class:`ValueError` for a name no format has, or a bare
    one two drivers share, listing the names it might be."""
    if name in _TABLE["formats"]:
        return name
    bare = [full for full in NAMES if full.split("/", 1)[1] == name]
    if len(bare) == 1:
        return bare[0]
    if not bare:
        raise ValueError(f"no chat format is named `{name}`; the formats are {', '.join(NAMES)}")
    raise ValueError(f"`{name}` is a format of more than one driver: name one of {', '.join(bare)}")


def _only() -> _tokenizer.Tokenizer:
    names = _tokenizer.names()
    if len(names) != 1:
        raise ValueError(f"a chat format reads one tokenizer, and the model has {len(names)}")
    return _tokenizer.get(names[0])


def _date(spec: str, slot: str, when: datetime.date) -> str:
    day = when - datetime.timedelta(days=1) if slot == "yesterday" else when
    return day.strftime(spec)


def _trim(text: str, how: str) -> str:
    """``text`` as the template trims a message's."""
    return {"start": text.lstrip, "end": text.rstrip, "both": text.strip}.get(how, lambda: text)()


class Format:
    """A chat format: what a release's template writes, by name."""

    __slots__ = ("_name", "_row", "_stops")

    def __init__(self, name: str) -> None:
        self._name = resolve(name)
        self._row = _TABLE["formats"][self._name]
        self._stops: list[int] | None = None

    @classmethod
    def named(cls, name: str) -> "Format":
        """The format ``name`` names (see :func:`resolve`)."""
        return cls(name)

    @classmethod
    def asked(cls, name: str | None) -> "Format":
        """The format an inferlet's input names; ``None`` is refused with the
        names."""
        if name is None:
            raise ValueError(f"name the model's chat format (`format`), one of {', '.join(NAMES)}")
        return cls(name)

    @property
    def name(self) -> str:
        """Its full name, ``<driver>/<format>``."""
        return self._name

    def prefix(self) -> list[int]:
        """What a raw completion prompt opens on: the model's ``<bos>`` where
        the template writes one, else nothing."""
        bos = self._row["bos"]
        if bos is None:
            return []
        if "role" in bos:
            got = _tokenizer.role(bos["role"])
        else:
            got = _only().token_id(bos["literal"])
        return [] if got is None else [got]

    def stop_tokens(self) -> list[int]:
        """The model's tokens that end its turn. Raises :class:`ValueError` for
        one the model's tokenizer has no token for: the format is not the
        model's."""
        if self._stops is None:
            tok = _only()
            stops = []
            for literal in self._row["stops"]:
                got = tok.token_id(literal)
                if got is None:
                    raise ValueError(
                        f"the model has no token `{literal}`, which `{self._name}` ends a "
                        "turn on: it is not this model's format"
                    )
                stops.append(got)
            for literal in self._row["optional_stops"]:
                got = tok.token_id(literal)
                if got is not None:
                    stops.append(got)
            self._stops = stops
        return list(self._stops)

    def is_stop(self, token: int) -> bool:
        """Whether ``token`` ends the model's turn."""
        return token in self.stop_tokens()

    def prompt(self, system: str | None, user: str, thinking: bool | None = None) -> list[int]:
        """A system message (``None`` for none) and a user's, then the cue:
        thinking as ``thinking`` asks, the model's default where it is
        ``None``. Raises :class:`ValueError` for what the template refuses."""
        said = "user" if system is None else "system"
        asked = {None: "default", True: "thinking", False: "no_thinking"}[thinking]
        written = self._row["prompts"][said][asked]
        if "refused" in written:
            raise ValueError(f"`{self._name}`: {written['refused']}")
        today = datetime.datetime.now(datetime.timezone.utc).date()
        slots = {"system": system or "", "user": user}
        tok = _only()
        tokens: list[int] = []
        for run in written["runs"]:
            pieces = []
            for piece in run:
                if "control" in piece:
                    pieces.append(control(piece["control"]))
                elif "data" in piece:
                    pieces.append(data(piece["data"]))
                else:
                    slot = piece["slot"]
                    if "date" in piece:
                        text = _date(piece["date"], slot, today)
                    else:
                        text = _trim(slots[slot], piece["trim"])
                    pieces.append(control(text) if piece["mark"] == "control" else data(text))
            tokens += tok.encode_marked(pieces)
        return tokens or [0]


__all__ = ["NAMES", "Format", "resolve"]
