"""
Tokenizers — ``pie:inferlet/tokenizer``.

:func:`get` gives one of the model's tokenizers by the name the model gives
it (:func:`names` lists them). The module's other functions answer for the
model's only tokenizer, and trap for a model of none or of several::

    from inferlet import tokenizer
    from inferlet.tokenizer import control, data

    tokens = tokenizer.encode("hello")
    text = tokenizer.decode(tokens)

    # A prompt whose user text spells no turn marker, whatever it holds.
    tok = tokenizer.get("tokenizer")
    ids = tok.encode_marked([control("<|im_start|>user\\n"), data(asked)])
"""

from __future__ import annotations

from typing import Iterable

from wit_world.imports import tokenizer as _tokenizer
from wit_world.imports.tokenizer import Mark, Piece


def control(text: str) -> Piece:
    """Text the inferlet's template wrote: added tokens in it are matched."""
    return Piece(Mark.CONTROL, text)


def data(text: str) -> Piece:
    """Text the request gave: no added token in it is matched, but one of
    whitespace alone."""
    return Piece(Mark.DATA, text)


class Tokenizer:
    """One of the model's tokenizers, from :func:`get`."""

    __slots__ = ("_inner",)

    def __init__(self, inner) -> None:
        self._inner = inner

    def encode(self, text: str) -> list[int]:
        """Encode text into token IDs, every added token it spells matched."""
        return list(self._inner.encode(text))

    def encode_marked(self, run: Iterable[Piece]) -> list[int]:
        """Encode the pieces of ``run`` (:func:`control`, :func:`data`) as one
        text. An added token is matched where all of it is control."""
        return list(self._inner.encode_marked(list(run)))

    def decode(self, tokens: list[int]) -> str:
        """Decode token IDs back to text."""
        return self._inner.decode(list(tokens))

    def token_id(self, literal: str) -> int | None:
        """The id of the token ``literal`` spells."""
        return self._inner.token_id(literal)

    def token_bytes(self, tokens: list[int]) -> list[bytes]:
        """The byte sequence of each token id."""
        return [bytes(b) for b in self._inner.token_bytes(list(tokens))]

    def tokens_with_prefix(self, prefix: bytes) -> list[int]:
        """Every token id whose bytes start with ``prefix``."""
        return list(self._inner.tokens_with_prefix(bytes(prefix)))

    def special_tokens(self) -> tuple[list[int], list[bytes]]:
        """Returns ``(token_ids, token_bytes)`` for special tokens."""
        return _split(self._inner.special_tokens())

    def vocab_size(self) -> int:
        """How many ids it has."""
        return self._inner.vocab_size()

    def role(self, name: str) -> int | None:
        """The id of the token the model gives ``name`` (pad, bos, eos...)."""
        return self._inner.role(name)


def names() -> list[str]:
    """The names of the model's tokenizers, in order: empty for a model that
    reads no text."""
    return list(_tokenizer.list())


def get(name: str) -> Tokenizer | None:
    """The tokenizer the model names ``name``, None where it names no such."""
    inner = _tokenizer.get(name)
    return None if inner is None else Tokenizer(inner)


def encode(text: str) -> list[int]:
    """Encode text into token IDs."""
    return list(_tokenizer.encode(text))


def decode(tokens: list[int]) -> str:
    """Decode token IDs back to text."""
    return _tokenizer.decode(tokens)


def _split(tokens) -> tuple[list[int], list[bytes]]:
    return [t.id for t in tokens], [bytes(t.bytes) for t in tokens]


def vocabs() -> tuple[list[int], list[bytes]]:
    """Returns ``(token_ids, token_bytes)`` for the full vocabulary."""
    return _split(_tokenizer.vocabs())


def token_bytes(tokens: list[int]) -> list[bytes]:
    """The byte sequence of each token id."""
    return [bytes(b) for b in _tokenizer.token_bytes(list(tokens))]


def tokens_with_prefix(prefix: bytes) -> list[int]:
    """Every token id whose bytes start with ``prefix``."""
    return list(_tokenizer.tokens_with_prefix(bytes(prefix)))


def split_regex() -> str:
    """Returns the tokenizer's split regular expression."""
    return _tokenizer.split_regex()


def special_tokens() -> tuple[list[int], list[bytes]]:
    """Returns ``(token_ids, token_bytes)`` for special tokens."""
    return _split(_tokenizer.special_tokens())


def role(name: str) -> int | None:
    """The id of the token the model gives ``name`` (pad, bos, eos...), None
    where it gives that role none."""
    return _tokenizer.role(name)
