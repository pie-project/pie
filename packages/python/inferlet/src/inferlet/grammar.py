"""
Grammar compilation + incremental matching — ``pie:inferlet/grammar``.

:class:`Grammar` compiles a JSON Schema / regex / EBNF source once for the
bound model's vocabulary; :class:`Matcher` walks one generation against it,
exposing the packed allowed-token bitmask that :mod:`inferlet.mask`
interprets::

    from inferlet import chat, grammar, mask
    from inferlet.eta import *

    stops = chat.Format.named(input["format"]).stop_tokens()
    constraint = grammar.Matcher(grammar.Grammar.from_json_schema(schema), stops)
    allowed = Channel([vocab], dtype.bool)
    allowed.put(mask.unpack_mask(constraint.mask(), vocab))
    ...
    constraint.accept_tokens([token])
"""

from __future__ import annotations

from typing import Sequence

from componentize_py_types import Err as _WitErr
from wit_world.imports import grammar as _grammar
from wit_world.imports import session as _wit_session


class GrammarError(Exception):
    """A grammar the host refused to compile, or a token the matcher refused."""


def _wit(what: str, fn, *args):
    try:
        return fn(*args)
    except _WitErr as e:
        raise GrammarError(f"{what}: {e.value}") from None


class Grammar:
    """A compiled constraint grammar."""

    __slots__ = ("_inner",)

    def __init__(self, inner) -> None:
        self._inner = inner

    @classmethod
    def from_json_schema(cls, schema: str) -> "Grammar":
        """A grammar for JSON values conforming to ``schema``."""
        return cls(_wit("grammar from JSON schema", _grammar.Grammar.from_json_schema, schema))

    @classmethod
    def json(cls) -> "Grammar":
        """The grammar of any JSON value."""
        return cls(_grammar.Grammar.json())

    @classmethod
    def from_regex(cls, pattern: str) -> "Grammar":
        return cls(_wit("grammar from regex", _grammar.Grammar.from_regex, pattern))

    @classmethod
    def from_ebnf(cls, ebnf: str) -> "Grammar":
        return cls(_wit("grammar from EBNF", _grammar.Grammar.from_ebnf, ebnf))

    def __str__(self) -> str:
        return self._inner.to_string()


class Matcher:
    """An incremental match of one generation against a :class:`Grammar`.

    ``stop_tokens`` end the output, allowed exactly where the grammar could
    end: the model's, as :meth:`inferlet.chat.Format.stop_tokens` answers them. With
    none, nothing ends it in-grammar: check :meth:`is_terminated` before
    :meth:`mask`, which traps once nothing more may come. An id past the
    tokenizer's vocabulary traps."""

    __slots__ = ("_inner",)

    def __init__(self, grammar: Grammar, stop_tokens: Sequence[int]) -> None:
        self._inner = _grammar.Matcher(grammar._inner, [int(t) for t in stop_tokens])

    @classmethod
    def _wrap(cls, inner) -> "Matcher":
        m = cls.__new__(cls)
        m._inner = inner
        return m

    @classmethod
    def take(cls, name: str) -> "Matcher":
        """The handle the launch moved in under `name`, once."""
        handle = _wit_session.take(name, _wit_session.HandleKind.MATCHER)
        if handle is None:
            raise GrammarError(f"the launch moved in no matcher `{name}`")
        return cls._wrap(handle.value)

    def give(self, name: str) -> None:
        """Hands this matcher back to the client under the launch's `name`. Unusable after."""
        inner, self._inner = self._inner, None
        _wit("give", _wit_session.give, name, _wit_session.Handle_Matcher(inner))

    def accept_tokens(self, token_ids: Sequence[int]) -> None:
        """Advance the match by ``token_ids``; a token the grammar forbids
        raises :class:`GrammarError`."""
        _wit("accept tokens", self._inner.accept_tokens, [int(t) for t in token_ids])

    def mask(self) -> list[int]:
        """The packed allowed-token bitmask for the next position (see
        :mod:`inferlet.mask`)."""
        return list(self._inner.mask())

    def is_terminated(self) -> bool:
        """Whether the output could end here, not whether it must."""
        return self._inner.is_terminated()

    def reset(self) -> None:
        self._inner.reset()

    def fork(self) -> "Matcher":
        """An independent copy at the current position (branching)."""
        return Matcher._wrap(self._inner.fork())

    def rollback(self, num_tokens: int) -> None:
        self._inner.rollback(num_tokens)

    def rollback_capacity(self) -> int:
        return self._inner.rollback_capacity()
