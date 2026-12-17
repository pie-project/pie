"""The grammar / mask / media wrappers, against the conftest stubs."""

from __future__ import annotations

import pytest

from inferlet import grammar, mask, media


class TestMask:
    def test_bit_allowed_indexes_word_and_bit(self):
        m = [0b101]
        assert mask.bit_allowed(m, 0) and not mask.bit_allowed(m, 1) and mask.bit_allowed(m, 2)
        m2 = [0, 0b10]
        assert mask.bit_allowed(m2, 33) and not mask.bit_allowed(m2, 32)

    def test_refuses_tokens_past_the_mask(self):
        m = mask.pack_allowed(151_669, [7, 151_668])
        assert len(m) == 4740
        assert mask.bit_allowed(m, 7) and mask.bit_allowed(m, 151_668)
        for j in (151_680, 151_935, 1 << 40):
            assert not mask.bit_allowed(m, j)

    def test_pack_unpack_round_trip(self):
        m = mask.pack_allowed(40, [0, 2, 33, 99])
        assert len(m) == 2
        bools = mask.unpack_mask(m, 40)
        assert [i for i, b in enumerate(bools) if b] == [0, 2, 33]
        assert mask.unpack_mask([], 5) == [True] * 5
        assert mask.all_allowed(33) == [0xFFFF_FFFF, 0xFFFF_FFFF]

    def test_apply_mask_argmax(self):
        assert mask.apply_mask_argmax([0.1, 9.0, 3.0], [0b101]) == 2
        assert mask.apply_mask_argmax([0.1, 9.0, 3.0], [0]) == 0


class TestGrammar:
    def test_matcher_walks_and_terminates(self):
        g = grammar.Grammar.from_json_schema('{"type": "object"}')
        assert str(g) == '{"type": "object"}'
        m = grammar.Matcher(g, (7, 9))
        assert m._inner.stop_tokens == [7, 9]
        assert m.mask() == [0b101]
        m.accept_tokens([1, 2])
        assert not m.is_terminated()
        f = m.fork()
        f.accept_tokens([3])
        assert f.is_terminated() and not m.is_terminated()
        m.rollback(1)
        assert m.rollback_capacity() == 1

    def test_errors_are_grammar_errors(self):
        with pytest.raises(grammar.GrammarError, match="not a schema"):
            grammar.Grammar.from_json_schema("bad")
        m = grammar.Matcher(grammar.Grammar.json(), [])
        with pytest.raises(grammar.GrammarError, match="999"):
            m.accept_tokens([999])


class TestMedia:
    def test_image(self):
        img = media.Image.from_frames(_Still())
        assert img.token_count() == 3
        assert img.grid() == media.MergedGrid(1, 2, 3)
        assert img.digest() == b"\x01\x02"
        with pytest.raises(media.MediaError):
            media.Image.from_frames(_Still(None))

    def test_audio_is_decoded_from_a_blob(self):
        assert media.Audio.decode(b"wav").token_count() == 3
        with pytest.raises(media.MediaError):
            media.Audio.decode(b"")

    def test_forward_pass_media_wraps_handles(self):
        from inferlet.eta import ForwardPass

        img = media.Image.from_frames(_Still())
        aud = media.Audio.decode(b"wav")
        fwd = ForwardPass()
        fwd.media(0, [(2, img), (9, aud)])
        # The stub lowers `MediaSpan_*` to `(tag, resource)` and `MediaAt` to
        # `(offset, span)`: the pass must hand over the WIT resource, not the
        # inferlet library wrapper, at the run's offset.
        assert fwd.wit.spans == (0, [(2, ("image", img.handle)), (9, ("audio", aud.handle))])
        with pytest.raises(TypeError):
            fwd.media(0, [(0, b"raw")])


class _Still:
    """A frames handle as `media.Image.from_frames` reads it."""

    def __init__(self, handle: object = "still") -> None:
        self.handle = handle
