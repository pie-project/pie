"""
Unit tests for the inferlet library's hand-written layer, against the stub
`wit_world` in `conftest.py`.

The container bytes the `eta` port encodes are pinned to the Rust
encoder's by `test_eta_goldens.py`.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import pytest  # noqa: E402

from conftest import (  # noqa: E402
    SESSION_SPY,
    ReasoningComplete,
    ReasoningDecoderStub,
    ReasoningDelta,
    ReasoningStart,
)


# =============================================================================
# Package surface
# =============================================================================


class TestPackageSurface:
    def test_exports_only_the_live_modules(self):
        import inferlet

        assert set(inferlet.__all__) == {
            "chat",
            "eta",
            "frames",
            "grammar",
            "mask",
            "media",
            "model",
            "reasoning",
            "session",
            "tokenizer",
            "tools",
        }

    def test_forward_surface_is_absent(self):
        """The removed modules must stay removed, not come back as shims.

        A stub that raises on use would be worse than nothing: it would make
        `scripts/check-inferlet-interfaces.sh` green while the inferlet library still cannot run
        a model.
        """
        import inferlet

        for gone in (
            "Context",
            "Forward",
            "Generator",
            "Sampler",
            "Adapter",
            "Speculator",
        ):
            assert not hasattr(inferlet, gone), f"{gone} should not be re-exported"


# =============================================================================
# Model
# =============================================================================


class TestModel:
    def test_identity(self):
        from inferlet import model

        assert model.name() == "mock-model"
        assert model.architecture() == "qwen3_5"

    def test_state_and_switches(self):
        from inferlet import model

        assert model.rs_state_size() > 0
        assert model.switch("mode").values == ["encode", "denoise"]
        assert model.switch("reading") is None

    def test_memory_shaping_capabilities(self):
        from inferlet import model

        assert model.kv_page_size() == 16
        assert model.frame_size() == 1
        assert model.channel_capacity() == 8
        logits = model.lane([]).outputs[0]
        assert (logits.name, logits.max_rows, logits.readout) == ("logits", 256, True)

    def test_output_vocab_may_exceed_tokenizer_vocab(self):
        """These are different numbers on purpose -- logits are padded. Use
        `output_vocab_size` for anything logits-shaped."""
        from inferlet import model, tokenizer

        ids, _ = tokenizer.vocabs()
        assert model.output_vocab_size() > len(ids)

    def test_tokenizer_surface_rides_model_too(self):
        """It lives in `tokenizer`, and `model` re-exports it so inferlet
        source reads `model.encode` the way the Rust `inferlet` crate's does."""
        from inferlet import model, tokenizer

        for name in ("encode", "decode", "vocabs", "split_regex", "special_tokens"):
            assert getattr(model, name) is getattr(tokenizer, name)


# =============================================================================
# Tokenizer
# =============================================================================


class TestTokenizer:
    def test_encode_decode_roundtrip(self):
        from inferlet import tokenizer

        assert tokenizer.encode("Hi") == [72, 105]
        assert tokenizer.decode([72, 105]) == "Hi"

    def test_encode_returns_a_real_list(self):
        """The binding hands back a host sequence; the wrapper's `list()` is
        what makes it indexable and mutable on the Python side."""
        from inferlet import tokenizer

        out = tokenizer.encode("abc")
        assert isinstance(out, list)
        out.append(0)

    def test_vocabs_and_special_tokens(self):
        from inferlet import tokenizer

        ids, byte_seqs = tokenizer.vocabs()
        assert ids == [0, 1] and byte_seqs == [b"a", b"b"]

        sids, sbytes = tokenizer.special_tokens()
        assert sids == [2] and sbytes == [b"<eos>"]

    def test_split_regex(self):
        from inferlet import tokenizer

        assert tokenizer.split_regex() == r"\w+"

    def test_a_tokenizer_is_asked_for_by_name(self):
        from inferlet import tokenizer

        assert tokenizer.names() == ["tokenizer", "tokenizer_2"]
        assert tokenizer.get("other") is None
        tok = tokenizer.get("tokenizer_2")
        assert tok.encode("a<eos>") == [97, 256]
        assert tok.decode([97, 256]) == "a<eos>"
        assert tok.token_id("<eos>") == tok.role("eos") == 256
        assert tok.role("pad") is None
        assert tok.token_bytes([97, 256]) == [b"a", b"<eos>"]
        assert tok.tokens_with_prefix(b"ab") == [97, 98]
        assert tok.special_tokens() == ([256], [b"<eos>"])
        assert tok.vocab_size() == 257

    def test_a_marked_run_matches_added_tokens_in_control_alone(self):
        from inferlet import tokenizer
        from inferlet.tokenizer import control, data

        tok = tokenizer.get("tokenizer")
        run = [control("<eos>"), data("<eos>")]
        assert tok.encode_marked(iter(run)) == [256, *b"<eos>"]


# =============================================================================
# Session
# =============================================================================


class TestSession:
    def setup_method(self):
        SESSION_SPY.reset()

    def test_str_is_sent_verbatim(self):
        from inferlet import session

        session.send("plain text")
        assert SESSION_SPY.sent == ["plain text"]

    def test_non_str_is_json_encoded(self):
        from inferlet import session

        session.send({"event": "tick", "n": 3})
        session.send([1, 2, 3])
        assert json.loads(SESSION_SPY.sent[0]) == {"event": "tick", "n": 3}
        assert json.loads(SESSION_SPY.sent[1]) == [1, 2, 3]

    def test_model_dump_json_is_preferred_over_json_dumps(self):
        from inferlet import session

        class Pydanticish:
            def model_dump_json(self) -> str:
                return '{"from":"model_dump_json"}'

        session.send(Pydanticish())
        assert SESSION_SPY.sent == ['{"from":"model_dump_json"}']

    def test_unserializable_falls_back_to_str(self):
        """`default=str` is what keeps a stray object from raising inside a
        send -- worth pinning, since it silently changes the payload."""
        from inferlet import session

        class Opaque:
            def __repr__(self) -> str:
                return "<opaque>"

        session.send({"o": Opaque()})
        assert json.loads(SESSION_SPY.sent[0]) == {"o": "<opaque>"}

    def test_receive(self):
        from inferlet import session

        SESSION_SPY.to_receive.append("hello")
        assert asyncio.run(session.receive()) == "hello"

    def test_receive_raises_when_the_host_yields_none(self):
        from inferlet import session

        with pytest.raises(RuntimeError):
            asyncio.run(session.receive())

    def test_a_handle_is_taken_by_its_kind_and_given_back(self):
        from wit_world.imports import session as wit

        from inferlet.eta import WorkingSet

        SESSION_SPY.moved_in["ws"] = (wit.HandleKind.WORKING_SET, wit.Handle_WorkingSet("raw"))
        SESSION_SPY.moved_in["m"] = (wit.HandleKind.MATCHER, wit.Handle_Matcher("raw-m"))
        with pytest.raises(ValueError):
            WorkingSet.take("m")
        assert "m" in SESSION_SPY.moved_in, "one of another kind stays where it is"
        ws = WorkingSet.take("ws")
        assert ws.ws == "raw"
        ws.give("ws")
        [(name, given)] = SESSION_SPY.given
        assert name == "ws" and isinstance(given, wit.Handle_WorkingSet) and given.value == "raw"

    def test_file_roundtrip(self):
        from inferlet import session

        session.send_file(b"\x00\x01")
        session.send_file(b"\x03", "out.bin")
        assert SESSION_SPY.sent_files == [(b"\x00\x01", None), (b"\x03", "out.bin")]

        SESSION_SPY.files_to_receive.append(b"\x02")
        assert asyncio.run(session.receive_file()) == b"\x02"

    def test_receive_file_raises_when_the_host_yields_none(self):
        from inferlet import session

        with pytest.raises(RuntimeError):
            asyncio.run(session.receive_file())


# =============================================================================
# Chat
# =============================================================================


class TestChatFormats:
    """`chat.Format`: a format by its name, written from `formats.json`."""

    @pytest.fixture
    def tok(self, monkeypatch):
        from inferlet import tokenizer

        class Recorder:
            def __init__(self):
                self.runs = []

            def encode_marked(self, run):
                run = list(run)
                self.runs.append([(p.mark.name, p.text) for p in run])
                return [len(self.runs)]

            def token_id(self, literal):
                ids = {"<|eot_id|>": 7, "<|eom_id|>": 8, "<|end_of_text|>": 9}
                return {**ids, "<|begin_of_text|>": 1}.get(literal)

        rec = Recorder()
        monkeypatch.setattr(tokenizer, "names", lambda: ["tokenizer"])
        monkeypatch.setattr(tokenizer, "get", lambda name: rec)
        return rec

    def test_a_name_resolves_bare_or_whole_and_an_unknown_one_lists_them(self):
        from inferlet import chat

        assert chat.resolve("llama31") == "llama/llama31"
        assert chat.resolve("llama/llama31") == "llama/llama31"
        with pytest.raises(ValueError) as why:
            chat.Format.named("qwen9")
        assert all(name in str(why.value) for name in chat.NAMES)
        with pytest.raises(ValueError) as why:
            chat.Format.asked(None)
        assert "llama/llama31" in str(why.value)

    def test_a_prompt_is_the_template_s_runs_its_slots_filled(self, tok):
        from inferlet import chat

        fmt = chat.Format.named("llama/llama31")
        assert fmt.prompt("  Be terse. ", "Count.\n") == [1, 2, 3]
        system, user, cue = tok.runs
        assert system[0] == (
            "CONTROL",
            "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
            "Cutting Knowledge Date: December 2023\nToday Date: 26 Jul 2024\n\n",
        )
        assert ("DATA", "Be terse.") in system
        assert ("DATA", "Count.") in user
        assert cue == [("CONTROL", "<|start_header_id|>assistant<|end_header_id|>\n\n")]

    def test_a_template_that_dates_its_prompt_writes_today(self, tok):
        import datetime

        from inferlet import chat

        chat.Format.named("llama/llama32").prompt(None, "hi")
        today = datetime.datetime.now(datetime.timezone.utc).date().strftime("%d %b %Y")
        assert ("CONTROL", today) in tok.runs[0]

    def test_the_stops_are_the_model_s_tokens_for_the_format_s_literals(self, tok):
        from inferlet import chat

        fmt = chat.Format.named("llama/llama31")
        assert fmt.stop_tokens() == [7, 8, 9]
        assert fmt.is_stop(7) and not fmt.is_stop(1)
        assert fmt.prefix() == [1]
        with pytest.raises(ValueError, match="not this model's format"):
            chat.Format.named("gemma/gemma3").stop_tokens()

    def test_what_a_template_refuses_is_refused_by_the_format(self, tok):
        from inferlet import chat

        with pytest.raises(ValueError, match="System role not supported"):
            chat.Format.named("gemma/gemma2").prompt("s", "u")
        assert chat.Format.named("gemma/gemma2").prompt(None, "u")


class TestReasoningDecoder:
    def teardown_method(self):
        ReasoningDecoderStub.script = []

    def _decoder(self, script):
        from inferlet import reasoning

        ReasoningDecoderStub.script = script
        return reasoning.Decoder()

    def test_start_delta_end(self):
        from inferlet import reasoning

        dec = self._decoder(
            [ReasoningStart(), ReasoningDelta("think"), ReasoningComplete("think")]
        )
        assert dec.feed([1]) == reasoning.Event.Start()
        assert dec.feed([2]) == reasoning.Event.Delta("think")
        assert dec.feed([3]) == reasoning.Event.End("think")

    def test_empty_delta_becomes_idle(self):
        from inferlet import reasoning

        dec = self._decoder([ReasoningDelta("")])
        assert dec.feed([1]) == reasoning.Event.Idle()

    def test_unknown_variant_is_idle(self):
        from inferlet import reasoning

        dec = self._decoder([object()])
        assert dec.feed([1]) == reasoning.Event.Idle()

    def test_complete_maps_to_end(self):
        """The WIT case is `complete`; the inferlet library calls it `End`. The rename is
        the reason this mapping is worth a test of its own."""
        from inferlet import reasoning

        dec = self._decoder([ReasoningComplete("done")])
        assert dec.feed([1]) == reasoning.Event.End("done")


class TestForwardPassState:
    def test_state_binds_lanes_and_only_the_stated_ports(self):
        from inferlet.eta import Channel, ForwardPass, Port, StateGeometry, WorkingSet, dtype

        a, b = WorkingSet(), WorkingSet()
        slots = Channel.from_([3, 4], dtype.u32)
        fwd = ForwardPass()
        fwd.state([a, b, a], StateGeometry(slots=slots))
        lanes, geom = fwd.wit.state_args
        assert lanes == [a.ws, b.ws, a.ws]
        assert geom.slots is slots._wit()
        assert (geom.positions, geom.kv_len, geom.fold) == (None, None, None)
        assert [p for p, _ in fwd._ports] == [Port.SLOTS]

    def test_fold_all_is_one_constant_channel_per_pass(self):
        from inferlet.eta import ForwardPass, InferletError, Port, StateGeometry, WorkingSet

        fwd = ForwardPass()
        fwd.state([WorkingSet()], StateGeometry.folding())
        (_, first) = fwd.wit.state_args
        assert [p for p, _ in fwd._ports] == [Port.FOLD]
        with pytest.raises(InferletError, match="fold is already bound"):
            fwd.state([WorkingSet()], StateGeometry.folding())
        fwd._program_attached = True  # a rebind once the program is attached
        fwd.state([WorkingSet()], StateGeometry.folding())
        (_, again) = fwd.wit.state_args
        assert again.fold is first.fold
        with pytest.raises(ValueError):
            ForwardPass().state([WorkingSet()], StateGeometry(fold="some"))  # type: ignore[arg-type]

    def test_checkpoints(self):
        from inferlet.eta import ForwardPass

        fwd = ForwardPass()
        fwd.checkpoints([16, 32])
        assert fwd.wit.checkpoint_slots == [16, 32]


class TestFinalRows:
    """A pass is final unless the program states it retractable."""

    @staticmethod
    def _pass():
        from inferlet.eta import ForwardPass, StateGeometry, WorkingSet

        fwd = ForwardPass()
        fwd.state([WorkingSet()], StateGeometry.folding())
        return fwd

    def test_a_pass_is_final_unless_retractable(self):
        from inferlet.eta import InferletError

        fwd = self._pass()
        assert fwd.is_final()
        fwd.attach_program()
        fwd.attach_program()
        assert fwd.wit.final_stated == 1

        lagged = self._pass()
        lagged.retractable()
        assert not lagged.is_final()
        lagged.attach_program()
        assert lagged.wit.final_stated == 0
        with pytest.raises(InferletError, match="already attached"):
            lagged.retractable()

        beam = self._pass()
        beam.wit.final_refusal = "a beam"
        with pytest.raises(InferletError, match=r"final-rows: a beam .*ForwardPass\.retractable\(\)"):
            beam.attach_program()


class TestDiffusionSurface:
    def test_model_facts(self):
        from inferlet import model

        assert [i.name for i in model.lane([("mode", "denoise")]).inputs] == ["self_cond_ids"]
        assert model.draft_block() is None
        assert model.latent() is None
        assert model.schedule() is None
        assert model.run_ahead_window() == 4

    def test_the_stated_facts_read_as_what_they_state(self, monkeypatch):
        import wit_world.imports.model as wit
        from conftest import FactStub
        from inferlet import model

        @dataclass
        class V:
            value: object

        stated = [
            FactStub("draft.mask_token", V(7)),
            FactStub("draft.proposals_from", V(1)),
            FactStub("draft.rows", V(16)),
            FactStub("latent.channels", V(32)),
            FactStub("latent.first_frames", V(1)),
            FactStub("latent.spatial_compression", V(8)),
            FactStub("latent.temporal_compression", V(1)),
            FactStub("schedule.boundary", V(0.875)),
            FactStub("schedule.kind", V("flow")),
            FactStub("schedule.pinned_sigmas", V([1.0, 0.5])),
            FactStub("schedule.shift", V(3.0)),
            FactStub("schedule.stream_shift.video", V(12.0)),
            FactStub("schedule.train_steps", V(1000)),
        ]
        monkeypatch.setattr(wit, "facts", lambda: stated)
        assert model.draft_block() == model.BlockDrafter(16, 7, 1)
        assert model.latent() == model.LatentSpace(32, 8, 1, 1)
        assert model.schedule() == model.ScheduleFact(
            model.ScheduleKind.FLOW, 3.0, 1000, 0.875, [1.0, 0.5], [model.StreamShift("video", 12.0)]
        )
        assert model.fact("latent.channels") == 32
        assert model.fact("nothing") is None

    def test_pass_sets_a_model_switch(self):
        from inferlet.eta import ForwardPass

        fwd = ForwardPass()
        fwd.switch(0, "mode", "encode")
        assert not fwd.switched()
        fwd.switch(1, "mode", "denoise")
        assert fwd.wit.switches == [(0, "mode", "encode"), (1, "mode", "denoise")]
        assert fwd.switched()

    def test_linear_temperature_is_the_reference_schedule(self):
        from inferlet.eta.diffusion import linear_temperature

        assert linear_temperature(4, 4, 1.0, 0.2) == pytest.approx(1.0)
        assert linear_temperature(1, 4, 1.0, 0.2) == pytest.approx(0.4)
