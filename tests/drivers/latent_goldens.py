#!/usr/bin/env python3
"""Records the latent driver's prompt goldens from the releases' own pipelines.

    uv run --with diffusers==0.43.0 --with transformers --with torch --with torchvision \\
        tests/drivers/latent_goldens.py RELEASES > drivers/latent/tests/golden/prompts.json

RELEASES holds each release's tokenizer (or processor) folder, by name:
  klein   black-forest-labs/FLUX.2-klein-4B  tokenizer/ (9B ships the same)
  dev     mistralai/Mistral-Small-3.1-24B-Instruct-2503's tokenizer.json, the
          file black-forest-labs/FLUX.2-dev (gated) ships by its sha256, with
          unsloth's chat_template.jinja of it, the one FLUX.2-dev ships by its
          git blob
  zimage  Tongyi-MAI/Z-Image-Turbo  tokenizer/
  qwen21  Qwen/Qwen-Image-2.1  processor/
  pimage  PrunaAI/P-Image-OSS  tokenizer/
Krea-2's is gated: its encoder is Qwen3-VL's, which spells as qwen21 does.

Each pipeline's prompt encoding runs as diffusers ships it, its text encoder a
stub whose every hidden row is the token it stands at: `tokens` is what the
encoder was handed and `drop` how many leading rows the pipeline cut. FLUX.2
pads a prompt to 512 tokens its transformer attends; the pads are left out.
"""

import json
import pathlib
import sys
import types

import torch
from diffusers import Flux2KleinPipeline, Flux2Pipeline, Krea2Pipeline, QwenImage21Pipeline, ZImagePipeline
from diffusers.modular_pipelines.p_h3_image import encoders as p_image
from transformers import AutoTokenizer

PROMPTS = [
    "A red fox in the snow",
    "  two lines,\n\n\"quoted\" — 雪の狐 🦊 1234 ",
    "A {} in {braces}",
]


class Encoder(torch.nn.Module):
    """A text encoder whose hidden rows are its tokens."""

    dtype, device = torch.float32, torch.device("cpu")

    def __init__(self):
        super().__init__()
        norm = types.SimpleNamespace(
            register_forward_hook=lambda f: types.SimpleNamespace(remove=lambda: None)
        )
        self.model = types.SimpleNamespace(norm=norm)

    def forward(self, input_ids, attention_mask=None, **_):
        mask = torch.ones_like(input_ids) if attention_mask is None else attention_mask
        self.seen = input_ids[0][mask[0].bool()].tolist()
        rows = (input_ids * mask).float()[..., None]
        return types.SimpleNamespace(hidden_states=[rows] * 64)


def bare(cls, **fields):
    """A pipeline with no weights: `fields` and its class's own methods."""
    pipe = object.__new__(cls)
    for k, v in fields.items():
        object.__setattr__(pipe, k, v)
    return pipe


def constants(cls, **fields):
    """`bare`, with the templates `cls.__init__` states."""
    pipe = bare(cls, **fields)
    pipe.register_modules = lambda **kw: None
    pipe.register_to_config = lambda **kw: None
    cls.__init__(pipe, **fields)
    return pipe


def kept(rows):
    return [int(t) for t in rows.reshape(rows.shape[0], -1)[:, 0].tolist()]


def record(enc, tokenizer, rows):
    """The tokens handed over and how many of their rows were cut."""
    seen = enc.seen
    rows = [r for r in rows]
    while len(rows) > len(seen) or (rows and rows[-1] == 0 and seen[-1] != 0):
        rows.pop()
    drop = len(seen) - len(rows)
    assert seen[drop:] == rows, (seen, rows)
    return {"text": tokenizer.decode(seen), "tokens": seen, "drop": drop}


def main(root):
    root = pathlib.Path(root)
    tok = lambda name: AutoTokenizer.from_pretrained(root / name)
    device = torch.device("cpu")
    out = {}

    def klein(p):
        enc, t = Encoder(), tok("klein")
        return record(enc, t, kept(Flux2KleinPipeline._get_qwen3_prompt_embeds(enc, t, p, device=device)[0]))

    def dev(p):
        enc, t = Encoder(), tok("dev")
        t.pad_token = t.pad_token or "<pad>"
        t.padding_side = "right"
        return record(enc, t, kept(Flux2Pipeline._get_mistral_3_small_prompt_embeds(enc, t, p, device=device)[0]))

    def zimage(p):
        enc, t = Encoder(), tok("zimage")
        pipe = bare(ZImagePipeline, text_encoder=enc, tokenizer=t)
        return record(enc, t, kept(ZImagePipeline._encode_prompt(pipe, p, device=device)[0]))

    def qwen21(p):
        enc, t = Encoder(), tok("qwen21")

        class Processor:
            tokenizer = t
            __call__ = lambda self, text, **kw: t(text, **kw)
            apply_chat_template = lambda self, m, **kw: [t.apply_chat_template(m, **kw)]

        pipe = constants(QwenImage21Pipeline, scheduler=None, vae=None, text_encoder=enc, processor=Processor(), transformer=None)
        return record(enc, t, kept(pipe._get_qwen_prompt_embeds(p, device=device)[0][0]))

    def krea2(p):
        enc, t = Encoder(), tok("qwen21")
        pipe = constants(Krea2Pipeline, scheduler=None, vae=None, text_encoder=enc, tokenizer=t, transformer=None)
        rows, mask = pipe.get_text_hidden_states(p, device=device)
        return record(enc, t, kept(rows[0][mask[0]]))

    def pimage(p):
        enc, t = Encoder(), tok("pimage")
        step = next(
            c for c in vars(p_image).values()
            if isinstance(c, type) and "verbatim, with no chat template" in str(getattr(c, "description", "") and c().description)
        )()
        state = types.SimpleNamespace(prompt=p)
        step.get_block_state, step.set_block_state = lambda s: state, lambda s, b: None
        parts = types.SimpleNamespace(
            tokenizer=t, text_encoder=enc, text_connector=lambda hidden: hidden[0], text_tag=0,
            processor=types.SimpleNamespace(create_mm_token_type_ids=lambda ids: [[0] * len(i) for i in ids]),
            _execution_device=device, transformer=types.SimpleNamespace(dtype=torch.float32),
        )
        step(parts, None)
        return record(enc, t, kept(state.prompt_embeds[0]))

    for name, run in [
        ("flux2-klein", klein), ("flux2-dev", dev), ("z-image", zimage),
        ("qwen-image-2.1", qwen21), ("krea-2", krea2), ("p-image", pimage),
    ]:
        out[name] = [{"prompt": p, **run(p)} for p in PROMPTS]
    json.dump(out, sys.stdout, ensure_ascii=False, indent=1)
    print()


if __name__ == "__main__":
    main(sys.argv[1])
