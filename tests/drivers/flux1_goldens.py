#!/usr/bin/env python3
"""Records FLUX.1's prompt goldens from diffusers' FluxPipeline.

    uv run --with diffusers==0.43.0 --with transformers --with torch --with sentencepiece \\
        tests/drivers/flux1_goldens.py TOKENIZERS > drivers/latent/tests/golden/flux1.json

TOKENIZERS holds the tokenizers FLUX.1 ships, as its release lays them out:
  tokenizer/    CLIP-L's: openai/clip-vit-large-patch14's vocab.json and merges.txt
  tokenizer_2/  T5 v1.1's: google/t5-v1_1-xxl's, its spiece.model the one
                google-t5/t5-base converts to tokenizer.json (the same sha256)
FLUX.1 itself (dev and schnell) is gated.

Each prompt runs through the pipeline's own `_get_clip_prompt_embeds` and
`_get_t5_prompt_embeds`, its encoders stubs that keep the ids they were handed:
`clip` and `t5` are the prompt's ids uncut and unpadded, `clip_77`, `t5_256`
(schnell's) and `t5_512` (dev's) what each encoder was handed, and `clip_end`
the row CLIP-L's pooled output is read at.
"""

import json
import pathlib
import sys

import torch
from diffusers import FluxPipeline
from transformers import CLIPTokenizer, T5TokenizerFast

PROMPTS = [
    "A red fox in the snow",
    "  two lines,\n\n\"quoted\" — 雪の狐 🦊 1234 ",
    "A {} in {braces}",
    # Past CLIP's 77 and T5's 512: cut, each keeping its end of text.
    " ".join(f"a fox number {i} in snow, under a pale morning sky;" for i in range(60)),
]


class Encoder(torch.nn.Module):
    """A text encoder that keeps the ids it is handed."""

    dtype, device = torch.float32, torch.device("cpu")

    def __init__(self, eos):
        super().__init__()
        self.eos = eos

    def forward(self, input_ids, output_hidden_states=False, **_):
        self.seen = input_ids[0].tolist()
        rows = input_ids.float()[..., None]
        # CLIPTextModel's pooled row: its first end of text.
        end = int((input_ids[0] == self.eos).int().argmax())
        self.end = end
        return _Out(rows, rows[:, end])


class _Out(tuple):
    """An encoder's output: its rows first, its pooled row by name."""

    def __new__(cls, rows, pooled):
        out = super().__new__(cls, (rows,))
        out.pooler_output = pooled
        return out


def main(root):
    root = pathlib.Path(root)
    clip = CLIPTokenizer.from_pretrained(root / "tokenizer")
    t5 = T5TokenizerFast.from_pretrained(root / "tokenizer_2")
    device = torch.device("cpu")
    out = []
    for prompt in PROMPTS:
        clip_enc, t5_enc = Encoder(clip.eos_token_id), Encoder(t5.eos_token_id)
        pipe = object.__new__(FluxPipeline)
        for k, v in dict(
            tokenizer=clip, tokenizer_2=t5, text_encoder=clip_enc, text_encoder_2=t5_enc,
            tokenizer_max_length=clip.model_max_length,
        ).items():
            object.__setattr__(pipe, k, v)
        FluxPipeline._get_clip_prompt_embeds(pipe, prompt, device=device)
        case = {
            "prompt": prompt,
            "clip": clip(prompt).input_ids,
            "t5": t5(prompt).input_ids,
            "clip_77": clip_enc.seen,
            "clip_end": clip_enc.end,
        }
        for n in (256, 512):
            FluxPipeline._get_t5_prompt_embeds(pipe, prompt, max_sequence_length=n, device=device)
            case[f"t5_{n}"] = t5_enc.seen
        out.append(case)
    json.dump({"flux1": out}, sys.stdout, ensure_ascii=False)
    print()


if __name__ == "__main__":
    main(sys.argv[1])
