"""The generation cue of each DeepSeek release, as its own chat template
writes it: `cue.expected.json`, which `src/golden.rs` holds the driver to
under the `driver_args` the release's models state.

    uv run --with jinja2 python3 harness/cue.py

Each template is read from its release's `tokenizer_config.json` on the
Hugging Face Hub, at the revision named here. V3.2 and V4 ship no template
but an encoder in Python, which this downloads and runs.
"""

import json
import pathlib
import types
import urllib.request

from jinja2.sandbox import ImmutableSandboxedEnvironment

RELEASES = [
    ("DeepSeek-V3", "e815299b0bcbac849fa540c768ef21845365c9eb", {}),
    ("DeepSeek-R1-0528", "4236a6af538feda4548eca9ab308586007567f52", {}),
    ("DeepSeek-R1", "56d4cbbb4d29f4355bab4b9a39ccb717a14ad5ad", {'think_cue': 'open'}),
    ("DeepSeek-R1-Distill-Qwen-1.5B", "ad9f0ae0864d7fbcd1cd905e3c6c5b069cc8b562", {'think_cue': 'open'}),
    ("DeepSeek-V3.1", "c0781d039fb7a1ba2abc4add0bdc293e92d2b8db", {'think_cue': 'switch', 'think_default': False}),
    ("DeepSeek-V3.2-Exp", "194c67e12b1b0d6df0ef373ddcf215bc84027409", {'think_cue': 'switch', 'think_default': False}),
]

# (release, revision, encoder). The encoders have no mode of their own for a
# request that says neither; `think_default` is true.
ENCODED = [
    ("DeepSeek-V3.2", "a7e62ac04ecb2c0a54d736dc46601c5606cf10a6", "encoding/encoding_dsv32.py"),
    ("DeepSeek-V4-Flash", "60d8d70770c6776ff598c94bb586a859a38244f1", "encoding/encoding_dsv4.py"),
    ("DeepSeek-V4-Pro", "b5968e9190ef611bbf34a7229255be88a0e937c1", "encoding/encoding_dsv4.py"),
]


def fetch(release, revision, path):
    url = f"https://huggingface.co/deepseek-ai/{release}/resolve/{revision}/{path}"
    with urllib.request.urlopen(url, timeout=60) as reply:
        return reply.read().decode()


def case(release, name, messages, thinking, args, text):
    body = {"messages": messages}
    if thinking is not None:
        body["chat_template_kwargs"] = {"enable_thinking": thinking}
    return {
        "name": f"{release}, {name}, thinking {thinking}",
        "think_tokens": release != "DeepSeek-V3",
        "driver_args": args,
        "body": body,
        "text": text,
    }


def user(text):
    return {"role": "user", "content": text}


CHATS = {
    "one turn": [user("2+2?")],
    # Reasoning left in a past turn's text, as a client may send it back.
    "history": [
        {"role": "system", "content": "Be brief."},
        user("2+2?"),
        {"role": "assistant", "content": "<think>\nhm\n</think>\n\n4."},
        user("And 3+3?"),
    ],
}
# The same past turn, its reasoning beside its text: these templates read the
# text alone. (Over the others the driver folds the two, as compat did.)
BESIDE = [
    user("2+2?"),
    {"role": "assistant", "content": "4.", "reasoning_content": "hm"},
    user("And 3+3?"),
]


def main():
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    out = []
    for release, revision, args in RELEASES:
        config = json.loads(fetch(release, revision, "tokenizer_config.json"))
        template = env.from_string(config["chat_template"])
        switch = args.get("think_cue") == "switch"
        chats = dict(CHATS, **({"reasoning beside": BESIDE} if switch else {}))
        for name, messages in chats.items():
            for thinking in (None, True, False):
                # Unset is left to the template, whose default `think_default` states.
                said = {} if thinking is None else {"thinking": thinking}
                text = template.render(
                    messages=messages,
                    add_generation_prompt=True,
                    bos_token="<｜begin▁of▁sentence｜>",
                    eos_token="<｜end▁of▁sentence｜>",
                    **said,
                )
                out.append(case(release, name, messages, thinking, args, text))
    # Plain turns only. These encoders keep reasoning left in a past turn's
    # text, which the driver drops, so "history" is not among them.
    plain = {
        "one turn": CHATS["one turn"],
        "system": [{"role": "system", "content": "Be brief."}, user("2+2?")],
        "reasoning beside": BESIDE,
    }
    args = {"think_cue": "switch", "think_default": True, "tools": "none"}
    for release, revision, path in ENCODED:
        encoder = types.ModuleType("encoder")
        exec(fetch(release, revision, path), encoder.__dict__)
        for name, messages in plain.items():
            for thinking in (None, True, False):
                mode = "chat" if thinking is False else "thinking"
                text = encoder.encode_messages(json.loads(json.dumps(messages)), mode)
                out.append(case(release, name, messages, thinking, args, text))
    path = pathlib.Path(__file__).parent.parent / "cue.expected.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n")
    print(f"{len(out)} prompts to {path}")


main()
