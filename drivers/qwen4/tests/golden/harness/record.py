"""Records what Qwen 4's own encoder makes of the scenarios.

    pip install tiktoken
    python3 harness/record.py          # reads the Hub, writes *.expected.json

The encoder is the release's `encoding_qwen4.py`, read at the revision below
and run as it is; the tokens are its segments' by the release's
`tiktoken.model`, as its `tokenization_qwen4.py` encodes a segment.
"""
import base64, hashlib, json, os, sys, types, urllib.request

import tiktoken

REPO = "Qwen/Qwen4-35B-A3B"
REVISION = "c93e56b88723044caa5fb44d752795e41f7a0cc8"
ENCODER = "65b904c1196040fce39387469b9c94a80d005a031eef441fdcdc282f2ee50ad7"
HERE = os.path.dirname(os.path.abspath(__file__))
GOLDEN = os.path.dirname(HERE)

# `tokenization_qwen4.py`'s `pat_str` and reserved range.
SPLIT = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)
RESERVED = 276


def fetched(name):
    url = f"https://huggingface.co/{REPO}/resolve/{REVISION}/{name}"
    request = urllib.request.Request(url, headers={"User-Agent": "chat-template-goldens"})
    return urllib.request.urlopen(request, timeout=300).read()


class Tokenizer:
    """`Qwen4Tokenizer`'s `tokenize_segment` and `decode`."""

    def __init__(self):
        ranks = {}
        for line in fetched("tiktoken.model").splitlines():
            if line:
                token, rank = line.split()
                ranks[base64.b64decode(token)] = int(rank)
        named = json.loads(fetched("tokenizer_config.json"))["added_tokens_decoder"]
        named = {int(id): token["content"] for id, token in named.items()}
        first = len(ranks)
        specials = {named.get(id, f"<|reserved_token_{id}|>"): id for id in range(first, first + RESERVED)}
        self.model = tiktoken.Encoding("qwen4", pat_str=SPLIT, mergeable_ranks=ranks, special_tokens=specials)

    def tokenize_segment(self, text, *, allow_special=False):
        if allow_special:
            return self.model.encode(text, allowed_special="all")
        return self.model.encode(text, disallowed_special=())

    def decode(self, ids, **_):
        return self.model.decode([ids] if isinstance(ids, int) else ids)


def release():
    source = fetched("encoding_qwen4.py")
    sha = hashlib.sha256(source).hexdigest()
    assert sha == ENCODER, f"encoding_qwen4.py is {sha}"
    module = types.ModuleType("encoding_qwen4")
    sys.modules["encoding_qwen4"] = module
    exec(compile(source, "encoding_qwen4.py", "exec"), module.__dict__)
    return module


def rendered(encoder, body):
    """A request's `reasoning_effort: none` is the encoder's `off`."""
    kwargs = dict(body.get("chat_template_kwargs", {}))
    effort = body.get("reasoning_effort")
    if effort:
        kwargs["reasoning_effort"] = "off" if effort == "none" else effort
    try:
        segments = encoder.encode(body["messages"], body.get("tools"), add_generation_prompt=True, **kwargs)
    except ValueError as why:
        return {"refused": str(why)}
    return {"text": "".join(s.text for s in segments), "tokens": encoder.to_tokens(segments)}


def write(name, rows):
    with open(f"{GOLDEN}/{name}", "w") as out:
        out.write("[\n" + ",\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n]\n")


def main():
    module, tokenizer = release(), Tokenizer()
    encoder = module.Qwen4ChatEncoder(tokenizer)
    scenarios = json.load(open(f"{GOLDEN}/render.scenario.json"))
    write("render.expected.json", [{"name": s["name"], **rendered(encoder, s["body"])} for s in scenarios])
    rows = []
    for s in json.load(open(f"{GOLDEN}/parse.scenario.json")):
        tokens = tokenizer.tokenize_segment(s["text"], allow_special=True)
        read = module.parse_assistant_response_ids(tokens, tokenizer)
        rows.append({"name": s["name"], "tokens": tokens, **read})
    write("parse.expected.json", rows)


if __name__ == "__main__":
    main()
