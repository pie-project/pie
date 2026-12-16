"""Records what each release's own chat template writes for the scenarios.

    pip install jinja2
    python3 harness/releases.py          # reads the Hub, writes release.expected.json, picture.expected.json

The template is read from the release's public repository and rendered as
transformers renders it. A template several releases ship word for word is
recorded once, under every repository that ships it.
"""
import hashlib, json, os, urllib.error, urllib.request

from jinja2.ext import loopcontrols
from jinja2.nodes import CallBlock
from jinja2.ext import Extension
from jinja2.sandbox import ImmutableSandboxedEnvironment

HERE = os.path.dirname(os.path.abspath(__file__))
GOLDEN = os.path.dirname(HERE)

SYSTEM = "You are Qwen, created by Alibaba Cloud. You are a helpful assistant."
CODING = "You are Qwen, a helpful AI assistant that can interact with a computer to solve tasks."
QWEN3 = {"preserve_thinking": False, "tools": "json", "reasoning_effort": False, "think_cue": False, "trims": False}
QWEN3_2507 = {"thinks": False, "tools": "json", "reasoning_effort": False, "trims": False}
QWEN25 = dict(QWEN3_2507, default_system=SYSTEM, default_tools_system=SYSTEM)
CODER = dict(QWEN3_2507, tools="coder", default_tools_system=CODING)
QWEN3_VL = dict(QWEN3_2507, later_systems=False)
QWEN25_VL = dict(QWEN3_2507, tools="none", default_system="You are a helpful assistant.")
QWEN38 = {"preserve_thinking": True, "tools": "xml", "reasoning_effort": True, "think_cue": True}
VL3 = ("2B-Instruct", "4B-Instruct", "8B-Instruct", "30B-A3B-Instruct")
VL25 = ("3B", "7B", "32B", "72B")
RELEASES = [
    ("qwen25", QWEN25, ["Qwen/Qwen2.5-%s-Instruct" % s for s in ("0.5B", "1.5B", "3B", "7B", "14B", "32B", "72B")]),
    ("qwen3", QWEN3, ["Qwen/Qwen3-" + s for s in ("0.6B", "1.7B", "4B", "8B", "14B", "32B", "30B-A3B", "235B-A22B")]),
    ("qwen3_2507", QWEN3_2507, ["Qwen/Qwen3-%s-Instruct-2507" % s for s in ("4B", "30B-A3B", "235B-A22B")]),
    ("qwen3_vl", QWEN3_VL, ["Qwen/Qwen3-VL-" + s for s in VL3]),
    ("qwen25_vl", QWEN25_VL, ["Qwen/Qwen2.5-VL-%s-Instruct" % s for s in VL25]),
    ("qwen3_coder", CODER, ["Qwen/Qwen3-Coder-%s-Instruct" % s for s in ("30B-A3B", "480B-A35B")]),
    ("qwen38_flash_next", QWEN38, ["Qwen/Qwen3.8-Flash-Next"]),
    ("bonsai_2p5", QWEN38, ["prism-ml/Ternary-Bonsai-2.5-27B-mlx-2bit"]),
]

# The releases that read pictures, over `picture.scenario.json`.
PICTURES = [
    ("qwen35", {}, ["Qwen/Qwen3.5-9B", "Qwen/Qwen3.5-27B"]),
    ("qwen3_vl", QWEN3_VL, ["Qwen/Qwen3-VL-" + s for s in VL3]),
    ("qwen25_vl", QWEN25_VL, ["Qwen/Qwen2.5-VL-%s-Instruct" % s for s in VL25]),
]


class Generation(Extension):
    """transformers' `{% generation %}`: its body as it is."""

    tags = {"generation"}

    def parse(self, parser):
        line = next(parser.stream).lineno
        body = parser.parse_statements(["name:endgeneration"], drop_needle=True)
        return CallBlock(self.call_method("_body"), [], [], body).set_lineno(line)

    def _body(self, caller):
        return caller()


class Refused(Exception):
    pass


def refuse(why):
    raise Refused(why)


def compiled(text):
    env = ImmutableSandboxedEnvironment(
        trim_blocks=True, lstrip_blocks=True, extensions=[Generation, loopcontrols]
    )
    env.filters["tojson"] = lambda x, **kw: json.dumps(x, ensure_ascii=False, **kw)
    env.globals["raise_exception"] = refuse
    return env.from_string(text)


def fetched(repo, name):
    url = f"https://huggingface.co/{repo}/resolve/main/{name}"
    try:
        return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "chat-template-goldens"}), timeout=60).read().decode()
    except urllib.error.HTTPError as e:
        if e.code != 404:
            raise
        return None


def template_of(repo):
    """The release's template and the file holding it."""
    for name in ("chat_template.jinja", "tokenizer-compat/chat_template.jinja"):
        text = fetched(repo, name)
        if text:
            return name, text
    return "tokenizer_config.json", json.loads(fetched(repo, "tokenizer_config.json"))["chat_template"]


def rendered(template, body):
    """The request as vLLM hands it to the template: a call's arguments a
    table, `reasoning_effort: none` thinking switched off."""
    messages = json.loads(json.dumps(body["messages"]))
    for m in messages:
        for call in m.get("tool_calls", []):
            call["function"]["arguments"] = json.loads(call["function"]["arguments"])
    kwargs = dict(body.get("chat_template_kwargs", {}))
    effort = body.get("reasoning_effort")
    if effort == "none":
        kwargs["enable_thinking"] = False
    elif effort:
        kwargs["reasoning_effort"] = effort
    if "tools" in body:
        kwargs["tools"] = body["tools"]
    try:
        return {"text": template.render(messages=messages, add_generation_prompt=True, **kwargs)}
    except Refused as why:
        return {"refused": str(why)}


def record(releases, kinds, expected):
    scenarios = [s for kind in kinds for s in json.load(open(f"{GOLDEN}/{kind}.scenario.json"))]
    rows = []
    for release, args, repos in releases:
        read = {repo: template_of(repo) for repo in repos}
        texts = {text for _, text in read.values()}
        assert len(texts) == 1, f"{release}: its repositories ship {len(texts)} templates"
        name, text = read[repos[0]]
        sha = hashlib.sha256(text.encode()).hexdigest()
        template = compiled(text)
        for s in scenarios:
            rows.append({"release": release, "driver_args": args, "name": s["name"], **rendered(template, s["body"])})
        print(release, name, sha, " ".join(repos))
    with open(f"{GOLDEN}/{expected}.expected.json", "w") as out:
        out.write("[\n" + ",\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n]\n")


def main():
    record(RELEASES, ["render", "release"], "release")
    record(PICTURES, ["picture"], "picture")


if __name__ == "__main__":
    main()
