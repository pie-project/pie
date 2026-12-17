"""A driver's replies against the built-in compat inferlets', byte for byte.

Sends a fixed set of requests (OpenAI chat, completions and responses,
Anthropic, Gemini; seeded, greedy, streamed, with tools, history, grammars
and logprobs) to a server and records every reply, normalized only where a
reply must differ between two processes: the short id the reply's ids are
built on, and the arrival time. Two recordings diff to nothing when the
driver answers as compat does. See README.md.

    python3 compare.py record BASE_URL OUT.jsonl
    python3 compare.py gate COMPAT1.jsonl COMPAT2.jsonl [COMPAT3.jsonl ...] DRIVER.jsonl
    python3 compare.py diff A.jsonl B.jsonl         # any two recordings
    python3 compare.py bench BASE_URL OUT.json     # greedy tokens a second
"""
from __future__ import annotations

import json
import re
import sys
import time
import urllib.error
import urllib.request

def png(width: int = 32, height: int = 32) -> str:
    """A small PNG, red on the left half and blue on the right, base64."""
    import base64
    import struct
    import zlib

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    rows = b"".join(
        b"\0" + b"".join(b"\xd0\x20\x20" if x < width // 2 else b"\x20\x40\xd0" for x in range(width))
        for _ in range(height)
    )
    raw = (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(rows))
        + chunk(b"IEND", b"")
    )
    return base64.b64encode(raw).decode()


PNG = png()
ASK = "What two colors are in this picture?"
OPENAI_IMAGE = [{"type": "image_url", "image_url": {"url": f"data:image/png;base64,{PNG}"}}, {"type": "text", "text": ASK}]

WEATHER = {"type": "function", "function": {"name": "get_weather", "description": "Weather for a city",
           "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}, "required": ["city"]}}}
SYS = {"role": "system", "content": "You are terse."}
HIST = [
    SYS,
    {"role": "user", "content": "What is the weather in Paris?"},
    {"role": "assistant", "content": "", "reasoning_content": "Need the tool.",
     "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\": \"Paris\", \"days\": 2}"}}]},
    {"role": "tool", "tool_call_id": "c1", "content": " 21C, sunny "},
    {"role": "tool", "tool_call_id": "c1", "content": "tomorrow rain"},
]
CASES = [
    ("chat_plain", "/v1/chat/completions", {"messages": [{"role": "user", "content": "Say hi."}], "max_tokens": 24, "seed": 7, "temperature": 0.8, "return_token_ids": True}),
    ("chat_greedy", "/v1/chat/completions", {"messages": [SYS, {"role": "user", "content": "Count to five."}], "max_tokens": 40, "temperature": 0, "return_token_ids": True}),
    ("chat_nothink", "/v1/chat/completions", {"messages": [{"role": "user", "content": "Name a color."}], "max_tokens": 16, "seed": 3, "temperature": 0.7, "chat_template_kwargs": {"enable_thinking": False}, "return_token_ids": True}),
    ("chat_tools_history", "/v1/chat/completions", {"messages": HIST, "tools": [WEATHER], "max_tokens": 48, "seed": 11, "temperature": 0.6, "return_token_ids": True}),
    ("chat_system_twice", "/v1/chat/completions", {"messages": [SYS, {"role": "system", "content": "Answer in French."}, {"role": "user", "content": "Hello"}, {"role": "assistant", "content": "<think>\nhm\n</think>\n\nBonjour"}, {"role": "user", "content": "Again"}], "max_tokens": 20, "seed": 5, "temperature": 0.9, "return_token_ids": True}),
    ("chat_stream", "/v1/chat/completions", {"messages": [{"role": "user", "content": "Say hi."}], "max_tokens": 24, "seed": 7, "temperature": 0.8, "stream": True, "stream_options": {"include_usage": True}, "return_token_ids": True}),
    ("chat_stream_tools", "/v1/chat/completions", {"messages": [{"role": "user", "content": "Weather in Oslo for 3 days?"}], "tools": [WEATHER], "max_tokens": 160, "seed": 2, "temperature": 0.5, "stream": True}),
    ("chat_forced_tool", "/v1/chat/completions", {"messages": [{"role": "user", "content": "Weather in Rome?"}], "tools": [WEATHER], "tool_choice": "required", "max_tokens": 80, "seed": 4, "temperature": 0.5, "chat_template_kwargs": {"enable_thinking": False}}),
    ("chat_structural_tag", "/v1/chat/completions", {"messages": [{"role": "user", "content": "Call get_weather for Paris, writing <function=get_weather>{...}</function>."}],
        "response_format": {"type": "structural_tag", "structures": [{"begin": "<function=get_weather>", "schema": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}, "end": "</function>"}], "triggers": ["<function="]},
        "max_tokens": 80, "seed": 8, "temperature": 0.6, "chat_template_kwargs": {"enable_thinking": False}}),
    # Long generations; greedy and `speculative: true` ones are drafted where the
    # deployment has a block drafter (DFlash, DSpark) and the server is idle.
    ("long_greedy", "/v1/chat/completions", {"messages": [{"role": "user", "content": "Explain how a refrigerator works."}], "max_tokens": 300, "temperature": 0, "return_token_ids": True}),
    ("long_greedy_stream", "/v1/chat/completions", {"messages": [{"role": "user", "content": "Write a haiku about rain."}], "max_tokens": 200, "temperature": 0, "stream": True,
        "chat_template_kwargs": {"enable_thinking": False}}),
    ("long_speculative_sampled", "/v1/chat/completions", {"messages": [{"role": "user", "content": "Tell me a fact about owls."}], "max_tokens": 200, "temperature": 0.7, "seed": 23, "speculative": True, "return_token_ids": True}),
    # Pictures (the deployment's vision part): each API's way of sending one.
    ("image_chat", "/v1/chat/completions", {"messages": [{"role": "user", "content": OPENAI_IMAGE}], "max_tokens": 40, "temperature": 0,
        "chat_template_kwargs": {"enable_thinking": False}, "return_token_ids": True}),
    ("image_chat_stream", "/v1/chat/completions", {"messages": [{"role": "user", "content": OPENAI_IMAGE}], "max_tokens": 40, "seed": 29,
        "temperature": 0.7, "stream": True, "chat_template_kwargs": {"enable_thinking": False}}),
    ("image_anth", "/v1/messages", {"model": "default", "max_tokens": 40, "temperature": 0, "messages": [{"role": "user", "content": [
        {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": PNG}}, {"type": "text", "text": ASK}]}]}),
    ("image_gemini", "/v1beta/models/default:generateContent", {"contents": [{"role": "user", "parts": [
        {"inlineData": {"mimeType": "image/png", "data": PNG}}, {"text": ASK}]}], "generationConfig": {"maxOutputTokens": 40, "temperature": 0}}),
    ("chat_json", "/v1/chat/completions", {"messages": [{"role": "user", "content": "A JSON object with a name."}], "response_format": {"type": "json_object"}, "max_tokens": 40, "seed": 9, "temperature": 0.7, "chat_template_kwargs": {"enable_thinking": False}}),
    ("chat_n2", "/v1/chat/completions", {"messages": [{"role": "user", "content": "One word."}], "n": 2, "max_tokens": 12, "seed": 13, "temperature": 1.0, "return_token_ids": True}),
    ("chat_logprobs", "/v1/chat/completions", {"messages": [{"role": "user", "content": "Hi"}], "max_tokens": 6, "seed": 1, "temperature": 0.8, "logprobs": True, "top_logprobs": 2}),
    ("chat_penalized", "/v1/chat/completions", {"messages": [{"role": "user", "content": "List fruits."}], "max_tokens": 30, "seed": 21, "temperature": 0.8, "presence_penalty": 0.5, "frequency_penalty": 0.3, "top_k": 20, "top_p": 0.9}),
    ("chat_stop", "/v1/chat/completions", {"messages": [{"role": "user", "content": "Count from 1 to 9 separated by commas."}], "max_tokens": 200, "temperature": 0, "stop": ["5"], "chat_template_kwargs": {"enable_thinking": False}}),
    ("cmpl_raw", "/v1/completions", {"prompt": "The capital of France is", "max_tokens": 12, "seed": 17, "temperature": 0.8, "return_token_ids": True}),
    ("cmpl_echo_stream", "/v1/completions", {"prompt": "Once upon a time", "max_tokens": 10, "seed": 19, "temperature": 0.8, "echo": True, "stream": True, "logprobs": 1}),
    ("cmpl_ids", "/v1/completions", {"prompt": [[760, 6511, 314, 9338, 369]], "max_tokens": 8, "temperature": 0, "return_token_ids": True}),
    ("resp_stream", "/v1/responses", {"input": "Say hi.", "max_output_tokens": 30, "temperature": 0, "stream": True}),
    ("anth", "/v1/messages", {"model": "default", "max_tokens": 40, "messages": [{"role": "user", "content": "Say hi."}], "system": "Be brief.", "temperature": 0.8, "top_k": 30}),
    ("anth_stream_tools", "/v1/messages", {"model": "default", "max_tokens": 120, "stream": True, "messages": [{"role": "user", "content": "Weather in Oslo?"}],
        "tools": [{"name": "get_weather", "description": "Weather", "input_schema": WEATHER["function"]["parameters"]}], "temperature": 0}),
    ("gemini", "/v1beta/models/default:generateContent", {"contents": [{"role": "user", "parts": [{"text": "Say hi."}]}], "generationConfig": {"maxOutputTokens": 30, "temperature": 0.8, "seed": 5}}),
    ("gemini_sse", "/v1beta/models/default:streamGenerateContent?alt=sse", {"contents": [{"role": "user", "parts": [{"text": "Say hi."}]}], "generationConfig": {"maxOutputTokens": 30, "temperature": 0, "thinkingConfig": {"includeThoughts": True}}}),
]


def normalize(text: str) -> str:
    text = re.sub(r'"created(_at)?":\s*\d+', r'"created\1":0', text)
    text = re.sub(r'(chatcmpl|cmpl|resp|msg|call|toolu|fc|rs)([_-])[A-Za-z0-9]{6,}', r'\1\2ID', text)
    text = re.sub(r'"responseId":\s*"[^"]*"', '"responseId":"ID"', text)
    text = re.sub(r'"(id|item_id)":\s*"[A-Za-z0-9]{12}"', r'"\1":"ID"', text)
    return text



# Streamed cases run again as a lost worker's turn is: launched raw (as the
# gateway launches it, `continuable`, each frame naming the tokens it covers),
# then launched again with the `continuation` the gateway would send after
# each cut, the frames the client had. A resumed run prefills what was kept in
# one pass, so it need not reproduce the first run's near-ties: the driver's
# resumption is held to compat's, not to the first run.
CONTINUED = ["chat_stream", "chat_stream_tools", "image_chat_stream", "cmpl_echo_stream", "resp_stream",
             "anth_stream_tools", "gemini_sse", "long_greedy_stream"]


def inferlet(path: str) -> str:
    # Every API request runs the program the gateway relays to: the bound
    # driver, or (a package's model, none bound) the built-in of its API.
    return "driver"


def launch(base: str, tenant: str, path: str, body: dict, continuation: dict | None = None) -> list[tuple[str, str]]:
    """The program's events, launched raw: `(event, value)`, its frames `message`."""
    route, _, query = path.partition("?")
    envelope = {"path": route, "query": dict(q.split("=", 1) for q in query.split("&") if q), "body": body,
                "time": 0, "continuable": True}
    if continuation is not None:
        envelope["continuation"] = continuation
    message = {"type": "launch_process", "corr_id": 1, "inferlet": inferlet(route), "input": json.dumps(envelope),
               "capture_outputs": True, "props": {}, "session": None, "files": {}}
    req = urllib.request.Request(base + "/_pie/run", data=json.dumps(message).encode(),
                                 headers={"content-type": "application/json", "x-pie-identity": f"{tenant}/compare"})
    events = []
    with urllib.request.urlopen(req, timeout=300) as resp:
        for line in resp:
            if line.startswith(b"data: {"):
                m = json.loads(line[6:])
                if m.get("type") == "process_event":
                    events.append((m["event"], m.get("value") or ""))
    return events


def kept(frames: list[tuple[str, str]]) -> dict:
    """What the gateway keeps of the frames a client was sent: the continuation."""
    id_, tokens = None, []
    for _, value in frames:
        covers = json.loads(value).get("continuation") or {}
        id_ = id_ or covers.get("id")
        tokens += covers.get("tokens", [])
    return {"id": id_, "tokens": tokens, "frames": len(frames)}


def continued(base: str, name: str, path: str, body: dict) -> str:
    tenant = f"continued-{name}".replace("_", "-")
    first = launch(base, tenant + "-0", path, body)
    frames = [e for e in first if e[0] == "message"]
    out = ["== run"] + [f"{e}: {v}" for e, v in first]
    for cut in sorted({1, len(frames) // 2} - {0, len(frames)}):
        again = launch(base, f"{tenant}-{cut}", path, body, kept(frames[:cut]))
        out += [f"== resumed after {cut} of {len(frames)} frames"] + [f"{e}: {v}" for e, v in again]
    return "\n".join(out)


# A reply differs for a reason other than the driver: its API names no seed,
# so it samples unseeded on both sides.
UNSEEDED = {"anth"}


def record(base: str, out: str) -> None:
    with open(out, "w") as f:
        for name, path, body in CASES:
            # Each case in its own tenant: the prefix cache is the tenant's, so
            # no case reads another's (or the suite's) cached rows, whose
            # numerics would hang on what ran before it.
            headers = {"content-type": "application/json", "x-pie-identity": f"compare-{name}/compare"}
            req = urllib.request.Request(base + path, data=json.dumps(body).encode(), headers=headers)
            try:
                with urllib.request.urlopen(req, timeout=300) as resp:
                    text, status = resp.read().decode(), resp.status
            except urllib.error.HTTPError as e:
                text, status = e.read().decode(), e.code
            f.write(json.dumps({"case": name, "status": status, "body": normalize(text)}, ensure_ascii=False) + "\n")
            print(f"{name:26} {status} {len(text)} bytes")
        for name, path, body in CASES:
            if name in CONTINUED:
                text = continued(base, name, path, body)
                f.write(json.dumps({"case": name + "+continued", "status": 200, "body": normalize(text)}, ensure_ascii=False) + "\n")
                print(f"{name + '+continued':26} {len(text)} bytes")


BENCH = [
    "Explain how a refrigerator works.",
    "Write a short story about a lighthouse keeper.",
    "Describe the water cycle step by step.",
    "What are the main causes of the French Revolution?",
]


def timed(base: str, prompt: str, tokens: int, speculative: bool, tenant: str, stream: bool = False) -> dict:
    """One greedy generation of exactly `tokens`: its wall time, and with
    `stream` the time to its first token."""
    body = {"messages": [{"role": "user", "content": prompt}], "max_tokens": tokens, "temperature": 0,
            "ignore_eos": True, "speculative": speculative, "stream": stream}
    if stream:
        body["stream_options"] = {"include_usage": True}
    headers = {"content-type": "application/json", "x-pie-identity": f"{tenant}/compare"}
    req = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(body).encode(), headers=headers)
    start = time.monotonic()
    first = None
    with urllib.request.urlopen(req, timeout=600) as resp:
        if stream:
            usage = None
            for line in resp:
                if not line.startswith(b"data: {"):
                    continue
                chunk = json.loads(line[6:])
                if first is None and chunk.get("choices"):
                    first = time.monotonic() - start
                usage = chunk.get("usage") or usage
        else:
            usage = json.loads(resp.read())["usage"]
    seconds = time.monotonic() - start
    return {"tokens": usage["completion_tokens"], "seconds": seconds, "first": first}


def bench(base: str, out: str, tokens: int = 512) -> None:
    """Greedy generations one at a time, drafted and not, after one warm-up:
    tokens a second, and (streamed) the time to the first token."""
    timed(base, "Warm up.", tokens, False, "bench-warm")
    results = {}
    for speculative in (True, False):
        runs = [timed(base, p, tokens, speculative, f"bench-{int(speculative)}-{i}") for i, p in enumerate(BENCH)]
        total_tokens = sum(r["tokens"] for r in runs)
        total_seconds = sum(r["seconds"] for r in runs)
        key = "drafted" if speculative else "plain"
        results[key] = {"tokens": total_tokens, "seconds": round(total_seconds, 3),
                        "tokens_per_second": round(total_tokens / total_seconds, 1)}
        print(key, results[key])
    first = [timed(base, p, tokens, False, f"bench-ttft-{i}", stream=True) for i, p in enumerate(BENCH)]
    results["streamed"] = {
        "first_token_ms": round(1000 * sum(r["first"] for r in first) / len(first), 1),
        "tokens_per_second": round(sum(r["tokens"] for r in first) / sum(r["seconds"] for r in first), 1),
    }
    print("streamed", results["streamed"])
    with open(out, "w") as f:
        json.dump(results, f, indent=1)


def names() -> list[str]:
    return [name for name, _, _ in CASES] + [name + "+continued" for name, _, _ in CASES if name in CONTINUED]


def diff(a: str, b: str) -> int:
    left = {r["case"]: r for r in map(json.loads, open(a))}
    right = {r["case"]: r for r in map(json.loads, open(b))}
    failed = 0
    for name in names():
        x, y = left.get(name), right.get(name)
        if x == y:
            print(f"{name:20} same")
            continue
        if x is None or y is None:
            print(f"{name:20} MISSING")
            failed += 1
            continue
        xb, yb = x["body"], y["body"]
        at = next((i for i in range(min(len(xb), len(yb))) if xb[i] != yb[i]), min(len(xb), len(yb)))
        expected = name in UNSEEDED and x["status"] == y["status"] == 200
        print(f"{name:20} {'differs (unseeded, expected)' if expected else 'DIFFERS'} at byte {at}")
        print(f"   {a}: {xb[max(0, at - 120):at + 120]!r}")
        print(f"   {b}: {yb[max(0, at - 120):at + 120]!r}")
        failed += not expected
    print(f"{len(names()) - failed}/{len(names())} as expected")
    return 1 if failed else 0


# Below this share of stable cases the gate compares too little to mean much.
STABLE_SHARE = 0.75


def gate(compats: list[str], driver: str) -> int:
    """The driver against compat, on the cases every compat recording answers alike.

    A case compat itself answers otherwise run to run (the device's numerics
    sway near-tied tokens apart, even greedy, even with the cache isolated)
    says nothing about the driver: it is reported unstable, not failed. Two
    recordings catch most such cases; a near-tie can still agree twice by
    chance, so a third or fourth catches more.
    """
    compat_a = compats[0]
    a, *rest = (load(path) for path in compats)
    d = load(driver)
    unstable = [
        name
        for name in names()
        if name in a and (name in UNSEEDED or any(r.get(name) != a[name] for r in rest))
    ]
    stable = [name for name in names() if name in a and name not in unstable]
    failed = 0
    for name in names():
        if name not in a:
            print(f"{name:26} MISSING from {compat_a}")
            failed += 1
        elif name in unstable:
            why = "unseeded" if name in UNSEEDED else "compat differs from itself"
            print(f"{name:26} unstable ({why})")
        elif d.get(name) == a[name]:
            print(f"{name:26} same")
        else:
            failed += 1
            show(name, compat_a, a[name], driver, d.get(name))
    print(f"unstable: {', '.join(unstable) or 'none'}")
    print(f"{len(stable) - failed}/{len(stable)} stable cases the same ({len(unstable)} unstable of {len(names())})")
    if len(stable) < STABLE_SHARE * len(names()):
        print(f"WARNING: only {len(stable)} of {len(names())} cases are stable: the gate compares little")
    return 1 if failed else 0


def load(path: str) -> dict:
    return {r["case"]: r for r in map(json.loads, open(path))}


def show(name: str, a: str, x: dict, b: str, y: dict | None) -> None:
    if y is None:
        print(f"{name:26} MISSING from {b}")
        return
    xb, yb = x["body"], y["body"]
    at = next((i for i in range(min(len(xb), len(yb))) if xb[i] != yb[i]), min(len(xb), len(yb)))
    print(f"{name:26} DIFFERS at byte {at}")
    print(f"   {a}: {xb[max(0, at - 120):at + 120]!r}")
    print(f"   {b}: {yb[max(0, at - 120):at + 120]!r}")


if __name__ == "__main__":
    match sys.argv[1:]:
        case ["record", base, out]:
            record(base, out)
        case ["bench", base, out]:
            bench(base, out)
        case ["gate", a, b, *more]:
            *compats, d = [a, b, *more]
            if len(compats) < 2:
                sys.exit("gate: at least two compat recordings, then the driver's")
            sys.exit(gate(compats, d))
        case ["diff", a, b]:
            sys.exit(diff(a, b))
        case _:
            sys.exit(__doc__)
