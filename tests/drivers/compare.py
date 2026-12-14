"""A driver's replies against the built-in compat inferlets', byte for byte.

Sends a fixed set of requests (OpenAI chat, completions and responses,
Anthropic, Gemini; seeded, greedy, streamed, with tools, history, grammars
and logprobs) to a server and records every reply, normalized only where a
reply must differ between two processes: the short id the reply's ids are
built on, and the arrival time. Two recordings diff to nothing when the
driver answers as compat does. See README.md.

    python3 compare.py record BASE_URL OUT.jsonl
    python3 compare.py diff COMPAT.jsonl DRIVER.jsonl
"""
from __future__ import annotations

import json
import re
import sys
import urllib.error
import urllib.request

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



# A reply differs for a reason other than the driver: its API names no seed,
# so it samples unseeded on both sides.
UNSEEDED = {"anth"}


def record(base: str, out: str) -> None:
    with open(out, "w") as f:
        for name, path, body in CASES:
            # Each case in its own tenant: the prefix cache is the tenant's, so
            # no case reads another's (or the suite's) cached rows, whose
            # numerics would hang on what ran before it.
            headers = {"content-type": "application/json", "x-plex-tenant": f"compare-{name}"}
            req = urllib.request.Request(base + path, data=json.dumps(body).encode(), headers=headers)
            try:
                with urllib.request.urlopen(req, timeout=300) as resp:
                    text, status = resp.read().decode(), resp.status
            except urllib.error.HTTPError as e:
                text, status = e.read().decode(), e.code
            f.write(json.dumps({"case": name, "status": status, "body": normalize(text)}, ensure_ascii=False) + "\n")
            print(f"{name:20} {status} {len(text)} bytes")


def diff(a: str, b: str) -> int:
    left = {r["case"]: r for r in map(json.loads, open(a))}
    right = {r["case"]: r for r in map(json.loads, open(b))}
    failed = 0
    for name, _, _ in CASES:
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
    print(f"{len(CASES) - failed}/{len(CASES)} as expected")
    return 1 if failed else 0


if __name__ == "__main__":
    match sys.argv[1:]:
        case ["record", base, out]:
            record(base, out)
        case ["diff", a, b]:
            sys.exit(diff(a, b))
        case _:
            sys.exit(__doc__)
