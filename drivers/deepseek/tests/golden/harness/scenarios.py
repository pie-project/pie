#!/usr/bin/env python3
"""The deepseek goldens' scenarios: `../render.scenario.json` (OpenAI chat
bodies whose compat prompt tokens are recorded) and `../parse.scenario.json`
(generated text whose compat demux events are recorded, token by token)."""
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent

WEATHER = {"type": "function", "function": {"name": "get_weather", "description": "Current weather for a city.",
           "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["c", "f"]}}, "required": ["city"]}}}
TIME = {"type": "function", "function": {"name": "get_time", "description": "The local time in a city.",
        "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}


def chat(messages, **kw):
    return {"messages": messages, "max_tokens": 16, **kw}


def call(i, name, args):
    return {"id": f"call_{i}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


RENDER = [
    ("user", chat([{"role": "user", "content": "Hello there."}])),
    ("system_user", chat([{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi."}])),
    ("two_systems", chat([{"role": "system", "content": "Be brief."}, {"role": "system", "content": "Answer in French."}, {"role": "user", "content": "Hi."}])),
    ("history", chat([{"role": "user", "content": "Name a color."}, {"role": "assistant", "content": "Blue."},
                      {"role": "user", "content": "Another."}])),
    ("history_with_thinking", chat([{"role": "user", "content": "2+2?"},
                                    {"role": "assistant", "content": "<think>\nSimple sum.\n</think>\n\n4."},
                                    {"role": "user", "content": "And 3+3?"}])),
    ("history_reasoning_field", chat([{"role": "user", "content": "2+2?"},
                                      {"role": "assistant", "content": "4.", "reasoning_content": "Simple sum."},
                                      {"role": "user", "content": "And 3+3?"}])),
    ("tools", chat([{"role": "user", "content": "Weather in Paris?"}], tools=[WEATHER])),
    ("tools_system", chat([{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Weather in Paris?"}], tools=[WEATHER, TIME])),
    ("tool_round", chat([{"role": "user", "content": "Weather in Paris?"},
                         {"role": "assistant", "content": None, "tool_calls": [call(0, "get_weather", {"city": "Paris"})]},
                         {"role": "tool", "tool_call_id": "call_0", "content": "{\"temp\": 18}"}], tools=[WEATHER])),
    ("two_calls_two_answers", chat([{"role": "system", "content": "Use tools."}, {"role": "user", "content": "Weather and time in Oslo?"},
                                    {"role": "assistant", "content": "Checking both.", "tool_calls": [call(0, "get_weather", {"city": "Oslo", "unit": "c"}), call(1, "get_time", {"city": "Oslo"})]},
                                    {"role": "tool", "tool_call_id": "call_0", "content": "-3 C, snow"},
                                    {"role": "tool", "tool_call_id": "call_1", "content": "14:05"},
                                    {"role": "user", "content": "Thanks. And Rome?"}], tools=[WEATHER, TIME])),
    ("nothink", chat([{"role": "user", "content": "Hi."}], chat_template_kwargs={"enable_thinking": False})),
    ("forced_tool", chat([{"role": "user", "content": "Weather in Rome?"}], tools=[WEATHER],
                         tool_choice={"type": "function", "function": {"name": "get_weather"}})),
]

CALL = "<｜tool▁call▁begin｜>function<｜tool▁sep｜>{name}\n```json\n{args}\n```<｜tool▁call▁end｜>"


def calls(*pairs):
    return "<｜tool▁calls▁begin｜>" + "".join(CALL.format(name=n, args=json.dumps(a)) for n, a in pairs) + "<｜tool▁calls▁end｜>"


PARSE = [
    ("plain", "Paris is the capital of France.", True, False),
    ("think_then_answer", "<think>\nThe user asks a capital.\n\nIt is Paris.\n</think>\n\nParis.", True, False),
    ("one_call", calls(("get_weather", {"city": "Paris"})), True, True),
    ("two_calls", calls(("get_weather", {"city": "Oslo", "unit": "c"}), ("get_time", {"city": "Oslo"})), True, True),
    ("think_then_call", "<think>\nNeed the weather tool.\n</think>\n\n" + calls(("get_weather", {"city": "Rome"})), True, True),
    ("text_then_call", "Let me check.\n\n" + calls(("get_time", {"city": "Tokyo"})), True, True),
    ("cut_mid_call", calls(("get_weather", {"city": "Paris"}))[:60], True, True),
    ("call_without_tools", calls(("get_weather", {"city": "Paris"})), True, False),
    ("nested_json", calls(("get_weather", {"city": "Paris", "opts": {"days": [1, 2], "note": "a \"quoted\" word"}})), True, True),
    ("unicode", "<think>\n생각 중… 🤔\n</think>\n\n답: 파리 🇫🇷", True, False),
]

(OUT / "render.scenario.json").write_text(json.dumps([{"name": n, "body": b} for n, b in RENDER], ensure_ascii=False, indent=1) + "\n")
(OUT / "parse.scenario.json").write_text(json.dumps([{"name": n, "text": t, "think": th, "tools": to} for n, t, th, to in PARSE], ensure_ascii=False, indent=1) + "\n")
print(f"{len(RENDER)} render, {len(PARSE)} parse scenarios")
