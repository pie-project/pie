#!/usr/bin/env python3
"""The deepseek goldens' scenarios: `../parse.scenario.json`
(generated text whose compat demux events are recorded, token by token)."""
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent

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

(OUT / "parse.scenario.json").write_text(json.dumps([{"name": n, "text": t, "think": th, "tools": to} for n, t, th, to in PARSE], ensure_ascii=False, indent=1) + "\n")
print(f"{len(PARSE)} parse scenarios")
