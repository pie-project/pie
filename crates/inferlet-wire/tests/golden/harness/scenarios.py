#!/usr/bin/env python3
"""Write the golden scenarios into crates/inferlet-wire/tests/golden/ (the\n*.scenario.json files; the harness writes the *.expected.json beside them)."""
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent
OUT.mkdir(parents=True, exist_ok=True)
for old in OUT.glob("*.json"):
    old.unlink()

DECODE = {"5": "Hel", "6": "lo", "7": " world", "8": "�", "9": "!", "10": "<s>",
          "11": "Hi", "12": " there", "13": "é", "20": "a", "21": "b"}
IMG = "data:image/png;base64,aGVsbG8="


def lp(token, logprob, top=(), rank=None):
    return {"token": token, "logprob": logprob, "rank": rank, "top": [list(t) for t in top]}


def plp(logprob, top=(), rank=None):
    return {"logprob": logprob, "rank": rank, "top": [list(t) for t in top]}


def outcome(finish="stop", content="", **kw):
    o = {"finish": finish, "stop_sequence": None, "stop_reason": None, "stop_token": None,
         "prompt_tokens": 9, "cached_tokens": 2, "completion_tokens": 4, "content": content,
         "reasoning": "", "tool_calls": [], "logprobs": [], "prompt_logprobs": [],
         "prompt_token_ids": [], "token_ids": []}
    o.update(kw)
    return o


def call(id, name, arguments):
    return {"id": id, "name": name, "arguments": arguments}


def env(path, body, **extra):
    e = {"path": path, "query": {}, "body": body, "time": 1758400000}
    e.update(extra)
    return e


def scenario(name, adapter, input, choices=None, seeded=False, prompt_tokens=7, prefix_tokens=1):
    s = {"adapter": adapter, "short_id": "abc123", "model": "test-model",
         "prefix_tokens": prefix_tokens, "prompt_tokens": prompt_tokens, "decode": DECODE,
         "seeded": seeded, "input": input,
         "choices": choices or [{"events": [], "outcome": outcome(content="")}]}
    (OUT / f"{name}.scenario.json").write_text(json.dumps(s, indent=1, ensure_ascii=False) + "\n")


CHAT = "/v1/chat/completions"
CMPL = "/v1/completions"
RESP = "/v1/responses"
MSGS = "/v1/messages"
user = [{"role": "user", "content": "Hi"}]
fn_tool = {"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}
weather = call("call_abc123_0", "get_weather", '{"city":"Paris"}')

# ---- OpenAI chat completions
scenario("chat_stream_everything", "openai", env(CHAT, {
    "messages": user, "stream": True, "stream_options": {"include_usage": True},
    "logprobs": True, "top_logprobs": 2, "return_token_ids": True, "tools": [fn_tool]}),
    [{"events": [
        {"prompt_tokens": [1, 2, 3]},
        {"tokens": [5]}, {"logprobs": [lp(5, -0.5, [(5, -0.5), (6, -1.25)])]},
        {"reasoning": "Hel"}, {"reasoning_end": None},
        {"tokens": [6, 7]}, {"logprobs": [lp(6, -0.25, [(7, -2.0), (6, -0.25)]), lp(7, -12000.0, [(8, -3.0)])]},
        {"text": "lo world"},
        {"tool_call": weather},
        {"tokens": [9]}, {"logprobs": [lp(9, -0.1, [(9, -0.1), (5, -4.0)])]}],
      "outcome": outcome("tool_calls", "lo world", reasoning="Hel", tool_calls=[weather], stop_token=9)}])
scenario("chat_stream_plain", "openai", env(CHAT, {"messages": user, "stream": True}),
    [{"events": [{"text": "Hel"}, {"text": "lo"}],
      "outcome": outcome("stop_sequence", "Hello", stop_sequence="\n\n")}])
scenario("chat_body_two_choices", "openai", env(CHAT, {
    "messages": user, "n": 2, "seed": 42, "logprobs": True, "top_logprobs": 1,
    "prompt_logprobs": 1, "return_token_ids": True, "return_tokens_as_token_ids": True}),
    [{"events": [{"text": "Hello"}],
      "outcome": outcome("stop", "Hello", reasoning="  thought  ",
          logprobs=[lp(5, -0.5, [(5, -0.5)]), lp(6, -0.75, [(9, -0.25)])],
          prompt_logprobs=[[10, None], [11, plp(-1.5, [(12, -0.5), (11, -1.5)], rank=2)]],
          prompt_token_ids=[10, 11], token_ids=[5, 6])},
     {"events": [],
      "outcome": outcome("length", "", tool_calls=[call("call_abc123_1_0", "get_weather", "{}")],
          logprobs=[lp(7, -0.5, [(7, -0.5)])], prompt_token_ids=[10, 11], token_ids=[7])}],
    seeded=True)
scenario("chat_body_everything_parsed", "openai", env(CHAT, {
    "messages": [
        {"role": "developer", "content": "Be brief."},
        {"role": "user", "content": [{"type": "text", "text": "What is "}, {"type": "image_url", "image_url": {"url": IMG}}, {"type": "text", "text": "this?"}]},
        {"role": "assistant", "content": None, "reasoning_content": "hmm",
         "tool_calls": [{"id": "c1", "function": {"name": "look", "arguments": {"x": 1}}}, {"function": {"name": "peek"}}]},
        {"role": "tool", "tool_call_id": "c1", "content": "a cat"},
        {"role": "tool", "name": "peek", "content": [{"type": "text", "text": "fur"}]}],
    "tools": [fn_tool], "tool_choice": {"type": "function", "function": {"name": "get_weather"}},
    "response_format": {"type": "json_schema", "json_schema": {"name": "x", "schema": {"type": "object"}}},
    "temperature": 0.25, "top_p": 0.5, "top_k": 7, "min_p": 0.125, "presence_penalty": 0.5,
    "frequency_penalty": -0.5, "repetition_penalty": 1.25, "speculative": False,
    "max_completion_tokens": 33, "max_tokens": 99, "min_tokens": 2, "ignore_eos": True,
    "stop": ["END", "STOP"], "stop_token_ids": [3, 4], "include_stop_str_in_output": True,
    "reasoning_effort": "low", "chat_template_kwargs": {"enable_thinking": False},
    "logprobs_mode": "processed_logits", "logit_bias": {}, "seed": -7}),
    [{"events": [], "outcome": outcome("abort", "partial", stop_reason="policy said so")}], seeded=True)
scenario("chat_effort_medium", "openai", env(CHAT, {"messages": user, "chat_template_kwargs": {"reasoning_effort": "medium"}, "stop": "X", "tool_choice": "none", "response_format": {"type": "json_object"}}),
    [{"events": [], "outcome": outcome("stop", "ok")}])
for i, body in enumerate([
        {"messages": []},
        {"messages": user, "logit_bias": {"50256": -100}},
        {"messages": [{"role": "robot", "content": "x"}]},
        {"messages": user, "top_logprobs": 2},
        {"messages": user, "tool_choice": "required"},
        {"messages": user, "tool_choice": "sometimes", "tools": [fn_tool]},
        {"messages": user, "logprobs_mode": "processed"},
        {"messages": user, "n": 0},
        {"messages": user, "n": 129},
        {"messages": [{"role": "assistant", "content": [{"type": "image_url", "image_url": IMG}]}]},
        {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "https://x/a.png"}}]}]},
        {"messages": [{"role": "user", "content": [{"type": "audio"}]}]},
        {"messages": user, "max_tokens": 0},
        {"messages": user, "temperature": -1},
        {"messages": user, "prompt_logprobs": 2, "stream": True},
        {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": IMG}}]}], "prompt_logprobs": 1},
        {"messages": user, "response_format": {"type": "xml"}},
        {"messages": user, "stop": 5},
        {"messages": "nope"},
]):
    scenario(f"chat_refused_{i:02}", "openai", env(CHAT, body))

# ---- OpenAI completions
scenario("completions_stream_scored_echo", "openai", env(CMPL, {
    "prompt": "Hi there", "echo": True, "logprobs": 2, "stream": True,
    "stream_options": {"include_usage": True}, "return_token_ids": True, "max_tokens": 5}),
    [{"events": [
        {"prompt_logprobs": [[10, None], [11, plp(-1.0, [(11, -1.0), (12, -2.0), (5, -3.0)], rank=1)], [12, plp(-0.5, [(7, -0.25)], rank=2)]]},
        {"prompt_tokens": [10, 11, 12]},
        {"tokens": [5, 8]}, {"logprobs": [lp(5, -0.5, [(5, -0.5), (6, -1.0)]), lp(8, -0.25, [(13, -0.1), (8, -0.25)])]},
        {"text": "Helé"},
        {"tokens": [9]}, {"logprobs": [lp(9, -0.75, [(9, -0.75), (5, -2.0)])]}],
      "outcome": outcome("length", "Helé", stop_token=None)}])
scenario("completions_stream_plain_echo", "openai", env(CMPL, {"prompt": ["Hi"], "echo": True, "stream": True}),
    [{"events": [{"text": "Hel"}, {"reasoning": "ignored"}, {"text": "lo"}], "outcome": outcome("stop", "Hello", stop_token=2)}])
scenario("completions_body_echo_two_choices", "openai", env(CMPL, {
    "prompt": "Hi there", "echo": True, "logprobs": 1, "prompt_logprobs": 2, "n": 2,
    "return_tokens_as_token_ids": True, "return_token_ids": True, "seed": 5}),
    [{"events": [{"text": "Hel"}],
      "outcome": outcome("stop", "Hel", logprobs=[lp(5, -0.5, [(6, -0.25), (5, -0.5)])],
          prompt_logprobs=[[10, None], [11, plp(-1.0, [(12, -0.5), (11, -1.0)], rank=2)], [12, plp(-0.25, [(12, -0.25), (9, -3.0)], rank=1)]],
          prompt_token_ids=[10, 11, 12], token_ids=[5])},
     {"events": [{"text": "lo"}],
      "outcome": outcome("tool_calls", "lo", logprobs=[lp(6, -0.125, [(6, -0.125)])],
          prompt_token_ids=[10, 11, 12], token_ids=[6])}], seeded=True)
scenario("completions_body_token_prompt", "openai", env(CMPL, {
    "prompt": [[1, 2, 3]], "stop": ["\n"], "ignore_eos": True, "min_tokens": 1, "logprobs_mode": "raw_logits",
    "response_format": {"type": "structural_tag", "structures": [{"begin": "<f=a>", "schema": {"type": "object"}, "end": "</f>"}], "triggers": ["<f="]}}),
    [{"events": [{"text": "x"}], "outcome": outcome("stop_sequence", "x", stop_sequence="\n")}])
scenario("completions_body_flat_ids", "openai", env(CMPL, {"prompt": [4, 5]}),
    [{"events": [], "outcome": outcome("abort", "", stop_reason="stopped")}])
for i, body in enumerate([
        {"prompt": ["a", "b"]},
        {"prompt": [[1, 2]], "echo": True},
        {"prompt": "Hi", "suffix": "!"},
        {"prompt": "Hi", "max_tokens": 0},
        {"prompt": "Hi", "logprobs": "many"},
        {"prompt": [[-1]]},
        {"prompt": 7},
        {"prompt": "Hi", "prompt_logprobs": 21},
]):
    scenario(f"completions_refused_{i:02}", "openai", env(CMPL, body))

# ---- OpenAI responses
scenario("responses_stream_everything", "openai", env(RESP, {"input": "Hi", "stream": True, "tools": [{"type": "function", "name": "get_weather"}]}),
    [{"events": [{"reasoning": "Let me"}, {"reasoning": " think"}, {"reasoning_end": None},
                 {"text": "Hel"}, {"logprobs": []}, {"text": "lo"}, {"tool_call": weather}, {"text": "!"}],
      "outcome": outcome("length", "Hello!", reasoning="Let me think", tool_calls=[weather])}])
scenario("responses_stream_empty", "openai", env(RESP, {"input": "Hi", "stream": True}),
    [{"events": [], "outcome": outcome("stop", "")}])
scenario("responses_body_everything", "openai", env(RESP, {
    "instructions": "Be brief.",
    "input": [
        {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "What is "}, {"type": "input_image", "image_url": IMG}]},
        {"type": "reasoning", "summary": []},
        {"type": "function_call", "call_id": "c1", "name": "look", "arguments": "{\"x\":1}"},
        {"type": "function_call", "call_id": "c2", "name": "peek", "arguments": {"y": 2}},
        {"type": "function_call_output", "call_id": "c1", "output": "a cat"},
        {"role": "assistant", "content": [{"type": "output_text", "text": "A cat."}]}],
    "tools": [{"type": "function", "name": "get_weather", "description": "w", "parameters": {"type": "object", "properties": {}}}],
    "tool_choice": {"type": "function", "name": "get_weather"},
    "text": {"format": {"type": "json_schema", "name": "x", "schema": {"type": "object"}}},
    "reasoning": {"effort": "none"}, "max_output_tokens": 12, "temperature": 0.5, "top_p": 0.75, "top_k": 3}),
    [{"events": [], "outcome": outcome("tool_calls", "", reasoning=" why ", tool_calls=[weather, call("call_abc123_1", "get_weather", "{}")])}])
scenario("responses_body_plain", "openai", env(RESP, {"input": "Hi", "reasoning": {"effort": "high"}, "text": {"format": {"type": "json_object"}}}),
    [{"events": [], "outcome": outcome("length", "Hello")}])
for i, body in enumerate([
        {"input": "Hi", "previous_response_id": "resp_1"},
        {"input": "Hi", "tools": [{"type": "web_search"}]},
        {"input": "Hi", "tools": [{"type": "function"}]},
        {"input": []},
        {"input": 5},
        {"input": [{"type": "message", "role": "user", "content": [{"type": "input_image", "file_id": "f1"}]}]},
        {"input": [{"type": "message", "content": "x"}]},
        {"input": [{"type": "computer_call"}]},
        {"input": "Hi", "max_output_tokens": 0},
        {"input": "Hi", "tool_choice": "required"},
        {"input": "Hi", "text": {"format": {"type": "json_schema"}}},
]):
    scenario(f"responses_refused_{i:02}", "openai", env(RESP, body))

# ---- routing
scenario("route_bare_body_is_a_chat", "openai", {"messages": user}, [{"events": [], "outcome": outcome("stop", "Hi")}])
scenario("route_unknown_path", "openai", env("/v1/embeddings", {"input": "x"}))
scenario("route_nothing_to_sniff", "openai", env("", {"foo": 1}))

# ---- Anthropic
anth_tool = {"name": "get_weather", "description": "w", "input_schema": {"type": "object"}}
scenario("anthropic_stream_everything", "anthropic", env(MSGS, {
    "max_tokens": 64, "messages": user, "stream": True, "thinking": {"type": "enabled", "budget_tokens": 10},
    "tools": [anth_tool]}),
    [{"events": [{"reasoning": "Let me"}, {"reasoning": " think"}, {"reasoning_end": None}, {"text": "Hel"},
                 {"text": "lo"}, {"tool_call": weather}, {"tool_call": call("c2", "get_weather", "not json")}, {"reasoning": "more"}],
      "outcome": outcome("stop_sequence", "Hello", stop_sequence="END", tool_calls=[weather])}], prompt_tokens=11)
scenario("anthropic_stream_empty", "anthropic", env(MSGS, {"max_tokens": 8, "messages": user, "stream": True}),
    [{"events": [], "outcome": outcome("length", "")}])
scenario("anthropic_body_everything", "anthropic", env(MSGS, {
    "max_tokens": 32, "system": [{"type": "text", "text": "Be "}, {"type": "text", "text": "brief."}],
    "messages": [
        {"role": "user", "content": [{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "aGVsbG8="}}, {"type": "text", "text": "What?"}]},
        {"role": "assistant", "content": [{"type": "thinking", "thinking": "x"}, {"type": "text", "text": "Let me look."}, {"type": "tool_use", "id": "tu1", "name": "look", "input": {"x": 1}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "tu1", "content": [{"type": "text", "text": "a cat"}]}, {"type": "text", "text": "So?"}]},
        {"role": "assistant", "content": "A cat."}],
    "tools": [anth_tool, {"type": "custom", "name": "look"}], "tool_choice": {"type": "tool", "name": "look"},
    "stop_sequences": ["END"], "temperature": 0.5, "top_p": 0.9, "top_k": 4}),
    [{"events": [], "outcome": outcome("tool_calls", "", reasoning="  hmm ", tool_calls=[weather, call("c9", "look", "[1,2]")])}])
scenario("anthropic_body_plain", "anthropic", env(MSGS, {"max_tokens": 4, "messages": user, "tool_choice": {"type": "none"}, "thinking": {"type": "disabled"}}),
    [{"events": [], "outcome": outcome("abort", "Hi")}])
for i, body in enumerate([
        {"messages": user},
        {"max_tokens": 0, "messages": user},
        {"max_tokens": 4, "messages": []},
        {"max_tokens": 4, "messages": [{"role": "user", "content": [{"type": "image", "source": {"type": "url", "url": "https://x/a.png"}}]}]},
        {"max_tokens": 4, "messages": user, "tools": [{"type": "web_search_20250305", "name": "s"}]},
        {"max_tokens": 4, "messages": [{"role": "user", "content": [{"type": "document"}]}]},
        {"max_tokens": 4, "messages": [{"role": "system", "content": "x"}]},
        {"max_tokens": 4, "messages": user, "tool_choice": {"type": "any"}},
        {"max_tokens": 4, "messages": user, "tool_choice": {"type": "tool"}, "tools": [anth_tool]},
        {"max_tokens": 4, "messages": user, "top_p": 0},
        {"max_tokens": 4, "messages": [{"role": "user", "content": [{"type": "image", "source": {"type": "base64", "data": "a*b"}}]}]},
]):
    scenario(f"anthropic_refused_{i:02}", "anthropic", env(MSGS, body))

# ---- Gemini
contents = [{"role": "user", "parts": [{"text": "Hi"}]}]
GEN = "/v1beta/models/gemini-x:generateContent"
STREAM = "/v1beta/models/gemini-x:streamGenerateContent"
scenario("gemini_sse_everything", "gemini", env(STREAM, {"contents": contents, "generationConfig": {"thinkingConfig": {"includeThoughts": True, "thinkingBudget": 100}}}, query={"alt": "sse"}),
    [{"events": [{"reasoning": "hmm"}, {"reasoning_end": None}, {"text": "Hel"}, {"logprobs": []}, {"tool_call": weather}],
      "outcome": outcome("tool_calls", "Hel", reasoning="hmm", tool_calls=[weather])}])
scenario("gemini_sse_hidden_thoughts", "gemini", env(STREAM, {"contents": contents}, query={"alt": "sse"}),
    [{"events": [{"reasoning": "hmm"}, {"text": "Hi"}], "outcome": outcome("length", "Hi", reasoning="hmm")}])
scenario("gemini_stream_as_array", "gemini", env(STREAM, {"contents": contents}),
    [{"events": [{"text": "Hi"}], "outcome": outcome("stop", "Hi")}])
scenario("gemini_body_everything", "gemini", env(GEN, {
    "systemInstruction": {"parts": [{"text": "Be brief."}]},
    "contents": [
        {"role": "user", "parts": [{"text": "Weather?"}]},
        {"role": "model", "parts": [{"text": "x", "thought": True}, {"functionCall": {"name": "get_weather", "args": {"city": "Paris"}}}]},
        {"role": "user", "parts": [{"functionResponse": {"name": "get_weather", "response": {"temp": 20}}}]}],
    "tools": [{"functionDeclarations": [{"name": "get_weather", "description": "w", "parameters": {"type": "OBJECT", "properties": {"city": {"type": "STRING"}}}}]}],
    "toolConfig": {"functionCallingConfig": {"mode": "ANY", "allowedFunctionNames": ["get_weather"]}},
    "generationConfig": {"temperature": 0.5, "topP": 0.5, "topK": 5, "presencePenalty": 0.25, "frequencyPenalty": 0.125,
        "seed": 9, "maxOutputTokens": 20, "stopSequences": ["END"], "responseMimeType": "application/json",
        "responseSchema": {"type": "OBJECT"}, "thinkingConfig": {"thinkingBudget": 0, "includeThoughts": True}}}),
    [{"events": [], "outcome": outcome("abort", "", reasoning=" r ", tool_calls=[weather])}], seeded=True)
scenario("gemini_body_snake_case", "gemini", env("/v1beta/models/:generateContent", {
    "system_instruction": "Be brief.", "contents": contents,
    "generation_config": {"max_output_tokens": 3, "response_mime_type": "application/json", "response_json_schema": {"type": "object"}}}),
    [{"events": [], "outcome": outcome("length", "Hi")}])
scenario("gemini_body_json_object", "gemini", env("/v1beta/models/gemini-x", {"contents": contents, "generationConfig": {"responseMimeType": "application/json"}}),
    [{"events": [], "outcome": outcome("stop", "{}")}])
for i, (path, body) in enumerate([
        ("/v1beta/models/gemini-x:countTokens", {"contents": contents}),
        (GEN, {"contents": contents, "generationConfig": {"candidateCount": 2}}),
        (GEN, {}),
        (GEN, {"contents": []}),
        (GEN, {"contents": [{"role": "tool", "parts": [{"text": "x"}]}]}),
        (GEN, {"contents": [{"parts": [{"inlineData": {"mimeType": "image/png", "data": "aGk="}}]}]}),
        (GEN, {"contents": contents, "tools": [{"googleSearch": {}}]}),
        (GEN, {"contents": contents, "toolConfig": {"functionCallingConfig": {"mode": "ANY"}}}),
        (GEN, {"contents": contents, "toolConfig": {"functionCallingConfig": {"mode": "SOMETIMES"}}}),
        (GEN, {"contents": contents, "generationConfig": {"responseMimeType": "text/x-yaml"}}),
        (GEN, {"contents": contents, "generationConfig": {"maxOutputTokens": 0}}),
        (GEN, [1, 2]),
]):
    scenario(f"gemini_refused_{i:02}", "gemini", env(path, body))

print(len(list(OUT.glob("*.scenario.json"))), "scenarios")
