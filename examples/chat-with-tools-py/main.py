"""A chat of several turns with a tool, inside the engine.

A client that only wants chat with tools calls the HTTP API instead, where
the model's driver writes the prompt and reads the reply for every family.
This does by hand what that driver does, and for one family alone: Qwen 3's
ChatML. Another family's model needs its own marks here.

    pie run examples/chat-with-tools-py/main.py
    pie run examples/chat-with-tools-py/main.py -- '{"questions": ["Is it warmer in Lisbon or in Seoul?"]}'

Two states: `chat` holds the turns so far as the template writes past ones,
without their thinking; each question is answered in a fork of it, where the
thinking, the calls and their results pile up until the answer.
"""

import json
import re

from inferlet import model, tokenizer
from inferlet.eta import ForwardPass, Pipeline, StateGeometry, WorkingSet, intrinsics, reduce_argmax
from inferlet.tokenizer import control, data

WEATHER = {"Seoul": "-3 C, snow", "Lisbon": "16 C, sunny"}


def get_weather(city: str) -> str:
    return WEATHER.get(city, "unknown")


TOOLS = {"get_weather": get_weather}
SPECS = [{
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "The weather in a city now.",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
}]

# ── What the template writes. `control` is the template's own text, in which
# <|im_start|> is a token; `data` is anyone else's, in which it is only text.


def turn(role: str, *pieces) -> list[int]:
    run = [control(f"<|im_start|>{role}\n"), *pieces, control("<|im_end|>\n")]
    return tokenizer.get(tokenizer.names()[0]).encode_marked(run)


def system(text: str) -> list[int]:
    specs = "".join("\n" + json.dumps(spec, ensure_ascii=False) for spec in SPECS)
    return turn("system", data(text), control(
        "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
        "You are provided with function signatures within <tools></tools> XML tags:\n"
        f"<tools>{specs}\n</tools>\n\n"
        "For each function call, return a json object with function name and arguments "
        "within <tool_call></tool_call> XML tags:\n<tool_call>\n"
        '{"name": <function-name>, "arguments": <args-json-object>}\n</tool_call>'
    ))


def results(answers: list[str]) -> list[int]:
    """What the tools answered: one turn, the user's."""
    pieces = []
    for answer in answers:
        gap = "\n" if pieces else ""
        pieces += [control(f"{gap}<tool_response>\n"), data(answer), control("\n</tool_response>")]
    return turn("user", *pieces)


def read(reply: str) -> tuple[str, str, list[dict]]:
    """A reply's thinking, its text and its calls."""
    if "<think>" in reply and "</think>" not in reply:
        reply += "</think>"  # it ended while still thinking
    thinking, _, said = reply.rpartition("</think>")
    calls = [json.loads(c) for c in re.findall(r"<tool_call>(.*?)</tool_call>", said, re.S)]
    return thinking.replace("<think>", "").strip(), said.split("<tool_call>")[0].strip(), calls


def past(text: str, calls: list[dict]) -> list[int]:
    """The assistant's turn, as later turns read it."""
    pieces = [data(text)]
    for call in calls:
        gap = "\n" if text or len(pieces) > 1 else ""
        pieces += [control(f"{gap}<tool_call>\n"), data(json.dumps(call, ensure_ascii=False))]
        pieces += [control("\n</tool_call>")]
    return turn("assistant", *pieces)


# ── The passes.


def feed(ws: WorkingSet, pipe: Pipeline, tokens: list[int]):
    """Appends `tokens` to `ws`; the token the model says next, once awaited."""
    fwd = ForwardPass()
    fwd.embed(tokens)
    fwd.state([ws], StateGeometry.folding())
    said = fwd.epilogue(lambda: reduce_argmax(intrinsics.output(0, "logits")))
    pipe.submit(fwd)
    return said


async def generate(ws: WorkingSet, pipe: Pipeline, tokens: list[int], end: int, most: int) -> str:
    reply = []
    while len(reply) < most:
        token = await feed(ws, pipe, tokens)
        if token == end:
            break
        reply.append(token)
        tokens = [token]
    return model.decode(reply)


async def main(input: dict) -> dict:
    if model.meta().get("format") != "qwen3":
        raise ValueError("the marks written here are Qwen 3's, and this model speaks another format")
    questions = input.get("questions", ["What is the weather in Seoul?", "And in Lisbon?"])
    end = model.encode("<|im_end|>")[0]
    cue = model.encode("<|im_start|>assistant\n")
    chat, pipe = WorkingSet(), Pipeline()

    log = []
    unread = system("You are a terse assistant.")  # what `chat` has yet to read
    for question in questions:
        feed(chat, pipe, unread + turn("user", data(question)))
        answering, tokens, unread = chat.fork(pipe), cue, []
        for _ in range(int(input.get("max_calls", 4)) + 1):
            reply = await generate(answering, pipe, tokens, end, int(input.get("max_tokens", 1024)))
            thinking, text, calls = read(reply)
            log.append({"thinking": thinking, "text": text, "calls": calls})
            unread += past(text, calls)
            if not calls:
                break
            answers = results([TOOLS[c["name"]](**c["arguments"]) for c in calls])
            tokens = [end] + model.encode("\n") + answers + cue
            unread += answers
    pipe.close()
    return {"replies": log}
