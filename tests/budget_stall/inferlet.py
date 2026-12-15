import json
import random

from inferlet import eta as E
from inferlet import model as M


def tokens(seed, salt, n):
    rng = random.Random(seed * 1000003 + salt)
    return [rng.randrange(1000, 30000) for _ in range(n)]


async def read(pipe, ws, seq):
    k, v = 1, M.output_vocab_size()
    fwd = E.ForwardPass()
    fwd.embed(E.Channel.from_(seq, E.dtype.i32), E.Channel.from_([0, len(seq)], E.dtype.u32))
    fwd.state([ws], E.StateGeometry.folding())
    fwd.readout(E.Channel.from_([len(seq) - 1], E.dtype.u32))
    out = E.Channel([k], E.dtype.i32)

    def body():
        x = E.reshape(E.intrinsics.output(0, "logits"), [k, v])
        out.put(E.reshape(E.reduce_argmax(x), [k]))

    fwd.epilogue(body)
    pipe.submit(fwd)
    return int((await out.take_host())[0])


async def main(inp):
    """An agentic loop on one working set: a system prompt, then each step
    decodes a short reply and appends a tool output of a few thousand
    tokens, as an agent harness does. Returns the context reached."""
    if isinstance(inp, str):
        inp = json.loads(inp)
    seed, pipe, ws = inp["seed"], E.Pipeline(), E.WorkingSet()
    rng = random.Random(seed)
    last = await read(pipe, ws, tokens(seed, -1, inp["system"]))
    context = inp["system"]
    for step in range(inp["steps"]):
        for _ in range(inp["reply"]):
            last = await read(pipe, ws, [last])
            context += 1
        tool = tokens(seed, step, rng.randrange(inp["tool_min"], inp["tool_max"]))
        for start in range(0, len(tool), 2048):
            last = await read(pipe, ws, ([last] if start == 0 else []) + tool[start:start + 2048])
        context += len(tool) + 1
    return {"context": context}
