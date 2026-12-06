from inferlet.eta import ForwardPass, Pipeline, StateGeometry, intrinsics, reduce_argmax

from wit_world.imports.session import cached_tokens

async def main(input: dict) -> dict:
    ws = input["ws"]
    start = ws.folded()
    if start == 0 and input["share"]:
        ws.share("tenant")
    tokens = input["tokens"]
    pipe = Pipeline()
    fwd = ForwardPass()
    fwd.embed(tokens)
    fwd.state([ws], StateGeometry.folding())
    if input["checkpoint"]:
        fwd.checkpoints([start + len(tokens)])
    out = fwd.epilogue(lambda: reduce_argmax(intrinsics.output(0, "logits")))
    pipe.submit(fwd)
    token = await out
    pipe.close()
    ws.give("ws")
    return {"token": token, "cached": cached_tokens()}
