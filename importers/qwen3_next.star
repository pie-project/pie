# How a release of the Qwen3-Next family is read onto the program
# `models/qwen3_next.poem` makes: as Qwen 3.5's are (`qwen35.star`).

load("./qwen35.star", qwen35_checkpoints = "checkpoints")

def checkpoints(b, s, m):
    """The formats a Qwen3-Next release is read in, onto the model `m`."""
    return qwen35_checkpoints(b, s, m)
