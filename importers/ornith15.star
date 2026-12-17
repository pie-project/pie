# How a release of the Ornith 1.5 family is read onto the program
# `models/ornith15.poem` makes: as Qwen 3.5's are (`qwen35.star`).

load("./qwen35.star", qwen35_checkpoints = "checkpoints")

def checkpoints(b, s, m):
    """The formats a Ornith 1.5 release is read in, onto the model `m`."""
    return qwen35_checkpoints(b, s, m)
