# How DeepSeek-R1-Distill-Qwen-1.5B's release is read onto its program: as
# Qwen 2.5's, whose graph it is.

load("./qwen25.star", qwen25 = "checkpoints")

def checkpoints(b, s, m):
    return qwen25(b, s, m)
