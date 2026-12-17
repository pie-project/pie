# How a release of Qwen 3.8 Flash Next is read onto its program: as Qwen
# 4's, whose graph it is.

load("./qwen4.star", qwen4 = "checkpoints")

def checkpoints(b, s, m):
    return qwen4(b, s, m)
