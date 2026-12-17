# What a GGUF release needs read as a program declares its weights:
# llama.cpp's converters store some tensors in orders of their own.

def v_head_order(prefix, heads, width, k_heads, rep):
    """The rows taking a v-head-indexed tensor from llama.cpp's tiled order
    (ggml's broadcast) to the blocks the scan pairs by, past `prefix` rows
    kept as they are."""
    idx = list(range(prefix))
    for p in range(heads):
        base = prefix + ((p % rep) * k_heads + p // rep) * width
        idx.extend(range(base, base + width))
    return idx
