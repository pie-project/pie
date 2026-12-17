"""The golden for `esm_c_mini_embeds_as_the_release`: ESM++'s own modules
(Synthyra's `modeling_esm_plusplus.py`: `UnifiedTransformerBlock`,
`RegressionHead`) at esm-c-mini's width (`models/esm_c_mini.poem`), its
weights drawn by their pie names as the test draws them, over three lanes of
residues, each lane's own rows read out of the final hidden state.

    pip install torch einops "transformers==4.46.3"
    python esm_c_mini_embeddings.py <modeling_esm_plusplus.py> out.f32

The release's file is imported as a module, so what this draws is the
release's arithmetic and not a second reading of it. Only the pieces
`ESMplusplusForMaskedLM` composes are built (an embedding, the block stack,
its bias-free final norm and the sequence head), which keeps the generator
clear of the checkpoint loading and the attention backends.
"""
import enum
import importlib.util
import math
import struct
import sys
import types

import torch
from torch import nn

HID, HEADS, INTER, LAYERS, VOCAB = 256, 4, 512, 2, 64
# esm-c-mini's lanes of residues, as the test streams them.
LANES = [[0, 5, 7, 9, 11, 2], [0, 5, 32, 9, 32, 13, 2], [0, 32, 2]]


def fnv(name: str) -> int:
    h = 0xCBF29CE484222325
    for b in name.encode():
        h ^= b
        h = (h * 0x00000100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def units(name: str, count: int):
    seed = fnv(name)
    out = []
    for _ in range(count):
        seed = (seed * 6364136223846793005 + 1) & 0xFFFFFFFFFFFFFFFF
        out.append(float((seed >> 40) - (1 << 23)) / float(1 << 24))
    return out


def bf16(x: float) -> float:
    b = struct.unpack("<I", struct.pack("<f", x))[0]
    b = (b + 0x7FFF + ((b >> 16) & 1)) & 0xFFFF0000
    return struct.unpack("<f", struct.pack("<I", b))[0]


def plane(name: str, count: int, fan_in: int):
    u = units(name, count)
    if name.endswith("norm.w") or name.endswith("_ln.w"):
        return [bf16(1.0 + 0.5 * v) for v in u]
    s = math.sqrt(12.0 / fan_in)
    return [bf16(v * s) for v in u]


def mapping():
    """pie's parameter name for each of the release's tensors."""
    m = {
        "embed.weight": ("word_embed", VOCAB, HID),
        "transformer.norm.weight": ("final_norm.w", 1, HID),
        "sequence_head.0.weight": ("head.dense.w", HID, HID),
        "sequence_head.0.bias": ("head.dense.bias", 1, HID),
        "sequence_head.2.weight": ("head.norm.w", 1, HID),
        "sequence_head.2.bias": ("head.norm.bias", 1, HID),
        "sequence_head.3.weight": ("head.out.w", VOCAB, HID),
        "sequence_head.3.bias": ("head.out.bias", 1, VOCAB),
    }
    for l in range(LAYERS):
        h = f"transformer.blocks.{l}."
        p = f"layers.{l}."
        m[h + "attn.layernorm_qkv.0.weight"] = (p + "attn.norm.w", 1, HID)
        m[h + "attn.layernorm_qkv.0.bias"] = (p + "attn.norm.bias", 1, HID)
        m[h + "attn.layernorm_qkv.1.weight"] = (p + "attn.qkv", 3 * HID, HID)
        m[h + "attn.q_ln.weight"] = (p + "attn.q_ln.w", 1, HID)
        m[h + "attn.k_ln.weight"] = (p + "attn.k_ln.w", 1, HID)
        m[h + "attn.out_proj.weight"] = (p + "attn.o", HID, HID)
        m[h + "ffn.0.weight"] = (p + "ffn.norm.w", 1, HID)
        m[h + "ffn.0.bias"] = (p + "ffn.norm.bias", 1, HID)
        m[h + "ffn.1.weight"] = (p + "ffn.gate_up", 2 * INTER, HID)
        m[h + "ffn.3.weight"] = (p + "ffn.down", HID, INTER)
    return m


class Backend(str, enum.Enum):
    """The names of `fastplms.attention.AttentionBackend` the module compares."""

    EAGER = "eager"
    SDPA = "sdpa"
    FLEX = "flex_attention"
    KERNELS_FLASH = "kernels_flash_attention"

    @property
    def is_flash(self):
        return self is Backend.KERNELS_FLASH


def absent(name: str):
    """A name the module imports and this never reaches: calling it fails."""

    def call(*_args, **_kwargs):
        raise RuntimeError(f"the golden reached `{name}`, which is stubbed")

    return call


def release(path: str):
    """The release's module, imported from its own file. What it imports of
    its own package (attention kernels this does not use, pooling, sparse
    autoencoders) is stubbed, each stub failing if it is called."""
    stubs = {
        "fastplms.attention": (
            "BlockMask FlashPaddingLayout _get_flex_attention_fn _get_flex_block_mask "
            "flex_attention get_attention_mask get_flash_padding_layout "
            "kernels_flash_attention_func resolve_attention_backend_for_call"
        ),
        "fastplms.embeddings": "Pooler select_hidden_state_embeddings",
        "fastplms.models.ttt": "",
        "release.modeling_esm_plusplus_sae": "ESMplusplusSAELayer load_esmc_sae_layers",
    }
    for name in ["fastplms", "fastplms.models", "release"]:
        sys.modules[name] = types.ModuleType(name)
        sys.modules[name].__path__ = []
    for name, held in stubs.items():
        module = sys.modules[name] = types.ModuleType(name)
        for leaf in held.split():
            setattr(module, leaf, absent(leaf))
    attention = sys.modules["fastplms.attention"]
    attention.AttentionBackend = Backend
    attention.resolve_attention_backend = Backend
    for at, mixin in [
        ("fastplms.attention", "FastPLMsAttentionMixin"),
        ("fastplms.embeddings", "EmbeddingMixin"),
        ("fastplms.models.ttt", "FastPLMTestTimeTrainingMixin"),
    ]:
        setattr(sys.modules[at], mixin, type(mixin, (), {}))
    spec = importlib.util.spec_from_file_location("release.esm_plusplus", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def main(path: str, out_path: str):
    esm = release(path)
    torch.set_grad_enabled(False)
    model = nn.Module()
    model.embed = nn.Embedding(VOCAB, HID)
    model.blocks = nn.ModuleList(
        [
            esm.UnifiedTransformerBlock(
                d_model=HID,
                n_heads=HEADS,
                residue_scaling_factor=math.sqrt(LAYERS / 36),
                expansion_ratio=INTER / HID,
                attn_backend="sdpa",
            )
            for _ in range(LAYERS)
        ]
    )
    model.norm = nn.LayerNorm(HID, bias=False)
    model.sequence_head = esm.RegressionHead(HID, VOCAB)
    model.eval()

    # The release's own names, filled with what the test draws for pie's.
    state = {
        "embed.weight": model.embed.weight,
        "transformer.norm.weight": model.norm.weight,
    }
    for name, tensor in model.sequence_head.named_parameters():
        state["sequence_head." + name] = tensor
    for l, block in enumerate(model.blocks):
        for name, tensor in block.named_parameters():
            state[f"transformer.blocks.{l}." + name] = tensor
    for release_name, (pie_name, _rows, fan_in) in mapping().items():
        tensor = state.pop(release_name)
        values = plane(pie_name, tensor.numel(), fan_in)
        tensor.copy_(torch.tensor(values, dtype=torch.float32).view_as(tensor))
    assert not state, f"unfilled release tensors: {sorted(state)}"

    rows = []
    for ids in LANES:
        x = model.embed(torch.tensor([ids]))
        for block in model.blocks:
            x, _, _ = block(x, attention_mask_2d=torch.ones(1, len(ids), dtype=torch.bool))
        x = model.norm(x)
        rows.append(x[0].float())
    out = torch.cat(rows, dim=0).flatten().tolist()
    with open(out_path, "wb") as f:
        f.write(struct.pack(f"<{len(out)}f", *out))
    print(f"{len(out)} floats to {out_path}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
