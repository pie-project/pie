"""The golden for `esm_2_mini_embeds_as_transformers`: transformers'
`EsmModel` at the test's ESM-2 miniature width (its `MINI`), its weights drawn
by their pie names as the test draws them, over three lanes of residues (none
masked, two masked, one masked of three rows), each lane's own rows read out
of its `last_hidden_state`.

    pip install "transformers==4.46.3" torch
    python esm_2_mini_embeddings.py esm_2_mini_embeddings.f32 lanes.json
"""
import json, struct, sys, math
import torch
from transformers import EsmConfig
from transformers.models.esm.modeling_esm import EsmModel

HID, HEADS, INTER, LAYERS, VOCAB = 256, 4, 512, 2, 33

def fnv(name: str) -> int:
    h = 0xcbf29ce484222325
    for b in name.encode():
        h ^= b
        h = (h * 0x00000100000001b3) & 0xFFFFFFFFFFFFFFFF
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
    b = (b + 0x7fff + ((b >> 16) & 1)) & 0xffff0000
    return struct.unpack("<f", struct.pack("<I", b))[0]

def plane(name: str, count: int, fan_in: int):
    u = units(name, count)
    if name.endswith("norm.w") or name.endswith("_norm.w"):
        return [bf16(1.0 + 0.5 * v) for v in u]
    s = math.sqrt(12.0 / fan_in)
    return [bf16(v * s) for v in u]

# pie's parameter names for each of the release's tensors.
def mapping():
    m = {
        "embeddings.word_embeddings.weight": ("word_embed", VOCAB, HID),
        "encoder.emb_layer_norm_after.weight": ("final_norm.w", 1, HID),
        "encoder.emb_layer_norm_after.bias": ("final_norm.bias", 1, HID),
    }
    for l in range(LAYERS):
        h = f"encoder.layer.{l}."
        p = f"layers.{l}."
        m[h + "attention.LayerNorm.weight"] = (p + "attn_norm.w", 1, HID)
        m[h + "attention.LayerNorm.bias"] = (p + "attn_norm.bias", 1, HID)
        for leaf, pleaf in (("attention.self.query", "attn.q"), ("attention.self.key", "attn.k"),
                            ("attention.self.value", "attn.v"), ("attention.output.dense", "attn.o")):
            m[h + leaf + ".weight"] = (p + pleaf + ".w", HID, HID)
            m[h + leaf + ".bias"] = (p + pleaf + ".bias", 1, HID)
        m[h + "LayerNorm.weight"] = (p + "ffn_norm.w", 1, HID)
        m[h + "LayerNorm.bias"] = (p + "ffn_norm.bias", 1, HID)
        m[h + "intermediate.dense.weight"] = (p + "fc1.w", INTER, HID)
        m[h + "intermediate.dense.bias"] = (p + "fc1.bias", 1, INTER)
        m[h + "output.dense.weight"] = (p + "fc2.w", HID, INTER)
        m[h + "output.dense.bias"] = (p + "fc2.bias", 1, HID)
    return m

def main(out_path, names_path):
    cfg = EsmConfig(
        vocab_size=VOCAB, hidden_size=HID, num_hidden_layers=LAYERS,
        num_attention_heads=HEADS, intermediate_size=INTER,
        position_embedding_type="rotary", token_dropout=True,
        mask_token_id=32, pad_token_id=1, emb_layer_norm_before=False,
        layer_norm_eps=1e-5, max_position_embeddings=1026, add_pooling_layer=False,
    )
    model = EsmModel(cfg, add_pooling_layer=False).eval()
    m = mapping()
    state = {}
    for hf, (pie, rows, cols) in m.items():
        vals = plane(pie, rows * cols, cols)
        t = torch.tensor(vals, dtype=torch.float32)
        state[hf] = t.reshape(rows, cols) if rows > 1 else t.reshape(cols)
    missing = [k for k in model.state_dict() if k not in state and "rotary" not in k and "position_ids" not in k and "contact_head" not in k and "position_embeddings" not in k]
    assert not missing, missing
    model.load_state_dict(state, strict=False)
    lanes = [
        [0, 5, 7, 9, 11, 2],
        [0, 5, 32, 9, 32, 13, 2],
        [0, 32, 2],
    ]
    width = max(len(l) for l in lanes)
    ids = torch.tensor([l + [1] * (width - len(l)) for l in lanes])
    mask = torch.tensor([[1] * len(l) + [0] * (width - len(l)) for l in lanes])
    with torch.no_grad():
        h = model(input_ids=ids, attention_mask=mask).last_hidden_state
    rows = []
    for i, l in enumerate(lanes):
        rows.extend(h[i, : len(l)].flatten().tolist())
    with open(out_path, "wb") as f:
        for v in rows:
            f.write(struct.pack("<f", v))
    json.dump({"lanes": lanes, "names": sorted(p for p, _, _ in m.values())},
              open(names_path, "w"), indent=1)
    print("rows", sum(len(l) for l in lanes), "width", HID)

main(sys.argv[1], sys.argv[2])
