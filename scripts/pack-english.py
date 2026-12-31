#!/usr/bin/env python3
"""Packs misaki's English words of one accent, and the small network that reads
those they do not hold, into a file `drivers/english` reads:
`pack-english.py <gold.json> <silver.json> <network folder> <out>`, the folder
that of `PeterReid/graphemes_to_phonemes_en_us` (or `_gb`).

Little-endian: the bytes of the phonemes' alphabet, the words, the bytes of
them, the bytes of the network's letters and of its phonemes (u32 each); the
alphabet; where each 16th word begins (u32); the words sorted, each the bytes
it shares with the one before it (none where it begins a block) and its own (u8
each), its own, then 128 where it is a gold one more than the count of what it
is said as (u8), and that: a phoneme by its place in the alphabet, a reading of
one part of speech after 128 and the part's place in PARTS; the network's
letters and phonemes, a character an id; and its weights in f16, by TENSORS."""
import json
import pathlib
import struct
import sys

PARTS = ["NOUN", "VERB", "ADJ", "ADV", "None", "VBD", "VBN", "VBP", "DT"]
SIDE = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.out_proj", "self_attn_layer_norm"]
CROSS = [name.replace("self_attn", "encoder_attn") for name in SIDE]
ENDS = ["fc1", "fc2", "final_layer_norm"]
TENSORS = ["model.shared.weight", "final_logits_bias"] + [
    f"model.{side}.{name}"
    for side, parts in (("encoder", SIDE + ENDS), ("decoder", SIDE + CROSS + ENDS))
    for name in ["embed_positions.weight"]
    + [f"{part}.{leaf}" for part in ["layernorm_embedding"] + [f"layers.0.{p}" for p in parts] for leaf in ("weight", "bias")]
]


def words(gold_at, silver_at):
    gold, silver = (json.loads(pathlib.Path(at).read_text("utf-8")) for at in (gold_at, silver_at))
    held = {word: (1, said) for word, said in gold.items()}
    held |= {word: (0, said) for word, said in silver.items() if word not in held}
    held = {word: (g, said if isinstance(said, dict) else {"DEFAULT": said}) for word, (g, said) in held.items()}
    alphabet = "".join(sorted({c for _, said in held.values() for part in said.values() for c in part or ""}))
    blocks, text, last = [], bytearray(), b""
    for at, word in enumerate(sorted(held, key=str.encode)):
        gold, said = held[word]
        own, shared = word.encode(), 0
        if at % 16 == 0:
            blocks.append(len(text))
        else:
            while shared < min(len(own), len(last)) and own[shared] == last[shared]:
                shared += 1
        spelled = bytes(alphabet.index(c) for c in said["DEFAULT"] or "")
        for place, part in enumerate(PARTS):
            if part in said:
                spelled += bytes([128 + place]) + bytes(alphabet.index(c) for c in said[part] or "")
        assert len(spelled) < 128 and set(said) <= {"DEFAULT", *PARTS}, word
        text += bytes([shared, len(own) - shared]) + own[shared:] + bytes([gold << 7 | len(spelled)]) + spelled
        last = own
    return alphabet.encode(), len(held), blocks, bytes(text)


def network(folder):
    folder = pathlib.Path(folder)
    config = json.loads((folder / "config.json").read_text("utf-8"))
    packed = (folder / "model.safetensors").read_bytes()
    size = struct.unpack_from("<Q", packed)[0]
    header = json.loads(packed[8 : 8 + size])
    weights = bytearray()
    for name in TENSORS:
        tensor = header[name]
        assert tensor["dtype"] == "F32", name
        start, end = tensor["data_offsets"]
        values = struct.unpack_from(f"<{(end - start) // 4}f", packed, 8 + size + start)
        weights += struct.pack(f"<{len(values)}e", *values)
    assert set(TENSORS) == set(header) - {"__metadata__"}
    return config["grapheme_chars"].encode(), config["phoneme_chars"].encode(), bytes(weights)


def main(gold_at, silver_at, folder, out_at):
    alphabet, count, blocks, text = words(gold_at, silver_at)
    letters, phonemes, weights = network(folder)
    counts = struct.pack("<5I", len(alphabet), count, len(text), len(letters), len(phonemes))
    out = counts + alphabet + struct.pack(f"<{len(blocks)}I", *blocks) + text + letters + phonemes + weights
    pathlib.Path(out_at).write_bytes(out)
    print(f"{count} words, {len(out)} bytes")


main(*sys.argv[1:])
