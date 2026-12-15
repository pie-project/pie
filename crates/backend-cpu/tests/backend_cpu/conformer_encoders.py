"""Golden rows for the FastConformer miniatures, a family's `audio.encode`
hidden rows and then its `audio.conv` features: transformers' own `ParakeetEncoder` (Parakeet's projections unbiased, Cohere
Transcribe's biased) and `NemotronAsrStreamingEncoder` (its own chunked mask,
then Nemotron 3.5's prompt projector) in torch float64, each clip alone; the
encoder reads the test's rows, not its subsampling's. The weights and rows are
drawn by name as the Rust test draws them. The attention is `sdpa`, HF's
default: Nemotron's reads its mask as booleans, which `eager` does not give
it (it then masks the rows the window holds). transformers 5.27.1, torch 2.15:

    python conformer_encoders.py conformer_encoders.f32
"""
import sys

import numpy as np
import torch
from transformers import NemotronAsrStreamingEncoderConfig, ParakeetEncoderConfig
from transformers.models.nemotron_asr_streaming.modeling_nemotron_asr_streaming import NemotronAsrStreamingEncoder
from transformers.models.parakeet.modeling_parakeet import ParakeetEncoder

ENC, HIDDEN, FFN, LAYERS, HEADS = 256, 256, 512, 2, 4
PROMPT_FFN = 128
CLIPS = [13, 75]
MEL, CONV_CH = 128, 64
FRAMES = [40, 24]
BANDS = {"parakeet": 16, "nemotron": 17, "cohere": 16}


def units(name, count):
    seed = 0xCBF29CE484222325
    for byte in name.encode():
        seed = ((seed ^ byte) * 0x100000001B3) % (1 << 64)
    # a block of draws one by one, then each block from the one before it
    mul, inc, block = 1, 0, np.empty(4096, dtype=np.uint64)
    for i in range(4096):
        seed = (seed * 6364136223846793005 + 1) % (1 << 64)
        block[i] = seed
        mul, inc = mul * 6364136223846793005 % (1 << 64), (inc * 6364136223846793005 + 1) % (1 << 64)
    blocks = [block]
    while len(blocks) * 4096 < count:
        blocks.append(blocks[-1] * np.uint64(mul) + np.uint64(inc))
    seeds = np.concatenate(blocks)[:count]
    return ((seeds >> np.uint64(40)).astype(np.int64) - (1 << 23)).astype(np.float32) / np.float32(1 << 24)


def bf16(x):
    bits = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32).astype(np.uint64)
    return ((bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000).astype(np.uint32).view(np.float32)


def drawn(name, *shape):
    """As the Rust test's `drawn`: every weight bf16, the attention's biases f32."""
    u = units(name, int(np.prod(shape)))
    if name.endswith(("bias_u", "bias_v")):
        return torch.from_numpy(u.reshape(shape).copy()).double()
    elif len(shape) == 1 and name.endswith(("norm.w", "bn_weight", "bn_rstd")):
        w = np.float32(1.0) + np.float32(0.5) * u
    elif len(shape) == 1:
        w = u * np.float32(0.5)
    elif name.endswith("rel_k"):
        w = u * np.sqrt(np.float32(192.0) / np.float32(shape[-1]))
    else:
        w = u * np.sqrt(np.float32(12.0) / np.float32(shape[-1]))
    return torch.from_numpy(bf16(w).reshape(shape).copy()).double()


def linear(sd, hf, name, out, inp, biased, conv=False):
    w = drawn(name + ".w" if biased else name, out, inp)
    sd[hf + ".weight"] = w[:, :, None] if conv else w
    if biased:
        sd[hf + ".bias"] = drawn(name + ".bias", out)


def encoder(kind):
    biased = kind == "cohere"
    common = dict(
        hidden_size=ENC, num_attention_heads=HEADS, num_key_value_heads=HEADS, intermediate_size=FFN,
        num_hidden_layers=LAYERS, conv_kernel_size=9, subsampling_conv_channels=CONV_CH, num_mel_bins=MEL, scale_input=False,
        attention_bias=biased, convolution_bias=biased, attn_implementation="sdpa",
    )
    if kind == "nemotron":
        model = NemotronAsrStreamingEncoder(NemotronAsrStreamingEncoderConfig(**common, sliding_window=57, default_num_lookahead_tokens=3))
    else:
        model = ParakeetEncoder(ParakeetEncoderConfig(**common))
    sd = {}
    for i in range(LAYERS):
        at, hf = f"encoder.layers.{i}.", f"layers.{i}."
        for ours, theirs in [
            ("ff1.norm", "norm_feed_forward1"), ("norm_attn", "norm_self_att"), ("conv.norm", "norm_conv"),
            ("ff2.norm", "norm_feed_forward2"), ("norm_out", "norm_out"),
        ] + ([("conv.conv_norm", "conv.norm")] if kind == "nemotron" else []):
            sd[hf + theirs + ".weight"] = drawn(at + ours + ".w", ENC)
            sd[hf + theirs + ".bias"] = drawn(at + ours + ".bias", ENC)
        for ours, theirs in [("ff1", "feed_forward1"), ("ff2", "feed_forward2")]:
            linear(sd, hf + theirs + ".linear1", at + ours + ".linear1", FFN, ENC, biased)
            linear(sd, hf + theirs + ".linear2", at + ours + ".linear2", ENC, FFN, biased)
        for ours, theirs in [("q", "q_proj"), ("k", "k_proj"), ("v", "v_proj"), ("out", "o_proj")]:
            linear(sd, hf + "self_attn." + theirs, at + ours, ENC, ENC, biased)
        sd[hf + "self_attn.relative_k_proj.weight"] = drawn(at + "rel_k", ENC, ENC)
        for bias in ["bias_u", "bias_v"]:
            sd[hf + "self_attn." + bias] = drawn(at + bias, HEADS, ENC // HEADS)
        linear(sd, hf + "conv.pointwise_conv1", at + "conv.pw1", 2 * ENC, ENC, biased, conv=True)
        linear(sd, hf + "conv.pointwise_conv2", at + "conv.pw2", ENC, ENC, biased, conv=True)
        sd[hf + "conv.depthwise_conv.weight"] = drawn(at + "conv.dw.w", ENC, 9)[:, None]
        if biased:
            sd[hf + "conv.depthwise_conv.bias"] = drawn(at + "conv.dw.bias", ENC)
        if kind != "nemotron":
            sd[hf + "conv.norm.weight"] = drawn(at + "conv.bn_weight", ENC)
            sd[hf + "conv.norm.bias"] = drawn(at + "conv.bn_bias", ENC)
            sd[hf + "conv.norm.running_mean"] = drawn(at + "conv.bn_mean", ENC)
            sd[hf + "conv.norm.running_var"] = drawn(at + "conv.bn_rstd", ENC) ** -2 - 1e-5
    # The subsampler's kernels: the program's taps are bands by frames, HF's
    # frames by bands.
    if kind == "nemotron":
        convs = ["conv_in", "dw0", "pw0", "dw1", "pw1"]
        stems = ["conv_in", "layers.0.depthwise_conv", "layers.0.pointwise_conv", "layers.1.depthwise_conv", "layers.1.pointwise_conv"]
    else:
        convs = ["conv0", "conv2", "conv3", "conv5", "conv6"] if biased else ["conv0", "dw0", "pw0", "dw1", "pw1"]
        stems = [f"layers.{i}" for i in [0, 2, 3, 5, 6]]
    for i, (ours, theirs) in enumerate(zip(convs, stems)):
        if i in (2, 4):
            w = drawn(f"conv.{ours}.w", CONV_CH, CONV_CH)[:, :, None, None]
        else:
            w = drawn(f"conv.{ours}.w", CONV_CH, 9).reshape(CONV_CH, 1, 3, 3).transpose(2, 3)
        sd[f"subsampling.{theirs}.weight"] = w.contiguous()
        sd[f"subsampling.{theirs}.bias"] = drawn(f"conv.{ours}.bias", CONV_CH)
    linear(sd, "subsampling.linear", "conv.out", ENC, CONV_CH * BANDS[kind], True)
    missing, unexpected = model.double().load_state_dict(sd, strict=False)
    assert not unexpected, unexpected
    left = [k for k in missing if not k.endswith("num_batches_tracked")]
    assert not left, left

    class Passed(torch.nn.Module):
        def forward(self, x, *_, **__):
            return x.clone()

    subsampling, model.subsampling = model.subsampling, Passed()
    return model.eval(), subsampling.eval()


def hidden(kind, model, rows):
    y = model(rows[None]).last_hidden_state[0]
    if kind == "nemotron":
        p = "encoder.prompt."
        y = y @ drawn(p + "linear_1", PROMPT_FFN, ENC).T + drawn(p + "bias_1", PROMPT_FFN) + drawn(p + "prompt_1", PROMPT_FFN)
        y = torch.relu(y) @ drawn(p + "linear_2.w", ENC, PROMPT_FFN).T + drawn(p + "linear_2.bias", ENC)
    return y @ drawn("encoder.proj.w", HIDDEN, ENC).T + drawn("encoder.proj.bias", HIDDEN)


def inputs(name, count):
    x = units(name, count) * np.float32(4.0)
    return (x.view(np.uint32) & np.uint32(0xFFFF0000)).view(np.float32)


x = inputs("input.rows", sum(CLIPS) * ENC).reshape(-1, ENC)
mel = inputs("input.mel", sum(FRAMES) * MEL)
out = []
with torch.no_grad():
    for kind in ["parakeet", "nemotron", "cohere"]:
        model, subsampling = encoder(kind)
        at = 0
        for n in CLIPS:
            out.append(hidden(kind, model, torch.from_numpy(x[at : at + n].copy()).double()).numpy())
            at += n
        at = 0
        for n in FRAMES:
            bands = mel[at : at + n * MEL].reshape(MEL, n)
            out.append(subsampling(torch.from_numpy(bands.T.copy()).double()[None])[0].numpy())
            print(kind, n, "frames", out[-1].shape)
            at += n * MEL
gold = np.concatenate(out).astype(np.float32)
assert gold.shape[1] == HIDDEN == ENC and np.isfinite(gold).all()
gold.tofile(sys.argv[1])
print("wrote", gold.shape, gold[0, :3])
