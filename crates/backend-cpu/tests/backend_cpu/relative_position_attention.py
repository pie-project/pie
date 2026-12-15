"""Golden values for `attn.rel_pos`: HF Parakeet's relative-position attention
(modeling_parakeet.ParakeetEncoderAttention, its rel_shift and sinusoids) in
torch float64, over inputs drawn by the LCG the Rust test draws by."""
import sys, struct
import numpy as np
import torch

H, D_HEAD = 2, 96
C = H * D_HEAD
CLIPS = [13, 30]
N = sum(CLIPS)
BASE = 10000.0
SCALE = np.float32(1.0 / np.sqrt(np.float32(D_HEAD)))

class Lcg:
    def __init__(self, seed): self.s = seed
    def unit(self):
        self.s = (self.s * 6364136223846793005 + 1442695040888963407) % (1 << 64)
        # as Rust draws it: the u64 rounded to f32, then f32 arithmetic
        return np.float32(self.s >> 33) / np.float32(1 << 31) - np.float32(0.5)

def bf16(v):
    b = np.array([v], dtype=np.float32).view(np.uint32)[0]
    b = (int(b) + 0x7FFF + ((int(b) >> 16) & 1)) & 0xFFFF0000
    return np.array([b], dtype=np.uint32).view(np.float32)[0]

rng = Lcg(0x05E1_FA77)
x = np.array([bf16(rng.unit() * np.float32(2.0)) for _ in range(N * 3 * C)], dtype=np.float32).reshape(N, 3 * C)
w = np.array([bf16(rng.unit() * np.float32(0.2)) for _ in range(C * C)], dtype=np.float32).reshape(C, C)
bu = np.array([rng.unit() * np.float32(0.5) for _ in range(C)], dtype=np.float32).reshape(H, D_HEAD)
bv = np.array([rng.unit() * np.float32(0.5) for _ in range(C)], dtype=np.float32).reshape(H, D_HEAD)

def rel_shift(t):
    b, h, qlen, pos_len = t.shape
    t = torch.nn.functional.pad(t, pad=(1, 0))
    t = t.view(b, h, -1, qlen)
    return t[:, :, 1:].view(b, h, qlen, pos_len)

def hf_attention(q, k, v, chunks):
    # q, k, v: [T, C] float64 (bf16-exact values)
    T = q.shape[0]
    inv_freq = 1.0 / (BASE ** (torch.arange(0, C, 2, dtype=torch.int64).float() / C))  # f32, as HF
    pos = torch.arange(T - 1, -T, -1).float()
    freqs = pos[:, None] * inv_freq[None, :]  # f32 angle, as HF
    pe = torch.stack([freqs.double().sin(), freqs.double().cos()], dim=-1).reshape(2 * T - 1, C)
    rel_k = pe @ torch.from_numpy(w).double().T  # relative_k_proj, no bias
    qh = q.view(1, T, H, D_HEAD).transpose(1, 2)
    kh = k.view(1, T, H, D_HEAD).transpose(1, 2)
    vh = v.view(1, T, H, D_HEAD).transpose(1, 2)
    q_u = qh + torch.from_numpy(bu).double().view(1, H, 1, D_HEAD)
    q_v = qh + torch.from_numpy(bv).double().view(1, H, 1, D_HEAD)
    rk = rel_k.view(1, -1, H, D_HEAD)
    bd = q_v @ rk.permute(0, 2, 3, 1)
    bd = rel_shift(bd)[..., :T] * float(SCALE)
    ac = (q_u @ kh.transpose(-1, -2)) * float(SCALE)
    if chunks is not None:
        size, left = chunks
        ci = torch.arange(T) // size
        mask = (ci[None, :] <= ci[:, None]) & (ci[None, :] >= ci[:, None] - left)
        bd = bd.masked_fill(~mask, float("-inf"))
    att = torch.softmax(ac + bd, dim=-1)
    return (att @ vh).transpose(1, 2).reshape(T, C)

out = []
for chunks in [None, (4, 2)]:
    off = 0
    for n in CLIPS:
        xs = torch.from_numpy(x[off:off + n]).double()
        q, k, v = xs[:, :C], xs[:, C:2 * C], xs[:, 2 * C:]
        out.append(hf_attention(q, k, v, chunks).numpy())
        off += n
gold = np.concatenate(out).astype(np.float32)
assert gold.shape == (2 * N, C)
gold.tofile(sys.argv[1])
print("wrote", gold.shape, "first", gold[0, :4], "x0", x[0, :3], "w0", w[0, :3], "bu0", bu[0, :3])
