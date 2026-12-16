# Driver regression gate

A driver answers as the built-in compat inferlets it replaced did.
`compare.py` records a fixed set of requests' replies from a server; two
recordings, one from compat and one from the driver, diff to nothing. pie no
longer has compat: its recordings are those of a build from before it went
(with no driver bound, that build ran it on every API route).

```sh
# compat (an older build) twice, then the driver, each on its own fresh server
PIE_DRIVER=none   PIE_E2E_RECORD=/tmp/compat1.jsonl bash scripts/ci/driver-e2e.sh  # the older build
PIE_DRIVER=none   PIE_E2E_RECORD=/tmp/compat2.jsonl bash scripts/ci/driver-e2e.sh  # the older build
PIE_DRIVER=chatml PIE_E2E_RECORD=/tmp/chatml.jsonl  bash scripts/ci/driver-e2e.sh
python3 tests/drivers/compare.py gate /tmp/compat1.jsonl /tmp/compat2.jsonl /tmp/chatml.jsonl
```

`scripts/ci/driver-e2e.sh` also runs `tests/builtins/test_compat.py`
against the server it starts.

What is normalized, and only that: the ids built on the process's short id
(`chatcmpl-…`, `cmpl-…`, `resp_…`, `msg_…`, `call_…`, `toolu_…`, `rs_…`,
Gemini's `responseId`) and `created` / `created_at`. Everything else —
text, token ids, logprobs, usage, finish reasons, frame order — must match
byte for byte, so the requests are seeded (or greedy) wherever their API
takes a seed. The Anthropic API takes none: its non-streamed case samples
unseeded on both sides and is reported as an expected difference.

compat does not answer every case alike run to run: with the same build,
the same seeds and the cache isolated, the device's numerics still sway
near-tied tokens apart now and then (greedy ones too, and long generations
most). So the gate records compat at least twice: a case the recordings differ
on is reported *unstable* (listed each time, not a failure), and only the
stable cases are compared with the driver, byte for byte. Below 75% stable
cases it warns that the gate compares little. The Anthropic case, which
takes no seed, is always unstable. A near-tie can agree twice by chance
(`chat_greedy` on an RTX PRO 4500 went either way over eight compat runs,
about 3 to 5), so a gate that fails on such a case is worth a third
recording before it is read as the driver's: `gate` takes any number of
compat recordings before the driver's.

Pictures: the `image_*` cases send a small inline PNG the way each API
does (compat's Gemini route refuses pictures with a 400; the driver must
answer alike).

Continuation: the `+continued` cases launch a streamed case raw through
`/v1/generate`, as the gateway launches it (`continuable`, every frame
naming the tokens it covers), then launch it again with the
`continuation` the gateway would send had the worker been lost after 1
frame and after half of them. A resumed run prefills what was kept in one
pass, so it need not reproduce the first run's near-tied tokens; what is
compared is the driver's resumption against compat's, frame for frame.

`compare.py bench BASE_URL OUT.json` (or `PIE_E2E_BENCH=OUT.json`) times
greedy generation one request at a time with `speculative` on and off. A
Time with the daemons built `--release` (`PIE_E2E_RELEASE=1`): a debug
host's per-call cost swamps what is measured. A
deployment drafts only with a block drafter (DFlash, DSpark); Qwen 3.5's
`mtp` deployments have none, so there the two match.

Each case runs in its own tenant (`x-plex-tenant: compare-<case>`): the
prefix cache is per tenant, and a reply computed over cached rows can draw
other tokens than one computed whole, so a case must not depend on what
ran before it.

The comparison is meaningful on one machine, one model, one build of the
host: the same seeds on another GPU or kernel build may draw other tokens
on both sides alike.

## Newlines between the reasoning and a held answer

A `response_format` past a thinking block holds the answer from the token
after `</think>`. DeepSeek-R1 writes two newlines there, so its driver allows
up to two before the grammar takes hold, and drops them. On
R1-Distill-Qwen-1.5B, 10 seeds each of an object, an integer and a patterned
string, without the newlines and with them:

| | valid | right object | integer ran on |
|---|---|---|---|
| none allowed | 18 of 30 | 4 of 10 | 9 of 10 |
| two allowed | 26 of 30 | 7 of 10 | 3 of 10 |

Qwen 3.5 writes them too, but the chatml driver allows none: on
Qwen3.5-0.8B, 40 seeds each, integers that ran on to the length limit went
from 1 to 15 and valid ones from 34 to 17, for 27 right objects to 29.

## The latent driver

`latent.py` holds `drivers/latent` (OpenAI `/v1/images/generations`) to
`examples/text-to-media` on a server that has both installed, each launched
raw:

    PIE_DRIVER=none PIE_E2E_SUITE=0 PIE_E2E_RELEASE=1 \
    PIE_E2E_ARTIFACT=~/.cache/pie-e2e/bfl--FLUX.2-klein-4B.cuda.zt \
    PIE_E2E_INSTALL="latent=drivers/target/wasm32-wasip3/release/latent.wasm text-to-media=examples/target/wasm32-wasip3/release/text_to_media.wasm" \
    PIE_E2E_PROBE='uv run -q --with pillow --with numpy python3 tests/drivers/latent.py' \
    bash scripts/ci/driver-e2e.sh

A picture is not byte-reproducible, so the gate's tolerance comes from
text-to-media itself: five runs, each its own tenant, and their worst pair
(mean |Δ|, PSNR) is the bound; every driver/text-to-media pair must keep
mean |Δ| ≤ worst × 1.5 and PSNR ≥ worst − 1 dB, and text-to-media at seed + 1
must fall outside it. What is exact is checked exactly: with `trace: true`
both return what they handed the host (the latent's shape, each picture's
seed, timesteps and sigmas as f32 bits, guidance, prompt tokens, what the
denoiser reads, every pass in order), which must be the same bytes. Then the
reply's shape and refusals, and timing alternated (ABAB).

A fresh server's first launches compute differently from later ones (on
FLUX.2-klein-4B, an RTX PRO 4500: mean |Δ| 6–11 between the first two runs
and the rest, 0.7 between the fourth and fifth, the same numbers on every
fresh server), so the bound is drawn over runs that include a cold one.
