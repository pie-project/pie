# Driver regression gate

Until a driver replaces the built-in compat inferlets (Phase 6), it must
answer as they do. `compare.py` records a fixed set of requests' replies
from a server; two recordings, one from compat and one from the driver,
diff to nothing.

```sh
# compat (the built-ins) twice, then the driver, each on its own fresh server
PIE_DRIVER=none   PIE_E2E_RECORD=/tmp/compat1.jsonl bash scripts/ci/driver-e2e.sh
PIE_DRIVER=none   PIE_E2E_RECORD=/tmp/compat2.jsonl bash scripts/ci/driver-e2e.sh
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

`compare.py bench BASE_URL OUT.json` (or `PIE_E2E_BENCH=OUT.json`) times
greedy generation one request at a time with `speculative` on and off. A
deployment drafts only with a block drafter (DFlash, DSpark); Qwen 3.5's
`mtp` deployments have none, so there the two match.

Each case runs in its own tenant (`x-plex-tenant: compare-<case>`): the
prefix cache is per tenant, and a reply computed over cached rows can draw
other tokens than one computed whole, so a case must not depend on what
ran before it.

The comparison is meaningful on one machine, one model, one build of the
host: the same seeds on another GPU or kernel build may draw other tokens
on both sides alike.
