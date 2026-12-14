# Driver regression gate

Until a driver replaces the built-in compat inferlets (Phase 6), it must
answer as they do. `compare.py` records a fixed set of requests' replies
from a server; two recordings, one from compat and one from the driver,
diff to nothing.

```sh
# compat (the built-ins), then the driver, each on its own fresh server
PIE_DRIVER=none   PIE_E2E_RECORD=/tmp/compat.jsonl bash scripts/ci/driver-e2e.sh
PIE_DRIVER=chatml PIE_E2E_RECORD=/tmp/chatml.jsonl bash scripts/ci/driver-e2e.sh
python3 tests/drivers/compare.py diff /tmp/compat.jsonl /tmp/chatml.jsonl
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

Each case runs in its own tenant (`x-plex-tenant: compare-<case>`): the
prefix cache is per tenant, and a reply computed over cached rows can draw
other tokens than one computed whole, so a case must not depend on what
ran before it.

The comparison is meaningful on one machine, one model, one build of the
host: the same seeds on another GPU or kernel build may draw other tokens
on both sides alike.
