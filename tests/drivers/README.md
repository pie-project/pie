# Driver regression gate

`compare.py` records a fixed set of requests' replies from a server, and
compares a driver under test against a known-good baseline.

```sh
# the baseline build, twice, then the driver under test, each on a fresh server
PIE_DRIVER=chatml PIE_E2E_RECORD=/tmp/base1.jsonl  bash scripts/ci/driver-e2e.sh
PIE_DRIVER=chatml PIE_E2E_RECORD=/tmp/base2.jsonl  bash scripts/ci/driver-e2e.sh
PIE_DRIVER=chatml PIE_E2E_RECORD=/tmp/chatml.jsonl bash scripts/ci/driver-e2e.sh
python3 tests/drivers/compare.py gate /tmp/base1.jsonl /tmp/base2.jsonl /tmp/chatml.jsonl
```

- Only ids and timestamps are normalized; everything else must match byte for
  byte, so requests are seeded or greedy.
- Cases the baseline recordings disagree on are reported *unstable* and
  skipped (near-tied tokens can flip run to run). If a stable case fails,
  record the baseline a third time before blaming the driver; `gate` takes
  any number of baselines.
- Each case runs in its own tenant, so the prefix cache cannot leak between
  cases.
- Results hold for one machine, model and build only.

`compare.py bench BASE_URL OUT.json` (or `PIE_E2E_BENCH=OUT.json`) times
greedy generation with `speculative` on and off; build with
`PIE_E2E_RELEASE=1`.

## Latent driver

`latent.py` compares `drivers/latent` with `examples/text-to-media` on one
server:

    PIE_DRIVER=none PIE_E2E_SUITE=0 PIE_E2E_RELEASE=1 \
    PIE_E2E_ARTIFACT=~/.cache/pie-e2e/bfl--FLUX.2-klein-4B.cuda.zt \
    PIE_E2E_INSTALL="latent=drivers/target/wasm32-wasip3/release/latent.wasm text-to-media=examples/target/wasm32-wasip3/release/text_to_media.wasm" \
    PIE_E2E_PROBE='uv run -q --with pillow --with numpy python3 tests/drivers/latent.py' \
    bash scripts/ci/driver-e2e.sh

Pictures are compared within a tolerance taken from five text-to-media runs;
what the two hand the host (`trace: true`) must match exactly.
