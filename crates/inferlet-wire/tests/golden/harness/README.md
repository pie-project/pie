# Golden harness

How `../*.expected.json` were made. These files are not compiled with
`inferlet-wire`; they exist so the goldens can be regenerated.

The expected values are not hand-written. They are what the compat
inferlets (`crates/builtins/inferlets/{compat, compat-openai,
compat-anthropic, compat-gemini}`) answer, produced by running each
adapter's own `main` natively with only its host boundary stubbed:

- `compat::run` replays the scenario's scripted events and outcome per
  choice (`harness.rs`), instead of generating;
- `session::send` is captured as the frame list;
- `model::name`, `model::decode`, `chat::prefix().len()`,
  `runtime::instance_id` and the Anthropic prompt length come from the
  scenario.

Everything else (parsing, validation, routing, the streamed frames' order
and shape, the bodies, the errors) is the compat code as it stands.

## Regenerate

```sh
python3 scenarios.py                      # writes ../*.scenario.json
python3 setup.py /tmp/wire-golden         # a stubbed copy of the compat workspace
cd /tmp/wire-golden
GOLDEN_DIR=<repo>/crates/inferlet-wire/tests/golden \
  cargo test --target x86_64-unknown-linux-gnu golden   # writes ../*.expected.json
cargo test -p inferlet-wire --test golden               # from the repo
```

`setup.py` refuses a work directory inside the repo, and the repo's compat
crates are never modified.

## Once compat is deleted

The goldens can no longer be regenerated: they become the frozen record of
compat's output. A new scenario then needs its expected file written from
a reviewed run of the replacement, not from this harness.
