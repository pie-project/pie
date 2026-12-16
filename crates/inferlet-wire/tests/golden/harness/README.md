# Golden harness

How `../*.expected.json` were made. `scenarios.py` writes the scenarios;
it is not compiled with `inferlet-wire`.

The expected values are not hand-written. They are what the compat
inferlets (`compat`, `compat-openai`, `compat-anthropic`, `compat-gemini`,
once under `crates/builtins/inferlets`) answered, produced by running each
adapter's own `main` natively with only its host boundary stubbed:

- `compat::run` replays the scenario's scripted events and outcome per
  choice, instead of generating;
- `session::send` is captured as the frame list;
- `model::name`, `model::decode`, `chat::prefix().len()`,
  `runtime::instance_id` and the Anthropic prompt length come from the
  scenario.

Everything else (parsing, validation, routing, the streamed frames' order
and shape, the bodies, the errors) was the compat code as it stood.

## Since compat was deleted

The goldens can no longer be regenerated: they are the frozen record of
compat's output. A new scenario then needs its expected file written from
a reviewed run of the replacement, not from this harness.
