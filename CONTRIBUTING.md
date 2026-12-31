# Contributing

- Questions and feature ideas: [Discord](https://discord.gg/R62Udyzum).
- Using an LLM to prepare a contribution? Follow the Rust project's
  [LLM usage policy](https://forge.rust-lang.org/policies/llm-usage.html).

## Commit & Pull Request Messages

`pie` follows the subsystem-prefix convention used across Rust and systems
projects. Pull requests are squash-merged into `main`, so the PR title and
description become the commit message on `main`.

### Format

```text
<scope>: <imperative summary>

Optional concise body explaining what changed and why.
```

- **Scope**: Use a concise lowercase subsystem name (for example: `runtime`,
  `metal`, `cuda`, `vulkan`, `wgpu`, `cerebras`, `shard`, `poem`, `importers`,
  `models`, `checkpoint`, `server`, `cluster`, `drivers`, `cli`,
  `chat-template`, `catalog`, `ci`, `tests`, `docs`, `workspace`, `packages`,
  `tools`). Up to two comma-separated scopes are allowed when tightly coupled
  (e.g., `runtime, shard: ...`). Omit the scope prefix for repository-wide or
  release-wide changes, starting with a capitalized imperative verb.
- **Length**: Keep PR titles within **64 characters** (72 characters max
  including the ` (#NNNN)` suffix added on merge).
- **Style**:
  - Use the **imperative mood** (`fix`, `add`, `remove`, `prevent`, `support`,
    `simplify`, `optimize`).
  - Use plain, direct technical English. Avoid metaphorical or literary
    phrasing.
  - Do not end the title with a period `.`.
  - Do not include `(#NNNN)` in PR titles.
- **Body**: Leave a blank line after the title, then state **what** changed
  and **why** in brief prose or a bullet list. Skip the body if the title is
  completely self-explanatory.

### Examples

Good:

```text
shard: preserve cached prefix bytes on host reload
metal: tile dense vision attention
runtime, shard: wait for KV copies before reusing source pages
Prepare pie 0.7.0 with simplified poem and backend fixes
```

Avoid:

```text
shard: a kept prefix keeps its bytes as it comes back from the host.
fix(backend-metal): tiled vision attention (#1900)
```
