# Policies

Stock scheduling policies. Name one by file in the config; a path loads your
own. Build them into `share/pie/policies` with `scripts/build-policies.sh`.

## Worker: `[runtime] worker_policy`

Default `default.wasm`. All but `noop` also do what `default` does: a
finished process's cache stays on the device (its decoded tail evicted before
its prompt), and starts wait while the pools are full. Only `default` lets an
idle Metal worker give that cache back while other programs need the memory.
Hints are `x-plex-hint-<name>` request headers.

| Name | Order | Hints |
|---|---|---|
| `default` | first come, first served | |
| `deadline` | soonest due first | `deadline-ms` |
| `fair` | tenant with least running time first | |
| `priority` | larger priority first (default 0) | `priority` |
| `keep-session` | keeps a finished session's latest-turn KV above the rest, then drops it | `keep-ms` |
| `noop` | writes nothing | |

## Cluster: `cluster_policies` in `pie-controller`'s config

Default `["default-cluster.wasm"]`. All but `noop` also do what
`default-cluster` does: a session's turns go to one worker, and launches wait
while every worker is full. They write the same columns, so load only one.

| Name | Adds | Hints |
|---|---|---|
| `default-cluster` | | |
| `pin` | launch on the named worker | `worker` |
| `drain-migrate` | move a draining worker's turns to the least loaded | `worker` |
| `rebalance` | move turns off a worker running two more than another | `worker` |
| `replicate` | keep each cached run on two decode workers | |
| `noop` | writes nothing | |

A turn that holds handles or is tied to its worker is never moved.

## Writing one

A policy that runs the soonest deadline first:

```toml
[package]
name = "deadline"
version = "0.1.0"
edition = "2024"

[lib]
crate-type = ["cdylib"]

[dependencies]
policy = { path = "<pie>/crates/policy" }
```

```rust
use policy::prelude::*;

#[derive(Default)]
struct Deadline;

impl Policy for Deadline {
    fn plan(&mut self, _now: Mark) {
        let rows: Vec<(ProcessId, i64)> = snapshot::get_processes()
            .into_iter()
            .filter_map(|p| {
                let ms = hint(&p.id, "deadline-ms").int()?;
                let due = (p.arrival / MILLISECOND) as i64 + ms.max(0);
                Some((p.id, i64::MAX - due))
            })
            .collect();
        schedule::priority::clear();
        schedule::priority::set_list(&rows).ok();
    }
}

policy::export!(Deadline);
```

```sh
cargo build --release --target wasm32-unknown-unknown
wasm-tools component new target/wasm32-unknown-unknown/release/deadline.wasm -o deadline.wasm
```

```toml
[runtime]
worker_policy = "/path/to/deadline.wasm"
```

SIGHUP reloads the policy the config names.
