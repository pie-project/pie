# Pipeline stages that overlap

A pipeline of Metal stages runs one stage at a time. On the 3-Mac DeepSeek
topology (stage 0 one Mac, layers 0:8; stage 1 two Macs at TP 2, layers 8:40)
at 128 sequences the scheduler holds both cohorts in flight (`wave_depth` 2),
yet stage 0 fires cohort B only once stage 1 has finished A:

```
stage 0  [A .54s]...........[B .54s]...........[A]
stage 1  ..wait..[A .85s]...wait..[B .85s]...wait..
         |<----------- ~1.48 s a wave ---------->|
```

Overlapped, a wave costs the slower stage's compute (~0.85 s), about 1.6x at
128 sequences (an estimate from the fire traces, not a measurement).

## Why the stages serialize

1. `Metal`'s completion is synchronous with host comm (`backend-metal/src/api.rs`
   `Completion::asynchronous`), so a fire settles inside `submit`.
2. `ShardGroup::fire_wave_single` fires every shard on scoped threads and joins
   them: `submit_wave` returns once the last stage has settled, so the
   scheduler's next wave reaches stage 0 only then.
3. The eta shard is `Transport::Local`: its fire holds the shard's transport
   lock throughout, and the between-step calls the runtime makes of it
   (`ResolveStepControl`, which reads the next step's tokens stage 0 needs; VM
   applies; channel takes) wait behind that fire.

No shard needs two fires at once: the overlap is across machines. So the
`Shell` stays single-threaded; what changes is how the group posts work to
shards and how the next step's tokens reach it.

## Design

- **Every shard on a FIFO executor.** Remote shards already run one session
  worker; the eta moves to the loopback transport (its own worker thread)
  instead of `Local`, so its fire no longer holds the caller.
- **Posted fires.** A transport fact "posts fires" lets the group post a wave
  (`fire_pipelined`) to each shard without waiting, the driver still settling
  synchronously on its own worker. Waves are posted to every shard in the same
  order. `ShardGroup::asynchronous()` answers true in this mode, so the runtime
  takes its existing landed-completion path; the eta's `StepSettled` events
  complete the steps as now.
- **Tokens from the settle, not a resolve.** The eta reads each attached
  instance's token cell when the step settles (`harvest_one`, after
  `settle_launched`) and ships it with `StepSettled`; whether an instance runs
  a prologue is fixed by its plan, so it is stated once at bind. The group
  caches the tokens and fills the next step's control itself when every
  attachment has a cached token, runs no prologue, and carries no inbound
  cells; otherwise it falls back to the synchronous `ResolveStepControl`
  (correct, not overlapped).
- **Posted VM applies.** Unit-result VM mutations go as a posted apply (a new
  wire tag with no reply); they run on the shard's executor after the fire
  before them, which is exactly the order a shard needs. A failure is a shard
  `Fault`. `PinPages` (transactional) stays synchronous.

## Hazards

- **Refusals and faults go asynchronous.** A step a shard refuses must settle
  faulted (today `ShardCore::fire_packet` emits nothing for `ticket.refused`),
  and a non-eta shard's failed fire must poison the group (today the group
  drops non-eta `StepSettled`). A `Placement` refusal no longer requeues the
  frame; keep a synchronous admission for it or accept the loss.
- **Host P2P is matched by FIFO order per (src, dst, tag)** and checked only
  by byte size. With waves posted ahead, a stage that refuses a wave another
  has sent shifts every later receive. Each P2P message carries its frame id,
  checked on receipt.
- **`pre_resolved_prologues` is one flag for the shell**, right only when
  resolve(X) is followed by prepare(X); key it by step.
- **Token cell after harvest**: `Plane::token_cell` answers `None` once a
  session has nothing in flight; confirm the settled cell is the one a later
  resolve would read before relying on it.

## Stages

Each lands and measures on its own.

| | What | Gate |
|---|---|---|
| S0 | per-shard timeline (post, start, end of each wave) | baseline on 3 Macs |
| S1 | refused steps settle faulted; a non-eta fault poisons the group | group/core unit tests, `track_d_mid_stage_fault_isolation_*` |
| S2 | frame id on host P2P, checked on receipt | Metal stage test, 3-Mac smoke |
| S3 | pipelined group mode: eta on loopback, posted fires, synchronous resolve fallback | `track_d_pp3_tp2_loopback_multi_wave_*`, `track_d_uneven_pp_*`; bench |
| S4 | tokens shipped with `StepSettled`, group token cache and fast path | `protocol_fuzz_gate`, group test with a fake eta; 3-Mac decode bench (the speedup lands here) |
| S5 | posted VM applies | vm_pool tests, transactional pin gate; bench at many lanes |

S1 and S2 are correctness for posted work and stand alone; S3 alone overlaps
nothing in decode (each step still resolves on the eta), S4 is where decode
overlaps, S5 removes the remaining stall at page boundaries.
