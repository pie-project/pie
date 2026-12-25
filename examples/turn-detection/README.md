# turn-detection

Where a speaker's turn stands, every 320 ms, with a model whose meta states
`turns` (`fishaudio/realtime1-mini-atd`).

```bash
ztensor import <checkpoint> --arch fish_realtime.poem -a size=mini_atd -o mini-atd.zt
cargo build -p turn-detection --release   # from examples
pie run turn-detection --file audio=talk.wav -- --reply "2.0-5.5"
```

One JSON line a chunk: its `event`, the model's own label (`raw`) and the
probabilities behind it. `--reply` is when the assistant speaks, in seconds,
`;`-separated.

With no file attached the run is live: send it messages of
`{"pcm": "<base64, 16 kHz mono s16le>", "playing": false}`, of any length, and
`{"end": true}` when done.

| `event` | What to do |
|---|---|
| `taken` | The user has the floor: stop any reply |
| `backchannel` | An "uh-huh": go on speaking |
| `end_eager` | Probably done: draft a reply, play nothing |
| `resumed` | Not done: drop the draft |
| `end` | Done: play the reply |
| `silent`, `speak`, `third_party` | Nothing |
