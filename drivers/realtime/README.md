# `realtime` driver

Serves `/v1/realtime` over WebSockets using OpenAI Realtime events. Behavior is
selected by the loaded model's `meta`.

## Live video watching (`meta.watch`)

The client streams image frames and asks questions at any time; the model
decides at each frame whether to speak.

```toml
[routes."/v1/realtime"]
driver = "realtime.wasm"
args = { video = { window_seconds = 60, tokens_per_second = 12 } }
```

```json
{"type": "conversation.item.create", "item": {"type": "message", "role": "user", "content": [
  {"type": "input_image", "image_url": "data:image/jpeg;base64,...", "timestamp": 12.5},
  {"type": "input_text", "text": "What changed?"}]}}
```

- **Input**: One `input_image` per frame (target: 1 fps, 512 px wide) with
  optional `timestamp` in seconds. A new question or `response.cancel`
  interrupts the current reply.
- **Output**: Streams `response.output_text.delta` and ends when the model
  falls silent.
- **Context & eviction**: Reserves `video.room` rows (default: 75% of
  `[engine] max_context`, capped at 24,576) before emitting `session.created`
  (or `no_room`). When nearly full, older frames are dropped to keep the last
  `window_seconds` (default 60) and conversation text, emitting
  `input_video.forgotten`. `input_video.clear` resets to instructions. Queued
  frames past `video.waiting` (256) drop the oldest (`input_video.dropped`).
- **Sampling**: `temperature` (0), `top_k` (50), `top_p`, `repetition_penalty`,
  window, and pace can be configured under `args.video` or `session.update`
  (`session.video`).

## Full-duplex voice (`meta.duplex`)

Streams 16-bit mono PCM audio bidirectionally at the model's sample rate.

```toml
[routes."/v1/realtime"]
driver = "realtime.wasm"
args = { instructions = "You are Ann.", references = { ann = { audio = "<base64 sound file>" } } }
```

- The model controls turn-taking and barge-in; client audio commits,
  `response.cancel`, tools, text input, and user transcripts are refused.
- `instructions` and `voice` are bound on the first audio frame or
  `response.create`.
- Co-scheduled prompts are chunked to 1/6 of the audio frame period so duplex
  frames stay on time.
- Responses open on the first text frame and close after `quiet_frames` (8)
  silent frames. Sessions lagging more than `max_lag_ms` (2000) end with
  `behind`.

## Turn detector + chat + TTS pipeline (`meta.turns`)

Runs on the turn-detector worker and calls external OpenAI-compatible chat and
speech endpoints:

```toml
[routes."/v1/realtime"]
driver = "realtime.wasm"

[routes."/v1/realtime".args]
instructions = "You answer the phone of a bakery."
default_voice = "ann"
chat = { url = "http://10.0.0.2:8000/v1/chat/completions", body = { model = "default", temperature = 0.6 } }
speech = { url = "http://10.0.0.3:8000/v1/audio/speech", rate = 24000 }
```

- **Audio**: 16-bit mono PCM at `rate` (24 kHz default) or 8 kHz telephony
  (`audio/pcmu`, `audio/pcma`). Audio must stream continuously (including
  silence) as the session clock.
- **Turn-taking**: Replies are speculatively drafted on likely turn endings and
  discarded if the user continues; barge-in stops playback and truncates
  history by elapsed time or `conversation.item.truncate`.
- **Tools & history**: Standard OpenAI tool calls are supported. History trims
  the oldest 20% of turns when exceeding the chat context or 56 MiB of audio.
- **Limits**: Set `max_lag_ms` to fail late turn detection. Client-ended turns,
  user transcripts, and text-only replies are refused.
