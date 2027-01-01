# Drivers

A driver is a WebAssembly component that serves HTTP paths for a model: it
parses requests, applies the model's prompt/chat format, and streams responses
back. Routes match by longest path prefix:

```toml
[routes]
"/" = "chatml.wasm"
"/v1/embeddings" = "embed.wasm"
```

- Drivers live in `share/pie/drivers/` (or any local `.wasm` path).
  `--driver chatml.wasm` mounts one at `/`.
- Most `.zt` artifacts embed their default driver (`serves`), so
  `pie-server --weights <model.zt>` mounts it automatically.
- With no route, every path except `/_pie/*` returns 404 (`pie run` does not
  need a route).
- Chat formats are published by each model's `.poem` metadata
  (`meta = {"format": ...}`). Per-route `args` override defaults (e.g., for
  fine-tunes); `stop` serves a base model as plain completion.
- Model-defined default `args` apply whenever the route targets that driver by
  filename, with route `args` taking precedence.
- `args = { speculative = "always" }` enables self-speculative drafting
  (`"speculative": true`) even alongside other concurrent requests (helps large
  bf16 models when all requests draft; can regress small or 4-bit models).

## Built-in drivers

| Driver | Endpoints | Notes |
|---|---|---|
| Chat drivers (`chatml`, `llama`, `gemma`, `deepseek`, `glm`, `harmony`, `inst`, `turns`, …) | `/v1/chat/completions`, `/v1/completions`, `/v1/messages`, Gemini | One driver per chat-template family; see [ROUTES.md](ROUTES.md) |
| [`embed`](embed) | `/v1/embeddings`, `/v1/rerank` | Text/image embeddings (`lexical_weights`, `colbert`), reranking, and zero-shot image classification |
| [`latent`](latent/README.md) | `/v1/images/generations`, `/v1/images/edits`, `/v1/audio/generations`, `/v1/videos/generations` | Diffusion image/audio/video generation, editing, and super-resolution |
| [`asr`](asr) | `/v1/audio/transcriptions`, `/v1/audio/translations` | WAV/FLAC/MP3/AAC/M4A/Ogg/WebM (`max_upload` 256 MiB default), `timestamp_granularities[]=word`, `transcript_mode`; truncated segments emit `x-transcript-cut` / `transcript_cut` |
| [`tts`](tts), [`zonos`](zonos) | `/v1/audio/speech` | Text-to-speech with `voice`, `references`, and multi-turn `context`; truncated audio emits `x-speech-cut` |
| [`realtime`](realtime/README.md) | `/v1/realtime` (WebSocket) | Live video watching (`meta.watch`), full-duplex voice (`meta.duplex`), and turn-detected pipelines (`meta.turns`) |
| [`florence`](florence) | Chat API | Florence-2 vision tasks |
| [`seq2seq`](seq2seq) | Chat & completions APIs | Encoder-decoder text models (T5, BART) |

See [ROUTES.md](ROUTES.md) for the full model-to-driver table, video input
support, and known template gaps. Each driver crate documents its own `args`.

## Writing a chat driver

Chat drivers wrap [`compat`](compat) (API codecs, chat templates, turn helpers):

```rust
#[inferlet::driver]
async fn serve(
    req: inferlet::Request,
    args: serde_json::Value,
) -> Result<inferlet::Response, inferlet::Response> {
    let (call, model) = compat::turn::open(&req, &args, false, Model::load).await?;
    let reply = compat::turn::serve(call, &model.stops, |protocol, req, host| {
        model.open(protocol, req, host)
    });
    Ok(reply.await)
}
```

## Streaming & WebSockets

- Request bodies can be read whole (`req.json().await`, `req.body.whole().await`)
  or streamed (`req.body.next().await`).
- WebSocket upgrades set `req.websocket` and are accepted with HTTP `101`.
- Backpressure buffers up to 4 MiB per hop; idle streams close after 300 s.
