# qwen3-tts

Text to speech with Qwen3-TTS (12 Hz, `Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice`),
as 24 kHz audio sent as `speech.wav`.

## Run

Import with the checkpoint's `speech_tokenizer/model.safetensors` linked beside
it as `speech_tokenizer.safetensors`:

```bash
ztensor import <checkpoint> --arch qwen3_tts.poem -a size=0p6b -o qwen3-tts-0p6b.zt
cargo build -p qwen3-tts --release   # from examples
pie run qwen3-tts -o ./out -- --text "Hello there." --speaker ryan --stream
```

Inputs are `text`, `speaker`, `language`, `max_frames`, `stream`, `ahead`, `greedy`, `seed`,
`codes` and `frames` ([`src/lib.rs`](src/lib.rs)). Runs on Metal, CUDA and Vulkan.

## Serve

```toml
[model]
arch = "qwen3_tts.poem"
args = { size = "0p6b" }
weights = "./qwen3-tts-0p6b.zt"

[routes]
"/v1/audio/speech" = { driver = "tts.wasm" }
```
