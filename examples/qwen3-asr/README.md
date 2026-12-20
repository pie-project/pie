# qwen3-asr

Speech to text with Qwen3-ASR (`Qwen/Qwen3-ASR-0.6B`). Answers the transcript
and the language it names.

```bash
ztensor import <checkpoint> --arch qwen3_asr.poem -a size=0p6b -o qwen3-asr-0p6b.zt
cargo build -p qwen3-asr --release   # from examples
pie run qwen3-asr -- --audio-b64 "$(base64 < clip.wav)"
```

The clip is a 16 kHz WAV (16-bit PCM or 32-bit float), base64-encoded. A shell
argument holds about three seconds of audio; send longer clips through a client.
Runs on Metal, CUDA and Vulkan.
