# qwen3-tts

Text to speech through Qwen3-TTS (12 Hz, `Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice`):
the talker speaks each frame's first codebook, the code predictor the other
fifteen, and the codec decoder turns the frames into 24 kHz audio. A frame's
predictor fires, its sampling and the talker's next row all run on the
device, back to back; the host only collects the codes.

## Run it

Import the release as it is downloaded, its `speech_tokenizer/` folder in
place, then build the guest and run it:

```bash
ztensor import <checkpoint> --spec qwen3_tts_0p6b --weights u4g64
cargo build -p qwen3-tts --release   # from examples
pie run qwen3-tts -o ./out -- --text "Hello there." --speaker ryan --stream
```

To answer `/v1/audio/speech` instead, serve the model with the speech driver:

```toml
[model]
driver = "speech"
driver_args = { format = "qwen3_tts" }
```

## Inputs

| field | default | what |
| --- | --- | --- |
| `text` | | what to say |
| `speaker`, `language` | `ryan`, `auto` | one of the checkpoint's voices and languages |
| `stream` | false | send `speech.wav` a piece at a time as it decodes |
| `ahead` | 0 | seconds the listener already has queued when a stream starts |
| `greedy`, `seed` | false, 0 | argmax every code, or sample from `seed` |
| `codes` | false | answer the codes too |
| `frames` | | decode these frames as they are, skipping the talker |

It answers the frames made, the seconds of audio and the time spent making
and decoding them, and sends the audio as `speech.wav`.

It runs on Metal, CUDA and Vulkan.
