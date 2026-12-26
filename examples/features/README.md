# features

The features of a clip or a sound: `features.f32`, a little-endian f32 row for
each of the model's tokens or frames. The answer states its `shape`: a clip's
`[time, height, width, channels]`, a sound's `[time, channels]`.

```bash
ztensor import <checkpoint> --arch vjepa2.poem -a size=vitl -o model.zt
cargo build -p features --release   # from examples
ffmpeg -i in.mp4 -pix_fmt yuv420p clip.y4m
pie run features --file input=clip.y4m -o ./out
```

`-- --predict 4` answers `predicted.f32` too: the features of the 4 tokens of
time (a token two frames) after the clip's end, as the model expects them.

A clip longer than the model's (64 frames) is read at frames evenly spaced
over it; a GIF or a picture is read too. `--arch wav2vec2.poem -a
size=large_xlsr_53` imports a model of sounds: `--file input=speech.wav`. A
release of `pytorch_model.bin` alone is saved as safetensors before its import.
