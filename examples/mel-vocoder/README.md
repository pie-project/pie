# mel-vocoder

A clip's sound from its log-mel frames, by Vocos (`charactr/vocos-mel-24khz`).

```bash
ztensor import <checkpoint> --arch vocos.poem -o vocos.zt
cargo build -p mel-vocoder --release   # from examples
pie run mel-vocoder --file mel=clip.f32 -o ./out
```

`clip.f32` is little-endian f32, a frame after another, each its 100 bands:
the release's `MelSpectrogramFeatures`, `features[0].T`. The sound is sent as
`sound.wav`.
