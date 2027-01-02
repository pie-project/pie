# Media

**A picture has pixels. The graph determines how many rows it contributes.**
Use this library independently, or through an optional
[guest service](../inferlet-host/src/resources.rs). It imports no Pie crate.

| Feature | Value and contract |
| --- | --- |
| `image` | [Frames](src/frames.rs) hold one or more pictures with timing and optional alpha. Choose transforms and their order explicitly. |
| `video` | [Clip](src/video.rs) pins an encoded source and index. Decode only the selected display frames. Video includes frame and PCM values for muxing. Enable `image` for still and GIF readers. |
| `audio` | [Pcm](src/pcm.rs) holds interleaved samples, their original rate and valid length. Audio enables DSP. |
| `dsp` | [Signal operations](src/dsp.rs) can run without a codec, host or model. Preserve streaming phase and explicit analysis settings. |

An application supplies any native encoders and external decoder to the
instance. Ask about the exact direction, size and format. An unknown
limit still requires a check. A failed codec cannot silently change an
explicit encoding. Each [job](src/lib.rs) has finite byte and work limits.
One frame selected near the end can require many frames of decoding.

The [inferlet](../inferlet/src/media.rs) chooses the frame indices,
geometry, background, audio interval and input ports. A tensor view
retains its source until all users finish. Choosing another filter can
change the input. Only an explicit request can make that choice.
A transform defined by learned weights or fixed model arithmetic belongs
to the [graph](../tensor-ir/README.md). The [batch](../batch/README.md)
and [state](../state/README.md) contracts apply unchanged.

[Inventory and pending acceptance checks](audit.md) · [Executable cases](tests/contract.rs)
