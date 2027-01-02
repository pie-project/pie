# `latent` driver

Serves diffusion and latent-space models across image, audio, and video
endpoints.

## Endpoints

### `/v1/images/generations` & `/v1/images/edits`

- **Reference editing**: Models with a `reference` stream read input images as
  references. Oversized references are downscaled to fit the loaded context
  (min 256 px on the long edge), reported via `x-reference-smaller` /
  `reference_smaller`.
- **Img2img / inpainting**: Models without a `reference` stream (or requests
  with `strength`) denoise from the input image, restricted to transparent
  `mask` regions (the unmasked area is still VAE round-tripped). On FLUX.2
  `[klein]`, `mask` edits the first image while keeping all inputs as
  references.
- **Super-resolution**: One-step restorers upscale the input image by the
  model's scale factor and ignore `prompt`.
- **Skip-layer guidance** (MOSS-Image, Stable Diffusion 3.5):
  - `"negative_skip_layers": [22]` overrides layers skipped in the
    unconditional pass (`[]` disables).
  - `"skip_layer_guidance": {"layers": [7, 8, 9], "scale": 2.5, "start": 0.01, "stop": 0.2}`
    adds a third pass per step pushing away from the layer-skipped prompt
    (off by default).

### `/v1/audio/generations`

- Generates audio from latent audio models. Supports `lyrics` (for singing
  models) and conditioning on an input WAV (`audio`).

### `/v1/videos/generations`

- Generates video clips, optionally conditioned on an input `video` or
  `first_frame` / `last_frame` images.
- **Automatic downscaling**: If `frames` or `size` exceed what the load can
  seat, length is trimmed first, then resolution, reported via
  `x-drawn-smaller` and `drawn_smaller`.
- **Default negative prompt**: When omitted and the release defines one, the
  default is applied (`x-negative-prompt: default`); pass `""` to disable.
- **Model-specific warnings**:
  - `x-made-for`: requested size differs from the model's trained resolutions.
  - `x-decoded-in-shorter-runs`: VAE decoded in shorter temporal chunks to fit
    memory.
