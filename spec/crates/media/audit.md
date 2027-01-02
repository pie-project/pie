# Media integration inventory

Baseline Pie `afa2f16b9d`. The review covered 20 Rust sources in
[media](../../../crates/media/src), its callers, the guest interfaces,
175 model definitions and 151 importer files. For example, 23 model
files call `media.image`, 29 call `ops.conv.patchify` and 7 call
`inputs.mrope_positions` directly. Shared helpers count as files.

The [finite checks](tests/contract.rs) execute against the draft.
The tables below name migration acceptance cases. The implementation
and end-to-end comparisons remain pending, including browser, NVENC,
VideoToolbox, external decoder, SDK and distributed tests.

## Standalone library

| Baseline | Owner and observable check |
| --- | --- |
| [Stills](../../../crates/media/src/still.rs), [GIF](../../../crates/media/src/gif.rs), [frames](../../../crates/inferlet/wit/frames.wit) | [Frames](src/frames.rs). Check PNG/JPEG/WebP and GIF orientation, disposal and timing. Compare raw RGB bytes, split alpha, opaque white flattening, one-frame output restrictions and [format round trips](../../../crates/runtime/tests/runtime/every_frames_format_says_what_it_encoded.rs). |
| [Image transforms](../../../crates/runtime/src/inferlet/host/frames.rs), [latent references](../../../drivers/latent/src/reference.rs) | [Transform](src/frames.rs). Match Pillow's separable 22-bit weights and byte rounding after each pass. Preserve non-antialiased bilinear/bicubic coordinates. Compare alpha at transparent edges, signed crop/pad, both mirror modes, background and checker rounding, frame extraction and concatenation. |
| [Audio](../../../crates/media/src/sound.rs), [WAV](../../../crates/media/src/wav.rs), [G.711](../../../crates/media/src/g711.rs) | [PCM](src/pcm.rs). Check the existing tone fixtures, trim, original rate, channels, mono conversion, malformed packets, raw LE, PCM16 headers and both laws. Keep packet framing and negotiation in the [driver](../../../drivers/realtime/src/wire.rs). |
| [Resampling](../../../crates/media/src/clip.rs), [Mel](../../../crates/media/src/mel.rs), [TTS](../../../drivers/tts/src/mel.rs), [iSTFT](../../../drivers/latent/src/audio.rs) | [DSP](src/dsp.rs). Compare Hann, Sharp and Kaiser across arbitrary chunk cuts and flush. Check window placement, pre-emphasis, Kaldi, Slaney, HTK, peak and fixed flooring, log offsets, band variance, epsilon placement, trimming and overlap reconstruction. Caller supplies presets. |
| [Video](../../../crates/media/src/video.rs), [demux](../../../crates/media/src/demux.rs), [H.264](../../../crates/media/src/h264.rs), [AV1](../../../crates/media/src/av1_in.rs) | [Clip](src/video.rs). Check still, GIF, Y4M, MP4 and QuickTime inputs, display order across keyframes, edit lists, rotation, duplicate indices, missing rate, sound, resize and preroll cancellation. |
| [Color](../../../crates/media/src/color.rs), [Y4M](../../../crates/media/src/y4m.rs), [MP4](../../../crates/media/src/mp4.rs), [AV1](../../../crates/media/src/av1.rs) | [Output](src/video.rs). Test stride, full and limited range, matrix and chroma, keyframe metadata, native AV1 and H.264 configuration records, timestamps, PCM trim and silence padding. |
| [NVENC](../../../crates/media/src/nvenc.rs), [VideoToolbox](../../../crates/media/src/videotoolbox.rs), [FFmpeg](../../../crates/media/src/ffmpeg.rs) | [Providers](src/video.rs). Exercise two independently configured hosts, odd sizes and unavailable devices. Explicit H.264 cannot switch to AV1. Only permitted unsupported inputs may reach an external helper, including HEVC/VP8/VP9 when installed. Test cancellation and cleanup. Retire global registration, ordinal-only caches and path discovery to isolate instances. |

## Guest services

| Baseline | Owner and observable check |
| --- | --- |
| [Blob](../../../crates/inferlet/wit/blob.wit), [attachments](../../../crates/inferlet/wit/session.wit), [HTTP](../../../crates/inferlet/wit/serve.wit) | [SDK](../inferlet/src/media.rs) and [host](../inferlet-host/src/resources.rs). Preserve MIME, find, slices, bounded reads, explicit byte export, named file send/receive, ready, finish and drop. Check blocked writes and cancellation. Leave URLs, fetch and multipart parsing to [drivers](../../../drivers/compat/src/multipart.rs) under host permissions. |
| [Channels](../../../crates/inferlet/wit/frames.wit), [guest API](../../../crates/inferlet/wit/media.wit) | [SDK](../inferlet/src/media.rs). Compare RGB(A) and signed THWC round trips, opaque alpha, clamp and rounding. Keep one-shot ordered transfers and producer failures without Wasm copies. Test Rust, Python and JavaScript bindings against the same cases. |
| [Session table](../../../crates/runtime/src/handle/table.rs), [loans](../../../crates/runtime/src/handle/lease.rs), [reader queue](../../../crates/runtime/src/inferlet/host/reading.rs) | [Client](../client/src/media.rs), [server](../server/src/lib.rs) and [host](../inferlet-host/src/resources.rs). Test lazy failure restoring unaffected loans, wrong-type take, consuming give, PCM return slots, shared forks, generation fencing, alpha and peak charges, tenant rotation and cancellation during decode. |
| [Image front end](../../../crates/media/src/front.rs), [pictures](../../../models/lib/pictures.poem), [clips](../../../models/lib/clips.poem) | Move adaptive sizes, class views, temporal sampling, last-frame repetition, tiles, separators and prompt order to the inferlet. Compare [pinned preprocessing](../../../crates/runtime/tests/runtime/media_pipe_is_the_pinned_preprocessing.rs). Retire model-bound media handles because one picture can have several uses. |
| [Speech front end](../../../crates/runtime/src/inferlet/host/media.rs), [ASR](../../../drivers/asr/src/lib.rs) | [PCM](src/pcm.rs), [DSP](src/dsp.rs) and explicit graph inputs. Compare raw lengths, seconds, waveform cuts with new analysis, feature slices with zero padding, axis order and channel writes. Preserve digest queries as hints. |
| [LTX2](../../../models/ltx2.poem), [Qwen3-VL](../../../models/qwen3_vl.poem), [SAM2 import](../../../importers/sam2.poem), [OCR import](../../../importers/unlimited_ocr.poem) | [Tensor operations](../tensor-ir/audit.md) preserve fixed patch order, position interpolation, rotation, multiple intermediate outputs, VAE and learned audio bases with their precision. Test graph values against the original. Resize positional tables, transpose filters and remove weight normalization only in [offline recipes](../../tools/importer/README.md) using weights. |

## Execution

| Baseline | Owner and observable check |
| --- | --- |
| [Runs](../../../crates/runtime/src/pipeline/media.rs), [placement](../../../drivers/compat/tests/a_result_s_picture_is_read_where_the_driver_places_it.rs) | [Batch](../batch/src/lib.rs) uses typed ports. Test strided placement, mosaic-only tiles, text between spans, time, end marks, position lag and visibility. Reject missing rows, collisions, out-of-bounds routes and unsupported combinations. Never scan token values. |
| [Admission](../../../crates/runtime/src/inferlet/host/media.rs), [rank limits](../../../crates/shard/src/group.rs), [XLA](../../../crates/backend-xla/src/serve/clips.rs) | [Group](../shard/src/group.rs) and [scheduler](../runtime/src/scheduler.rs). Replace engine-zero and ambiguous zero limits. Check joint patch, clip, voxel, extra row and channel constraints across ranks. Distinguish impossible from temporarily full. |
| [Page cuts](../../../crates/runtime/src/pipeline/fire/tests/cut_tests.rs), [voxel regions](../../../crates/poem-compiler/src/reach.rs) | [Partition](../batch/src/split.rs), [compiler](../compiler/src/specialize.rs) and [validator](../validator/src/lib.rs). Compare whole execution with pieces for three 1,600-patch tiles under a 4,096 ceiling, shifted 3D strides, crop and halo, recurrence, final readouts and extension of a settled prefix. Refuse unproved splits. [One-axis test](../batch/tests/split.rs) is executable. |
| [Prefix identity](../../../crates/runtime/src/pipeline/fire/submit.rs), [partial pages](../../../crates/runtime/src/store/kv/page_table.rs) | [State](../state/src/identity.rs) and [history](../runtime/src/state_store.rs). Change a pixel, ordered route, switch, time, prior version or grant independently. Test shared page boundaries inside a run and resuming at its end. Untrusted digests and equal dummy IDs cannot justify reuse. [Identity tests](../state/tests/identity.rs) cover a subset. |
