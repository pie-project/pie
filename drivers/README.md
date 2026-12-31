# Drivers

A driver serves a model's HTTP paths: it reads the request, writes the prompt
as the release's chat template does, and reads the answer back. The config
routes each path prefix to one (longest prefix wins):

```toml
[routes]
"/" = "chatml.wasm"
"/v1/embeddings" = "embed.wasm"
```

- A driver is a file in `share/pie/drivers/` or a path to your own component.
  `--driver chatml.wasm` mounts one at `/`.
- With no route, every path but `/_pie/*` answers 404. `pie run` needs none.
- The release's template is the model's to state: its program publishes the
  chat `format` its driver holds it under (`program(..., meta = {"format":
  ...})`), and no route states one.
- `args` go to the driver with each request; each key overrides one thing the
  format says (for fine-tunes). `stop` serves a base model that states no
  format as plain completion.
- `args = { speculative = "always" }`: a chat that asks for `"speculative":
  true` drafts by the model's own head beside other requests too, not only where
  it begins alone. It pays where the weights are large and all of them draft:
  Qwen 3.5 9B on an RTX A6000, eight chats, 192 to 304 tokens a second at bf16,
  but 575 to 502 at 4 bits, and 192 to 140 where half of them draft.
  In a browser it works as well, and a small model is slower with it there.
- A model's file may state `args` of its own for its driver (how its VAE is
  read, say). A route or `--driver` naming that driver keeps them, but for
  each it states itself. It is named by its file's name, in any folder: a
  component of another name takes the route's `args` alone.

## Writing a chat driver

Each chat driver is one model family over [`compat`](compat) (API codecs,
chat formats, turn helpers):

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

## Other drivers

- `embed`: `/v1/embeddings` (texts, and pictures for a model that reads them;
  `"outputs": ["lexical_weights", "colbert"]` for a weight and a vector a token
  beside each text's vector, of a model that writes them)
  and `/v1/rerank` (a reranker's, as its meta's `rerank` pairs and scores; a
  model of two towers, by its `similarity`: a picture as the `query`,
  `{"image_url": {"url": ...}}`, against labels as `documents` is zero-shot
  classification, each score a probability)
- `latent`: `/v1/images/generations` (diffusion models) and
  `/v1/images/edits` (its pictures read in the model's `reference` stream;
  for a model with none, or where the request names a `strength`, its one
  picture is where the drawing starts, redrawn as far as `strength` says and
  only where a `mask` is transparent, the rest encoded and decoded with it, not
  pasted back, so its pixels move a little; for FLUX.2 [klein], a `mask` draws
  over the first picture while the model reads it, and any others, as
  references; a reference taken at its own size up to a most is read smaller
  where the load does not hold it, to 256 pixels along its longer side and no
  less, as `x-reference-smaller: sent=2048x2048
  used=1136x1136` (a pair a reference), the field `reference_smaller` and the
  worker's log say, the drawing smaller with it only where no size is named;
  for a model whose program skips blocks (MOSS-Image, Stable Diffusion 3.5),
  `"negative_skip_layers": [22]` names those its unconditional is denoised
  without, `[]` none, in place of its release's own, and
  `"skip_layer_guidance": {"layers": [7, 8, 9], "scale": 2.5, "start": 0.01,
  "stop": 0.2}` (Stability's advice for 3.5 Medium) has the prompt denoised
  once more without `layers` and pushes away from it, a third pass a step, off
  where unnamed; the unconditional too skips from `start` to `stop` alone;
  for a one-step restorer, a super-resolution model, its one picture drawn
  larger, at a `size` of the picture's sides times a factor the model
  states, its prompt not read),
  `/v1/audio/generations` for one whose latent decodes to audio (`lyrics`
  where it sings them; made over a WAV sent as `audio`), and
  `/v1/videos/generations` for one whose latent is a clip (one naming no
  length is its release's, cut to what the load seats, then, naming no size
  either, drawn smaller, as `x-drawn-smaller: size=832x480 frames=21
  default=832x480 default_frames=81` says, and in a JSON reply, a picture's
  too, the field `drawn_smaller`, and the worker's log in the same words;
  one naming no `negative_prompt` is guided away from its release's own, where
  the release's code puts one in, as `x-negative-prompt: default` and the log
  say, and an empty one is none;
  a model made for some sizes gives up frames before its size, and says of a
  clip at another, `x-made-for: 1280x704 and 704x1280; other sizes may show
  faults`;
  one whose decode reads shorter runs than its release's, where the load
  seats not one of those, says `x-decoded-in-shorter-runs: latents=5
  release=17`;
  drawn over a clip sent as `video`, read as a chat's is)
- `florence`: Florence-2 tasks over the chat API
- `seq2seq`: a text encoder-decoder (T5, BART) over the chat and completions APIs
- `asr`: `/v1/audio/transcriptions`, `/v1/audio/translations`
  (a clip, here as in a chat or a voice's reference, is WAV, FLAC, MP3, AAC
  or M4A/MP4, Ogg or WebM, of Vorbis or Opus, told by its bytes; the request
  that carries it is of `[server] max_upload` bytes at most, 256 MiB unsaid,
  and a larger one a 413; a transcript kept short of its audio, a pass stopping at the most tokens
  the model writes, says `x-transcript-cut: start=Ss length=Ss tokens=N` for
  each such piece, and a streamed one ends with a `transcript_cut` error event;
  `timestamp_granularities[]=word` for a model that times words, and the form
  field `transcript_mode` for one that writes a transcript more than one way,
  such as `verbatim` and `clean`)
- `tts`: `/v1/audio/speech`
  (speech that reaches the most frames a request may speak, short of its
  end, is cut: an answer sent whole says `x-speech-cut: max_frames=N`, and a
  streamed one ends without a mark but in the worker's log;
  `context`, for a model that goes on from what was said before, is its
  earlier turns, each `{"voice", "text", "audio"}`, the audio base64)
- `realtime`: `/v1/realtime`, a live spoken conversation over a WebSocket in
  OpenAI's realtime events, for a model that listens while it speaks, or one
  that hears whose turn it is beside a chat model and a voice

Each crate's docs list its `args`.

## A request that streams

A request's `body` comes whole (`req.json().await`, `req.body.whole().await`)
or as its client sends it (`req.body.next().await`). A WebSocket is a request
too: `req.websocket` says so, and a response opened with status 101 accepts
it. What a side has not read holds the other back, 4 MiB at each hop; a
request that passes nothing either way for 300 s is ended.

## A live conversation

`realtime` serves a model whose meta says how it converses.

### A model that watches (`meta.watch`)

The client sends frames as it has them and questions when it likes; the model
decides at each frame whether to speak, and writes:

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

- A frame is one `input_image`, `timestamp` the second it was seen (none: the
  server's clock); a frame a second, 512 pixels wide, is what the model is
  made for. A question cuts off the answer being said, and so does
  `response.cancel`. A question before the first frame opens the stream.
- Words come as `response.output_text.delta`. A response ends where the model
  falls silent; its silence is not sent.
- Rows are held for frames as the session opens: three quarters of `[engine]
  max_context`, at most 24,576 (some 170 frames of 512 x 288, 145 rows each),
  or what the route states as `video.room`. The rest is for words.
  `session.created` comes once that room is held, seconds after the socket
  opens (24,576 rows take about 9 on an M5 Max), and a wider room takes longer
  in proportion; an error `no_room` in its place says why it is not. Once it
  is nearly full the session goes on from the conversation's words and the last `window_seconds` (60) of frames, half the room at most:
  `input_video.forgotten` tells from which second (`remembered_from`) and what
  it took. What was seen before is forgotten but for what was said of it. A
  session ends only where the words alone outgrow their part
  (`context_length_exceeded`).
- `input_video.clear` starts over from the instructions. Where more than
  `video.waiting` (256) frames wait, the oldest is dropped and told
  (`input_video.dropped`).
- `video` also takes `temperature` (0), `top_k` (50), `top_p` and
  `repetition_penalty`; a client sets these, the window and the pace in
  `session.update`, under `session.video`.

### One model that listens while it speaks (`meta.duplex`)

The client streams 16-bit mono at the model's rate and gets the same back:

```toml
[routes."/v1/realtime"]
driver = "realtime.wasm"
args = { instructions = "You are Ann.", references = { ann = { audio = "<base64 sound file>" } } }
```

- The model decides when to speak and stops when it is spoken over, so a
  client neither commits audio nor cancels a response; those events, tools,
  text input and transcripts of the user are refused by name.
- `instructions` and `voice` are read as the conversation begins: at the first
  audio, or at a `response.create`, which has the model speak first.
- A model whose meta states the frame it hears (`duplex.frame_samples`, or a
  detector's `turns.frames` hops, at `audio.rate`) is served on time beside other
  requests: a prompt that shares the card with any goes in pieces the load
  timed to a sixth of the period (alone, it goes as wide as ever).
- Ours, not the release's: a response opens at the first frame with text and
  closes after `quiet_frames` (8) silent ones, and the silence between two is
  not sent; a session more than `max_lag_ms` (2000) behind its audio ends with
  the error `behind`, and makes up less by leaving out silent frames of a reply.

### A turn detector, a chat model and a voice (`meta.turns`)

The driver runs on the worker of the detector, and asks the other two by
their OpenAI routes, wherever they are served:

```toml
[routes."/v1/realtime"]
driver = "realtime.wasm"

[routes."/v1/realtime".args]
instructions = "You answer the phone of a bakery."
default_voice = "ann"
chat = { url = "http://10.0.0.2:8000/v1/chat/completions", body = { model = "default", temperature = 0.6 } }
speech = { url = "http://10.0.0.3:8000/v1/audio/speech", rate = 24000 }
```

- `chat` streams, and hears the user's turns as `input_audio` parts, WAV at
  the client's rate; `speech` answers 16-bit mono at its `rate`. `body` is
  what their requests carry besides, `headers` a key.
- The client's audio is 16-bit mono at `rate` (24000), or a telephone's
  (`audio/pcmu`, `audio/pcma`, 8 kHz), each way as the session states before
  the first of it. It has to keep coming, silence included: it is the
  conversation's clock. One that sends faster than time goes is held back.
- A user who seems to be done has a reply drafted; it is played at the turn's
  end, or thrown away where they go on. One who takes the floor stops the
  assistant, and the history keeps the words they heard: by the clock, or by
  the client's `conversation.item.truncate`.
- A reply's audio goes out as it falls due, each event with the audio it
  belongs to. Tools work as OpenAI's do; once every result is in the turn goes
  on, with or without a `response.create`.
- Each request carries the conversation, the user's audio with it. Past what
  the chat model takes (its context), or 56 MiB (a quarter of an hour of the
  user's own speech at 24 kHz, three times that over a telephone), the oldest
  turns are forgotten, a fifth of it at a time; the log says how many. One turn
  too long by itself goes unanswered, with an error.
- A detector that is late tells the turns late and ends nothing, unless the
  route states a `max_lag_ms`.
- Refused by name: turns the client ends itself, transcripts of the user,
  answers in text alone.

## Routes by model

A fine-tune takes the line of the release it was tuned from, unless it ships a
template of its own.

| Model | | |
|---|---|---|
| `ace_music(size=v1_flash)` | `driver = "latent.wasm"` (at `/v1/audio/generations`) | `prompt` is the style and `lyrics` the words, with `[Verse]` tags; none, or tags alone, make an instrumental; `seconds` at most 600, or none for the length the song's own plan gives it, and a sequence holds the whole song: state `[engine] max_context = 20480`, as a load that is told nothing may seat about a minute, where a song without `seconds` then ends; `decoder_dtype=f16` is the release's own decoder (CUDA), nearer its sound than the bf16 every backend runs; no score, cover or voice is read. [ACE Music Community License](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/blob/main/LICENSE): offering it to others as a music service, or past 500,000 USD of revenue a year, takes a licence of its makers, a product shows "ACE Music" with a link to `https://acemusic.ai`, and its songs train no other model |
| `apertus(size=0p5b)` | `driver = "turns.wasm"` | |
| `apertus(size=0p5b_instruct)` | `driver = "apertus.wasm"` | |
| `apertus(size=1p5b)` | `driver = "turns.wasm"` | |
| `apertus(size=1p5b_instruct)` | `driver = "apertus.wasm"` | |
| `apertus(size=4b)` | `driver = "turns.wasm"` | |
| `apertus(size=4b_instruct)` | `driver = "apertus.wasm"` | |
| `apertus(size=70b)` | `driver = "turns.wasm"` | |
| `apertus(size=70b_instruct)` | `driver = "apertus.wasm"` | |
| `apertus(size=8b)` | `driver = "turns.wasm"` | |
| `apertus(size=8b_instruct)` | `driver = "apertus.wasm"` | |
| `bart` | `driver = "seq2seq.wasm"` | |
| `bert(size=all_minilm_l6_v2)` | `driver = "embed.wasm"` | |
| `bert(size=all_mpnet_base_v2)` | `driver = "embed.wasm"` | Serves 512 tokens; its library cuts a text at 384, past which its makers did not train it. |
| `bert(size=bge_base_en_v1p5)` | `driver = "embed.wasm"` | |
| `bert(size=bge_large_en_v1p5)` | `driver = "embed.wasm"` | |
| `bert(size=bge_small_en_v1p5)` | `driver = "embed.wasm"` | |
| `chatterbox` | `driver = "tts.wasm"` (`/v1/audio/speech`) | speaks in the voice its checkpoint holds (`default`), or in that of one of the route's `references`, a clip that needs no `text`: its first 10 s, and the speaker of all of it. The release marks its audio with an inaudible watermark (Perth), which is not done here |
| `chatterbox(size=mtl_v3)` | `driver = "tts.wasm"` (`/v1/audio/speech`) | the release's newest T3 of 23 languages (`mtl_v2`, `mtl` its older ones), voices as above; `language` is one of them by its code or English name. Japanese kanji are read as hiragana, by a dictionary (IPADIC); the spaces its release puts between Chinese words (pkuseg) are left out, for they made no audible difference; Hebrew and Russian are read as they are written: Hebrew without its vowel points comes out broken, so write them; a stress (an acute after the vowel) makes Russian surer |
| `clip` | `driver = "embed.wasm"` | |
| `cohere_transcribe` | `driver = "asr.wasm"` (`/v1/audio/transcriptions`) | |
| `cohere_transcribe2` | `driver = "asr.wasm"` (`/v1/audio/transcriptions`) | `transcript_mode` is `verbatim` or `clean`; times words |
| `csm` | `driver = "tts.wasm"` (`/v1/audio/speech`) | `voice` is a speaker's number |
| `deepseek3(size=r1)` | `driver = "deepseek.wasm"` | |
| `deepseek3(size=v3)` | `driver = "deepseek.wasm"` | |
| `deepseek3(size=v3p2)` | `driver = "deepseek.wasm"` | |
| `deepseek4(size=intellect4)` | `driver = "intellect.wasm"` | |
| `deepseek4(size=v4p1_flash)` | `driver = "deepseek.wasm"` | |
| `deepseek4(size=v4_flash)` | `driver = "deepseek.wasm"` | |
| `deepseek4(size=v4_pro)` | `driver = "deepseek.wasm"` | |
| `dino2` | `driver = "embed.wasm"` | pictures alone: a picture's vector is its CLS row, and it reads no text |
| `dino3` | `driver = "embed.wasm"` | pictures alone, as `dino2` |
| `dots3_note(experts=16,layers=6)` | `driver = "invoke.wasm"` | |
| `dots3_note(size=prev)` | `driver = "invoke.wasm"` | reads pictures, and hears a user's `input_audio` (base64) and `audio_url` parts |
| `ergo` | `driver = "ergo.wasm"` | |
| `ernie5` | `driver = "invoke.wasm"` | |
| `f5_tts` | `driver = "tts.wasm"` (`/v1/audio/speech`) | `voice` is one of the route's `references` |
| `falcon` | `driver = "turns.wasm"` | |
| `falcon(size=7b_instruct)` | `driver = "turns.wasm"` | |
| `fish_drama3` | `driver = "tts.wasm"` (`/v1/audio/speech`) | `voice` is a speaker, `0` to `15`, and `input` may turn to another by its tag (`<\|speaker:3\|>`), where a sampled turn can hold a pause of many seconds, as the release's own does; long `input` is spoken in one go, to at most 2048 frames (95 s), where the release speaks it in chunks, and what is cut there says so; no voice is cloned from a clip. [Fish Audio Community License](https://huggingface.co/fishaudio/drama-3/blob/main/LICENSE): check its terms before serving |
| `fish_realtime(size=mini_thinker)` | `driver = "chatml.wasm"` | hears a user's `input_audio` (base64) and `audio_url` parts beside its text; the clips of earlier turns are kept and not heard again, but for the latest, which the next turn may hear once more. [Fish Audio Community License](https://huggingface.co/fishaudio/realtime1-mini-thinker/blob/main/LICENSE): commercial use at USD 500,000 of yearly revenue or more, and serving it to others, need a written license. The `mini_atd` size, a turn detector, runs with `examples/turn-detection` |
| `florence2` | `driver = "florence.wasm"` | |
| `flux(size=dev)` | `driver = "latent.wasm"` | |
| `flux(size=schnell)` | `driver = "latent.wasm"` | |
| `flux2(size=dev)` | `driver = "latent.wasm"` | |
| `flux2(size=klein_4b)` | `driver = "latent.wasm"` | |
| `flux2(size=klein_9b)` | `driver = "latent.wasm"` | |
| `flux3(size=klein)` | `driver = "latent.wasm"` | |
| `gemma2` | `driver = "gemma.wasm"` | |
| `gemma3` | `driver = "gemma.wasm"` | |
| `gemma4(size=12b)` | `driver = "gemma.wasm"` | |
| `gemma4(size=26b_a4b)` | `driver = "gemma.wasm"` | |
| `gemma4(size=31b)` | `driver = "gemma.wasm"` | |
| `gemma4(size=e2b)` | `driver = "gemma.wasm"` | reads pictures, and hears a user's `input_audio` (base64) and `audio_url` parts of at most 30 s |
| `gemma4(size=e4b)` | `driver = "gemma.wasm"` | reads pictures, and hears a user's `input_audio` (base64) and `audio_url` parts of at most 30 s |
| `gemma4_diffusion` | `driver = "gemma.wasm"` | reads pictures, and writes 256 tokens at a time; `temperature` scales their draw alone, and at 0 nothing is drawn; `top_p`, `top_k` and `min_p` keep at most a row's 1,024 likeliest |
| `gigachat4(size=37b_a4b)` | `driver = "invoke.wasm"` | |
| `gigachat4(size=708b_a41b)` | `driver = "invoke.wasm"` | |
| `glm4(experts=16,layers=4,size=v4p5_air)` | `driver = "glm.wasm"` | |
| `glm4(experts=16,layers=5,size=v4p7)` | `driver = "glm.wasm"` | |
| `glm4(size=v4p5)` | `driver = "glm.wasm"` | |
| `glm4(size=v4p5_air)` | `driver = "glm.wasm"` | |
| `glm4(size=v4p6)` | `driver = "glm.wasm"` | |
| `glm4(size=v4p7)` | `driver = "glm.wasm"` | |
| `glm5(experts=8,layers=7,size=v5p3)` | `driver = "glm.wasm"` | |
| `glm5(size=v5p3)` | `driver = "glm.wasm"` | |
| `glm5(size=v5p4)` | `driver = "glm.wasm"` | |
| `glm5_next(size=v5p3_flash)` | `driver = "glm.wasm"` | |
| `gpt2` | `driver = "turns.wasm"` | |
| `gpt_neox` | `driver = "turns.wasm"` | |
| `gpt_oss` | `driver = "harmony.wasm"` | |
| `granite_docling` | `driver = "turns.wasm"` | |
| `haru` | `driver = "realtime.wasm"` (`/v1/realtime`) | import `higurashi-ai/Haru-4B`; `voice` is a clip of the route's `references` |
| `hunyuan3_image(size=80b_a13b)` | `driver = "latent.wasm"` | draws the 33 sizes its release does, from 512x2048 to 2048x512: of any other `size`, the nearest in shape, which the reply names; reads no picture |
| `hunyuan3_image(size=80b_a13b_instruct)` | `driver = "latent.wasm"` | thinks and rewrites the prompt before it draws (2048 tokens at most); edits up to 3 pictures; naming no `size`, a request leaves the model to choose one of its 37, and an edit is answered in its picture's shape |
| `hunyuan4(size=preview)` | `driver = "hunyuan.wasm"` | |
| `hunyuan4(size=v4p1_flash)` | `driver = "hunyuan.wasm"` | |
| `hunyuan_video(size=13b)` | `driver = "latent.wasm"` (at `/v1/videos/generations`) | |
| `infix` | `driver = "turns.wasm"` | |
| `inkling` | `driver = "inkling.wasm"` | reads pictures, and hears `input_audio` (base64) and `audio_url` parts, in a user's message |
| `inkling2` | `driver = "inkling.wasm"` | |
| `inkling2(size=neutrino2)` | `driver = "inkling.wasm"` | |
| `inkling2(size=small)` | `driver = "inkling.wasm"` | |
| `kandinsky_sr` | `driver = "latent.wasm"` (at `/v1/images/edits`) | its one picture drawn 1, 2 or 4 times larger; the prompt is not read |
| `kimi_k3(size=2p8t)` | `driver = "kimi.wasm"` | |
| `kimi_k3(size=k3p1_pro)` | `driver = "kimi.wasm"` | |
| `kokoro` | `driver = "tts.wasm"` (`/v1/audio/speech`) | text is read in English, by the American and British voices (`af_…`, `am_…`, `bf_…`, `bm_…`): a name it does not know is read by a small network, and `[Kokoro](/kˈOkəɹO/)` spells a reading out; in Chinese, by the Chinese ones (`zf_…`, `zm_…`), and in Japanese, by the Japanese ones (`jf_…`, `jm_…`), by IPADIC, not its release's UniDic; a name in Latin letters in either is read as in English, two or three capitals letter by letter; `"phonemes": true` gives the phonemes themselves, as misaki writes them, which the Spanish, French, Hindi, Italian and Portuguese voices read alone |
| `krea2(size=12b)` | `driver = "latent.wasm"` | |
| `lfm2_moe(size=1p2b)` | `driver = "lfm.wasm"` | |
| `lfm2_moe(size=24b_a2b)` | `driver = "lfm.wasm"` | |
| `lfm2_moe(size=8b_a1b)` | `driver = "lfm.wasm"` | |
| `lfm3` | `driver = "lfm.wasm"` | |
| `llama` | `driver = "turns.wasm"` | |
| `llama(size=2_13b_instruct)` | `driver = "inst.wasm"` | |
| `llama(size=2_70b_instruct)` | `driver = "inst.wasm"` | |
| `llama(size=2_7b_instruct)` | `driver = "inst.wasm"` | |
| `llama(size=mistral_7b_v0p1_instruct)` | `driver = "inst.wasm"` | |
| `llama(size=mistral_7b_v0p3_instruct)` | `driver = "inst.wasm"` | |
| `llama(size=mixtral_8x22b)` | `driver = "inst.wasm"` | |
| `llama(size=mixtral_8x7b_instruct)` | `driver = "inst.wasm"` | |
| `llama3` | `driver = "llama.wasm"` | |
| `llama3(size=1b)` | `driver = "llama.wasm"` | |
| `llama3(size=3_70b)` | `driver = "llama.wasm"` | |
| `llama3(size=3_8b)` | `driver = "llama.wasm"` | |
| `llama3(size=3b)` | `driver = "llama.wasm"` | |
| `llama3(size=r1_distill_70b)` | `driver = "deepseek.wasm"` | |
| `llama3(size=r1_distill_8b)` | `driver = "deepseek.wasm"` | |
| `llama4` | `driver = "llama.wasm"` | |
| `ltx2(size=2p5)` | `driver = "latent.wasm"` (at `/v1/videos/generations`) | its distilled DiT, on its eight sigmas, unguided; an `mp4` carries the clip's sound, 48 kHz stereo |
| `mimo2(layers=6,size=flash)` | `driver = "mimo.wasm"` | |
| `mimo2(size=flash)` | `driver = "mimo.wasm"` | |
| `mimo2(size=pro)` | `driver = "mimo.wasm"` | |
| `minicpm5` | `driver = "invoke.wasm"` | |
| `minimax_h3` | `driver = "latent.wasm"` (at `/v1/videos/generations`) | `first_frame` and `last_frame` are pictures the clip starts from and ends on; an `mp4` carries its sound |
| `minimax_m2(experts=16,layers=4,size=m2p5)` | `driver = "minimax.wasm"` | |
| `minimax_m2(size=m2)` | `driver = "minimax.wasm"` | |
| `minimax_m2(size=m2p1)` | `driver = "minimax.wasm"` | |
| `minimax_m2(size=m2p5)` | `driver = "minimax.wasm"` | |
| `minimax_m2(size=m2p7)` | `driver = "minimax.wasm"` | |
| `minimax_m3(experts=8,layers=6,size=m3)` | `driver = "minimax.wasm"` | |
| `minimax_m3(experts=8,layers=6,size=m3p1_flash)` | `driver = "minimax.wasm"` | |
| `minimax_m3(size=m3)` | `driver = "minimax.wasm"` | |
| `minimax_m3(size=m3p1_flash)` | `driver = "minimax.wasm"` | |
| `mistral3(size=devstral_small_24b)` | `driver = "inst.wasm"` | |
| `mistral3(size=devstral_small_2_24b)` | `driver = "inst.wasm"` | |
| `mistral3(size=ministral3_14b)` | `driver = "inst.wasm"` | |
| `mistral3(size=ministral3_14b_reasoning)` | `driver = "inst.wasm"` | |
| `mistral3(size=ministral3_3b)` | `driver = "inst.wasm"` | |
| `mistral3(size=ministral3_3b_reasoning)` | `driver = "inst.wasm"` | |
| `mistral3(size=ministral3_8b)` | `driver = "inst.wasm"` | |
| `mistral3(size=ministral3_8b_reasoning)` | `driver = "inst.wasm"` | |
| `mistral3(size=ministral_8b)` | `driver = "inst.wasm"` | |
| `mistral3(size=small_3p1_24b)` | `driver = "inst.wasm"` | |
| `mistral5(size=flash)` | `driver = "inst.wasm"` | |
| `mistral5(size=nano)` | `driver = "inst.wasm"` | |
| `modernbert(size=base)` | `driver = "embed.wasm"` | |
| `modernbert(size=large)` | `driver = "embed.wasm"` | |
| `moondream2` | `driver = "turns.wasm"` | A last user message opening on `<\|md_reserved_0\|>detect<\|md_reserved_1\|> <object>` or `<\|md_reserved_0\|>point<\|md_reserved_1\|> <object>` is answered as boxes or points in the picture's pixels (`places`), as the release reads a task: that message and its picture alone (earlier turns unread; a system message is refused, as in a chat), greedily, at most 50 places within `max_tokens`. |
| `moonshine` | `driver = "asr.wasm"` (`/v1/audio/transcriptions`) | |
| `moss_audio` | `driver = "chatml.wasm"` | hears a user's `input_audio` (a base64 sound file) and `audio_url` parts beside its text, as long as its context holds: some 45 minutes |
| `moss_image` | `driver = "latent.wasm"` | MOSS-Image-SFT, or -Base: one program. Draws a prompt's text, in English and Chinese, and a JSON layout sent as its prompt; made for 1 to 2 megapixels, any multiple of 16 a side. Its unconditional skips block 22, as its release's does (`"negative_skip_layers": []` turns it off). Reads no reference |
| `moss_transcribe` | `driver = "asr.wasm"` (`/v1/audio/transcriptions`) | English; of a meeting of several voices it leaves out lines: `moss_transcribe_diarize` keeps them |
| `moss_transcribe_diarize` | `driver = "asr.wasm"` (`/v1/audio/transcriptions`) | says who speaks when: `json` and `text` are as it writes, `[0.48][S01]Welcome.[1.66]`, `verbose_json` states each segment's `speaker`, and `srt` and `vtt` open each cue with it; `prompt` is the words to listen for; a clip longer than its context holds is refused, its speakers being numbered within one pass |
| `moss_sound2(size=1p3b)` | `driver = "latent.wasm"` (at `/v1/audio/generations`) | sounds of at most 30 `seconds` (10), 48 kHz mono, not speech; it draws all 30 whatever is asked, so a short one takes as long. Its sound VAE is HunyuanVideo-Foley's by its digest, under the [Tencent Hunyuan Community License](https://huggingface.co/tencent/HunyuanVideo-Foley/blob/main/LICENSE), which grants nothing in the European Union, the United Kingdom and South Korea: check its terms before serving |
| `moss_tts(size=8b)` | `driver = "tts.wasm"` (`/v1/audio/speech`) | `voice` is `default`, one the `seed` finds, or one of the route's `references`; `instructions` and `language` (`French`) are told to the model, and `seconds`, a wished length; `context` is what was said before, which it goes on from; a text is cleaned as v1.5's release cleans one, which `normalize: false` leaves out, as MOSS-TTS before it does; its import also reads `OpenMOSS-Team/MOSS-Audio-Tokenizer`, from a folder `audio_tokenizer` beside its own files or fetched; at most 4096 frames (327 s) |
| `moss_tts(size=dialogue_8b)` | `driver = "tts.wasm"` (`/v1/audio/speech`) | as `size=8b`, its `input` a dialogue whose lines open on `[S1]` to `[S5]`; `voice` names a reference for each speaker, commas between them, and one's words are read; no `seconds` |
| `moss_tts(size=sound_8b)` | `driver = "tts.wasm"` (`/v1/audio/speech`) | `input` describes a sound, `seconds` (10) long; `voice` is `default`; codec as `size=8b`; its release states nothing that tells it from `dialogue_8b`: import it with `--arch moss_tts.poem -a size=sound_8b` |
| `moss_tts(size=voice_1p7b)` | `driver = "tts.wasm"` (`/v1/audio/speech`) | speaks in the voice `instructions` describe; `voice` is `default`; codec as `size=8b` |
| `moss_tts_local(size=nano)` | `driver = "tts.wasm"` (`/v1/audio/speech`) | 48 kHz in stereo (`pcm` is their mean); `voice` is `default`, one the `seed` finds, or one of the route's `references`; its import also reads `OpenMOSS-Team/MOSS-Audio-Tokenizer-Nano`, from a folder `audio_tokenizer` beside its own files or fetched; its release often stops before a long text ends: here one is said in pieces of a few sentences, in one voice, and an unlikely end too soon isn't drawn, unless `early_end` is `true`; at most 4096 frames (327 s) |
| `moss_tts_local(size=realtime)` | `driver = "tts.wasm"` (`/v1/audio/speech`) | `voice` is `default`, one the `seed` finds, or one of the route's `references`; its import also reads `OpenMOSS-Team/MOSS-Audio-Tokenizer`, from a folder `audio_tokenizer` beside its own files or fetched; `context` is the conversation before, each turn its `role` (`user`, `assistant`), `text` and `audio`; a text can come while it is spoken: a body of `application/x-ndjson` without a length, first the request, then `{"input": "more"}` a line, spoken as it comes until the body ends or brings nothing for `idle_ms` (10000), to a client that reads while it sends (`curl -T -`; others get it all the same, once they have sent); can be the `speech` of `realtime.wasm` |
| `moss_tts_local(size=v1)` | `driver = "tts.wasm"` (`/v1/audio/speech`) | as `moss_tts(size=8b)` |
| `moss_tts_local(size=v1p5)` | `driver = "tts.wasm"` (`/v1/audio/speech`) | 48 kHz in stereo; `voice` is `default`, one the `seed` finds, or one of the route's `references`; `instructions` and `language` are told to the model; its import also reads `OpenMOSS-Team/MOSS-Audio-Tokenizer-v2`, from a folder `audio_tokenizer` beside its own files or fetched; at most 4096 frames (327 s) |
| `moss_vl` | `driver = "chatml.wasm"` | reads pictures and clips, a clip at a frame a second with its times, at most 256 frames; a conversation's pictures share one budget of pixels and its clips another. Limits: a sequence holds its pictures ahead of its text, so a conversation with pictures is read whole at each turn, none of it kept from the last; and a picture's rows, read by twelve of the 48 layers, hold a slot in all of them, four times the memory those twelve need (by its size, a minute of 720p takes about 10 GB of kv in bf16, a clip at the release's largest about 39 GB). A kv list of the pictures' own, which only those layers fill, would lift both. `size=realtime` answers them too, and watches a stream through `realtime.wasm` |
| `mova(size=360p)` | `driver = "latent.wasm"` (at `/v1/videos/generations`) | a clip and its sound (48 kHz mono, in an `mp4`) from a picture, `first_frame`, cut about its centre to the clip's shape: a request without one is refused (for a text alone its makers send a plain white one). Its sound VAE is as `moss_sound2`'s: check that license before serving |
| `mova(size=720p)` | `driver = "latent.wasm"` (at `/v1/videos/generations`) | as `size=360p` |
| `moss_vl(size=realtime)` | `driver = "realtime.wasm"` (`/v1/realtime`) | watches a stream of frames and speaks when it sees fit ([a model that watches](#a-model-that-watches-metawatch)); import `OpenMOSS-Team/MOSS-VL-Realtime` with `-a size=realtime`. After a cut it answers from the last 60 seconds of frames and the conversation's words. `chatml.wasm` serves its chats |
| `muse_glimmer(size=30b)` | `driver = "muse.wasm"` | |
| `muse_glimmer(size=1p5_30b)` | `driver = "muse.wasm"` | |
| `muse_spark(size=open)` | `driver = "muse.wasm"` | |
| `nanbeige4` | `driver = "chatml.wasm"` | |
| `nemotron_asr` | `driver = "asr.wasm"` (`/v1/audio/transcriptions`) | |
| `nemotron_h(size=nano)` | `driver = "nemotron.wasm"` | |
| `nemotron_h(size=nano_4b)` | `driver = "nemotron.wasm"` | |
| `nemotron_h(size=cascade3_30b)` | `driver = "nemotron.wasm"` | |
| `nemotron_h(size=super)` | `driver = "nemotron.wasm"` | |
| `nemotron_h(size=ultra)` | `driver = "nemotron.wasm"` | |
| `nomic_embed(size=gte_multilingual_base)` | `driver = "embed.wasm"` | |
| `nomic_embed(size=snowflake_arctic_embed_l_v2p0)` | `driver = "embed.wasm"` | |
| `nomic_embed(size=text_v1p5)` | `driver = "embed.wasm"` | |
| `omnivoice` | `driver = "tts.wasm"` (`/v1/audio/speech`) | `voice` is `auto`, `female`, `male`, `british_female`, `american_male` or `whisper`, or one of the route's `references`, a clip (3 to 10 s, its makers advise) and what it says. Its weights are CC-BY-NC, its codec under the [Boson Higgs Audio 2 license](https://huggingface.co/k2-fsa/OmniVoice/blob/main/audio_tokenizer/LICENSE): check their terms before serving |
| `p_image(size=oss)` | `driver = "latent.wasm"` | an edit reads 1 to 8 pictures: the first is edited, the prompt names them `<Picture 1>`, `<Picture 2>`; with no `size` it is drawn at the first one's, 4 megapixels at least. It reads each at about 1000 tokens: four fit the default context, more take a larger one (`[engine] max_context = 9216` for eight) and the memory for it (at `u4g64`, 44 GiB held six, not eight). It edits best told what changes and what stays: `Edit <Picture 1>. The cap is red. Keep the face and the background exactly as they are.` |
| `paddleocr_vl` | `driver = "turns.wasm"` | |
| `parakeet` | `driver = "asr.wasm"` (`/v1/audio/transcriptions`) | |
| `phi2` | `driver = "turns.wasm"` | |
| `phi4(size=14b)` | `driver = "turns.wasm"` | |
| `phi4(size=14b_reasoning)` | `driver = "turns.wasm"` | |
| `phi4(size=mini_3p8b)` | `driver = "turns.wasm"` | |
| `phi4(size=mini_reasoning)` | `driver = "turns.wasm"` | |
| `qwen25(size=0p5b)` | `driver = "chatml.wasm"` | |
| `qwen25(size=14b)` | `driver = "chatml.wasm"` | |
| `qwen25(size=1p5b)` | `driver = "chatml.wasm"` | |
| `qwen25(size=32b)` | `driver = "chatml.wasm"` | |
| `qwen25(size=3b)` | `driver = "chatml.wasm"` | |
| `qwen25(size=72b)` | `driver = "chatml.wasm"` | |
| `qwen25(size=7b)` | `driver = "chatml.wasm"` | |
| `qwen25(size=qwq_32b)` | `driver = "chatml.wasm"` | |
| `qwen25(size=r1_distill_14b)` | `driver = "deepseek.wasm"` | |
| `qwen25(size=r1_distill_1p5b)` | `driver = "deepseek.wasm"` | |
| `qwen25(size=r1_distill_32b)` | `driver = "deepseek.wasm"` | |
| `qwen25(size=r1_distill_7b)` | `driver = "deepseek.wasm"` | |
| `qwen25_vl` | `driver = "chatml.wasm"` | |
| `qwen3(size=0p6b)` | `driver = "chatml.wasm"` | |
| `qwen3(size=14b)` | `driver = "chatml.wasm"` | |
| `qwen3(size=1p7b)` | `driver = "chatml.wasm"` | |
| `qwen3(size=32b)` | `driver = "chatml.wasm"` | |
| `qwen3(size=4b)` | `driver = "chatml.wasm"` | |
| `qwen3(size=4b_2507)` | `driver = "chatml.wasm"` | |
| `qwen3(size=4b_2507_thinking)` | `driver = "chatml.wasm"` | |
| `qwen3(size=8b)` | `driver = "chatml.wasm"` | |
| `qwen3(size=r1_0528_8b)` | `driver = "deepseek.wasm"` | |
| `qwen35` | `driver = "chatml.wasm"` | |
| `qwen35(size=d4b)` | `driver = "chatml.wasm"` | |
| `qwen35(size=3p8_27b)` | `driver = "chatml.wasm"` | |
| `qwen35(size=3p8_max)` | `driver = "chatml.wasm"` | |
| `qwen35(size=coder_next)` | `driver = "chatml.wasm"` | |
| `qwen35(size=next_80b_a3b)` | `driver = "chatml.wasm"` | |
| `qwen35(size=next_80b_a3b_thinking)` | `driver = "chatml.wasm"` | |
| `qwen35(size=ornith1p5_397b)` | `driver = "chatml.wasm"` | |
| `qwen35(size=ornith1p5_9b)` | `driver = "chatml.wasm"` | |
| `qwen35(size=ornith1p5_35b_a3b)` | `driver = "chatml.wasm"` | |
| `qwen36_bonsai(size=27b_2p5)` | `driver = "chatml.wasm"` | |
| `qwen3_asr` | `driver = "asr.wasm"` (`/v1/audio/transcriptions`) | |
| `qwen3_embed(size=embedding_0p6b)` | `driver = "embed.wasm"` | |
| `qwen3_embed(size=embedding_4b)` | `driver = "embed.wasm"` | |
| `qwen3_embed(size=embedding_8b)` | `driver = "embed.wasm"` | |
| `qwen3_embed(size=reranker_0p6b)` | `driver = "embed.wasm"` | `/v1/rerank`, its score P(yes): the sigmoid of its "yes" logit less its "no". |
| `qwen3_embed(size=reranker_4b)` | `driver = "embed.wasm"` | `/v1/rerank`, its score P(yes): the sigmoid of its "yes" logit less its "no". |
| `qwen3_embed(size=reranker_8b)` | `driver = "embed.wasm"` | `/v1/rerank`, its score P(yes): the sigmoid of its "yes" logit less its "no". |
| `qwen3_moe(size=235b_a22b)` | `driver = "chatml.wasm"` | |
| `qwen3_moe(size=235b_a22b_2507)` | `driver = "chatml.wasm"` | |
| `qwen3_moe(size=235b_a22b_2507_thinking)` | `driver = "chatml.wasm"` | |
| `qwen3_moe(size=30b_a3b)` | `driver = "chatml.wasm"` | |
| `qwen3_moe(size=30b_a3b_2507)` | `driver = "chatml.wasm"` | |
| `qwen3_moe(size=30b_a3b_2507_thinking)` | `driver = "chatml.wasm"` | |
| `qwen3_moe(size=coder_30b_a3b)` | `driver = "chatml.wasm"` | |
| `qwen3_moe(size=coder_480b_a35b)` | `driver = "chatml.wasm"` | |
| `qwen3_tts` | `driver = "tts.wasm"` (`/v1/audio/speech`) | |
| `qwen3_tts(size=1p7b_base)` | `driver = "tts.wasm"` (`/v1/audio/speech`) | `Qwen/Qwen3-TTS-12Hz-1.7B-Base` (`0p6b_base`: the 0.6B): it holds no voices, `voice` is one of the route's `references`, a clip (3 s will do) and what it says; without that `text` it takes the speaker alone, less like |
| `qwen3_tts(size=1p7b_design)` | `driver = "tts.wasm"` (`/v1/audio/speech`) | `Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign`: `instructions` describe the voice ("a warm, low male voice, unhurried"), and it holds none by name: `voice` is `default` |
| `qwen3_vl` | `driver = "chatml.wasm"` | |
| `qwen3_vl(size=235b_a22b_thinking)` | `driver = "chatml.wasm"` | |
| `qwen3_vl(size=2b_thinking)` | `driver = "chatml.wasm"` | |
| `qwen3_vl(size=30b_a3b_thinking)` | `driver = "chatml.wasm"` | |
| `qwen3_vl(size=32b_thinking)` | `driver = "chatml.wasm"` | |
| `qwen3_vl(size=4b_thinking)` | `driver = "chatml.wasm"` | |
| `qwen3_vl(size=8b_thinking)` | `driver = "chatml.wasm"` | |
| `qwen4(size=35b_a3b)` | `driver = "qwen4.wasm"` | |
| `qwen4(size=3p8_flash_next)` | `driver = "chatml.wasm"` | |
| `qwen_image(size=2p1)` | `driver = "latent.wasm"` | `edit = true` among its arguments (at import, and in `[model] args`) has it edit a picture too, one a request, scaled to about a megapixel; as large a one is drawn, with no `size` in the picture's shape. At `u4g64` it takes 40 GiB with `largest = 1114112` beside it, which holds every picture drawn to that megapixel, and `[engine] max_context = 8448`; an edit past what the state holds beside another is answered 503. |
| `sd15` | `driver = "latent.wasm"` | |
| `sd35(size=large)` | `driver = "latent.wasm"` | |
| `sd35(size=medium)` | `driver = "latent.wasm"` | |
| `sdxl` | `driver = "latent.wasm"` | |
| `siglip2` | `driver = "embed.wasm"` | |
| `stable_audio(size=open_1p0)` | `driver = "latent.wasm"` (at `/v1/audio/generations`) | |
| `t5` | `driver = "seq2seq.wasm"` | |
| `unlimited_ocr` | `driver = "turns.wasm"` | |
| `unlimited_ocr(size=svg_3b)` | `driver = "turns.wasm"` | |
| `voxcpm2` | `driver = "tts.wasm"` (`/v1/audio/speech`) | `voice` is `default`, one the `seed` draws, or one of the route's `references`, a clip and what it says; without that `text` it takes the voice but not the manner |
| `wan2(size=i2v_a14b)` | `driver = "latent.wasm"` (at `/v1/videos/generations`) | a clip from a picture, `first_frame`, stretched onto it; naming no size, it is drawn at 832x480's pixels in the picture's shape |
| `wan2(size=t2v_1p3b)` | `driver = "latent.wasm"` (at `/v1/videos/generations`) | |
| `wav2vec2(size=base_960h)` | `driver = "asr.wasm"` (`/v1/audio/transcriptions`) | English capitals, as its labels are |
| `whisper` | `driver = "asr.wasm"` (`/v1/audio/transcriptions`) | |
| `xlm_roberta(size=bge_m3)` | `driver = "embed.wasm"` | |
| `xlm_roberta(size=bge_reranker_v2_m3)` | `driver = "embed.wasm"` | `/v1/rerank`, its score the sigmoid of its one label. |
| `xlm_roberta(size=multilingual_e5_large)` | `driver = "embed.wasm"` | |
| `z_image(size=turbo)` | `driver = "latent.wasm"` | |
| `zonos3` | `driver = "zonos.wasm"` (`/v1/audio/speech`) | import `Zyphra/ZONOS3-Mini-hf`: the release's other forms hold no codec and do not speak; `voice` is one of its 27, or one of the route's `references`, a clip whose first 30 s it speaks like (text in another language than the clip's may come out garbled); numbers, dates and the like in `input` are written out as they are spoken, by its release's normalizer, in the request's `language` (43 of them; `en_us` where it names none); English is ready, another language takes 0.05 to 0.7 s more before a request's first word |
| `zonos3(size=small)` | `driver = "zonos.wasm"` (`/v1/audio/speech`) | import `Zyphra/ZONOS3-Small`'s `zonos3/` files, one precision of its experts, beside the root's `tokenizer.json`; it holds no voices: `voice` is `default`, one the `seed` draws and `instructions` describe, or one of the route's `references`, a clip of 1 to 68 s and what it says; `[speaker:1]` in `input` turns to another speaker; it reads no `[pause:s]` and transcribes nothing here |

A chat model whose meta states `video` takes `video_url` parts beside its
pictures (Gemini's `inlineData` and `fileData` of `video/*` too), a `data:` or
http(s) URL of at most 64 MiB: a y4m, a GIF, an mp4 or QuickTime file of 8-bit
progressive H.264, and, where `ffmpeg` is on the server's path, HEVC, AV1, VP8
and VP9, in those, WebM, Matroska and AVI. It looks as often as its release
does, or as `mm_processor_kwargs` (`fps`, `num_frames`) asks. A video's sound is
not heard, and the reply says so: `x-video-sound: unheard`, and
`usage.prompt_tokens_details.video_sound` in a chat completion.

Known gaps against the release templates:

- `deepseek3(size=v3p2)`, `deepseek4`: think unless asked not to
  (`think_default = false` flips it); no tools.
- `mimo2_*`: template of the public `-RL`/`-MOPD` releases, assumed for the rest.
- `mistral5`: `reasoning_effort` `minimal` and `xhigh` read as `low` and `max`,
  which the release refuses; a JSON `response_format` is held only once the
  model closes a `[THINK]` block.
- `muse_glimmer`: a forced `tool_choice` is refused,
  and a chat's `response_format` document is stated, not grammar-held.
- `muse_spark`: as `muse_glimmer`.
