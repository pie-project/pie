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
  and `/v1/rerank` (a reranker's, as its meta's `rerank` pairs and scores)
- `latent`: `/v1/images/generations` (diffusion models) and
  `/v1/images/edits` (its pictures read in the model's `reference` stream;
  for a model with none, or where the request names a `strength`, its one
  picture is where the drawing starts, redrawn as far as `strength` says and
  only where a `mask` is transparent, the rest encoded and decoded with it, not
  pasted back, so its pixels move a little; for FLUX.2 [klein], a `mask` draws
  over the first picture while the model reads it, and any others, as
  references; for a one-step restorer, a super-resolution model, its one picture drawn
  larger, at a `size` of the picture's sides times a factor the model
  states, its prompt not read),
  `/v1/audio/generations` for one whose latent decodes to audio (`lyrics`
  where it sings them; made over a WAV sent as `audio`), and
  `/v1/videos/generations` for one whose latent is a clip (one naming no
  length is its release's, cut to what the load seats, then, naming no size
  either, drawn smaller, as `x-drawn-smaller: size=832x480 frames=21
  default=832x480 default_frames=81` says, or in a JSON reply, a picture's
  too, the field `drawn_smaller`;
  drawn over a y4m or a GIF sent as `video`)
- `florence`: Florence-2 tasks over the chat API
- `seq2seq`: a text encoder-decoder (T5, BART) over the chat and completions APIs
- `asr`: `/v1/audio/transcriptions`, `/v1/audio/translations`
  (a transcript kept short of its audio, a pass stopping at the most tokens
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
  earlier turns, each `{"voice", "text", "audio"}`, the audio a base64 WAV)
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

### One model that listens while it speaks (`meta.duplex`)

The client streams 16-bit mono at the model's rate and gets the same back:

```toml
[routes."/v1/realtime"]
driver = "realtime.wasm"
args = { instructions = "You are Ann.", references = { ann = { audio = "<base64 WAV>" } } }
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
| `ace_music(size=v1_flash)` | `driver = "latent.wasm"` (at `/v1/audio/generations`) | `prompt` is the style and `lyrics` the words, with `[Verse]` tags; none, or tags alone, make an instrumental; `seconds` at most 600, or none for the length the song's own plan gives it, and a sequence holds the whole song (`max_context = 20480` for the longest); `decoder_dtype=f16` is the release's own decoder (CUDA), nearer its sound than the bf16 every backend runs; no score, cover or voice is read. [ACE Music Community License](https://huggingface.co/ACE-Music/ACE-Music-V1-Flash/blob/main/LICENSE): offering it to others as a music service, or past 500,000 USD of revenue a year, takes a licence of its makers, a product shows "ACE Music" with a link to `https://acemusic.ai`, and its songs train no other model |
| `bart` | `driver = "seq2seq.wasm"` | |
| `bert(size=all_minilm_l6_v2)` | `driver = "embed.wasm"` | |
| `bert(size=all_mpnet_base_v2)` | `driver = "embed.wasm"` | Serves 512 tokens; its library cuts a text at 384, past which its makers did not train it. |
| `bert(size=bge_base_en_v1p5)` | `driver = "embed.wasm"` | |
| `bert(size=bge_large_en_v1p5)` | `driver = "embed.wasm"` | |
| `bert(size=bge_small_en_v1p5)` | `driver = "embed.wasm"` | |
| `chatterbox` | `driver = "tts.wasm"` (`/v1/audio/speech`) | speaks in the one voice its checkpoint holds |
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
| `dots3_note(size=prev)` | `driver = "invoke.wasm"` | |
| `ergo` | `driver = "ergo.wasm"` | |
| `ernie5` | `driver = "invoke.wasm"` | |
| `f5_tts` | `driver = "tts.wasm"` (`/v1/audio/speech`) | `voice` is one of the route's `references` |
| `falcon` | `driver = "turns.wasm"` | |
| `falcon(size=7b_instruct)` | `driver = "turns.wasm"` | |
| `fish_drama3` | `driver = "tts.wasm"` (`/v1/audio/speech`) | import `fishaudio/drama-3` with its `codec.pth` written as `codec.safetensors` beside the shards, without which it does not speak; `voice` is a speaker, `0` to `15`, and `input` may turn to another by its tag (`<\|speaker:3\|>`), where a sampled turn can hold a pause of many seconds, as the release's own does; long `input` is spoken in one go, to at most 2048 frames (95 s), where the release speaks it in chunks, and what is cut there says so; no voice is cloned from a clip. [Fish Audio Community License](https://huggingface.co/fishaudio/drama-3/blob/main/LICENSE): check its terms before serving |
| `fish_realtime(size=mini_thinker)` | `driver = "chatml.wasm"` | hears a user's `input_audio` (base64 WAV) and `audio_url` parts beside its text; the clips of earlier turns are kept and not heard again, but for the latest, which the next turn may hear once more. [Fish Audio Community License](https://huggingface.co/fishaudio/realtime1-mini-thinker/blob/main/LICENSE): commercial use at USD 500,000 of yearly revenue or more, and serving it to others, need a written license. The `mini_atd` size, a turn detector, runs with `examples/turn-detection` |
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
| `gemma4(size=e2b)` | `driver = "gemma.wasm"` | |
| `gemma4(size=e4b)` | `driver = "gemma.wasm"` | |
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
| `hunyuan4(size=preview)` | `driver = "hunyuan.wasm"` | |
| `hunyuan4(size=v4p1_flash)` | `driver = "hunyuan.wasm"` | |
| `hunyuan_video(size=13b)` | `driver = "latent.wasm"` (at `/v1/videos/generations`) | |
| `infix` | `driver = "turns.wasm"` | |
| `inkling` | `driver = "inkling.wasm"` | |
| `inkling2` | `driver = "inkling.wasm"` | |
| `inkling2(size=neutrino2)` | `driver = "inkling.wasm"` | |
| `inkling2(size=small)` | `driver = "inkling.wasm"` | |
| `kandinsky_sr` | `driver = "latent.wasm"` (at `/v1/images/edits`) | its one picture drawn 1, 2 or 4 times larger; the prompt is not read |
| `kimi_k3(size=2p8t)` | `driver = "kimi.wasm"` | |
| `kimi_k3(size=k3p1_pro)` | `driver = "kimi.wasm"` | |
| `kokoro` | `driver = "tts.wasm"` (`/v1/audio/speech`) | `input` is phonemes: IPA as the release's G2P (misaki) writes them |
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
| `minimax_m2(size=m2p5)` | `driver = "minimax.wasm"` | |
| `minimax_m2(size=m2p7)` | `driver = "minimax.wasm"` | |
| `minimax_m3(experts=8,layers=6,size=m3)` | `driver = "minimax.wasm"` | |
| `minimax_m3(experts=8,layers=6,size=m3p1_flash)` | `driver = "minimax.wasm"` | |
| `minimax_m3(size=m3)` | `driver = "minimax.wasm"` | |
| `minimax_m3(size=m3p1_flash)` | `driver = "minimax.wasm"` | |
| `mistral3(size=devstral_small_24b)` | `driver = "inst.wasm"` | |
| `mistral3(size=ministral_8b)` | `driver = "inst.wasm"` | |
| `mistral3(size=small_3p1_24b)` | `driver = "inst.wasm"` | |
| `mistral5(size=flash)` | `driver = "inst.wasm"` | |
| `mistral5(size=nano)` | `driver = "inst.wasm"` | |
| `modernbert(size=base)` | `driver = "embed.wasm"` | |
| `modernbert(size=large)` | `driver = "embed.wasm"` | |
| `moondream2` | `driver = "turns.wasm"` | A last user message opening on `<\|md_reserved_0\|>detect<\|md_reserved_1\|> <object>` or `<\|md_reserved_0\|>point<\|md_reserved_1\|> <object>` is answered as boxes or points in the picture's pixels (`places`), as the release reads a task: that message and its picture alone (earlier turns unread; a system message is refused, as in a chat), greedily, at most 50 places within `max_tokens`. |
| `moonshine` | `driver = "asr.wasm"` (`/v1/audio/transcriptions`) | |
| `muse_glimmer(size=30b)` | `driver = "muse.wasm"` | |
| `muse_glimmer(size=1p5_30b)` | `driver = "muse.wasm"` | |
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
| `omnivoice` | `driver = "tts.wasm"` (`/v1/audio/speech`) | `voice` is `auto`, `female`, `male`, `british_female`, `american_male` or `whisper`; no voice is cloned from a clip. Its weights are CC-BY-NC, its codec under the [Boson Higgs Audio 2 license](https://huggingface.co/k2-fsa/OmniVoice/blob/main/audio_tokenizer/LICENSE): check their terms before serving |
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
| `qwen35(size=next_80b_a3b)` | `driver = "chatml.wasm"` | |
| `qwen35(size=next_80b_a3b_thinking)` | `driver = "chatml.wasm"` | |
| `qwen35(size=ornith1p5_397b)` | `driver = "chatml.wasm"` | |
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
| `voxcpm2` | `driver = "tts.wasm"` (`/v1/audio/speech`) | speaks in one voice |
| `wan2(size=t2v_1p3b)` | `driver = "latent.wasm"` (at `/v1/videos/generations`) | |
| `wav2vec2(size=base_960h)` | `driver = "asr.wasm"` (`/v1/audio/transcriptions`) | English capitals, as its labels are |
| `whisper` | `driver = "asr.wasm"` (`/v1/audio/transcriptions`) | |
| `xlm_roberta(size=bge_m3)` | `driver = "embed.wasm"` | |
| `xlm_roberta(size=bge_reranker_v2_m3)` | `driver = "embed.wasm"` | `/v1/rerank`, its score the sigmoid of its one label. |
| `xlm_roberta(size=multilingual_e5_large)` | `driver = "embed.wasm"` | |
| `z_image(size=turbo)` | `driver = "latent.wasm"` | |
| `zonos3` | `driver = "tts.wasm"` (`/v1/audio/speech`) | import `Zyphra/ZONOS3-Mini-hf`: the release's other forms hold no codec and do not speak; `voice` is one of its 27, or one of the route's `references`, a clip whose first 30 s it speaks like (text in another language than the clip's may come out garbled); `input` is read as written: numbers, dates and abbreviations are the client's to spell out (the release's text normalizer is not run) |
| `zonos3(size=small)` | `driver = "tts.wasm"` (`/v1/audio/speech`) | import `Zyphra/ZONOS3-Small`'s `zonos3/` files, one precision of its experts, beside the root's `tokenizer.json`; it holds no voices: `voice` is `default`, one the `seed` draws and `instructions` describe, or one of the route's `references`, a clip of 1 to 68 s and what it says; `[speaker:1]` in `input` turns to another speaker; it reads no `[pause:s]` and transcribes nothing here |

Known gaps against the release templates:

- `deepseek3(size=v3p2)`, `deepseek4`: think unless asked not to
  (`think_default = false` flips it); no tools.
- `mimo2_*`: template of the public `-RL`/`-MOPD` releases, assumed for the rest.
- `mistral5`: `reasoning_effort` `minimal` and `xhigh` read as `low` and `max`,
  which the release refuses; a JSON `response_format` is held only once the
  model closes a `[THINK]` block.
- `muse_glimmer`: no video; a forced `tool_choice` is refused,
  and a chat's `response_format` document is stated, not grammar-held.
