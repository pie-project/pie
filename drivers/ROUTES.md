# Routes by model

A fine-tune takes the line of the release it was tuned from, unless it ships a
template of its own.

| Model | Driver | Notes |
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
| `moss_vl(size=realtime)` | `driver = "realtime.wasm"` (`/v1/realtime`) | watches a stream of frames and speaks when it sees fit ([live video watching](realtime/README.md#live-video-watching-metawatch)); import `OpenMOSS-Team/MOSS-VL-Realtime` with `-a size=realtime`. After a cut it answers from the last 60 seconds of frames and the conversation's words. `chatml.wasm` serves its chats |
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
| `qwen35(size=ornith1p5_9b)` | `driver = "chatml.wasm"` | |
| `qwen35(size=ornith1p5_35b_a3b)` | `driver = "chatml.wasm"` | |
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
