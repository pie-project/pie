# Drivers

A driver is the program that serves HTTP paths of a model: it reads the
request, writes the prompt as the release's chat template does, and reads the
answer back. Which one serves which paths is the configuration's to say, by
path prefix; a request goes to the route of its path's longest prefix:

```toml
[routes]
"/" = { driver = "chatml.wasm", args = { format = "qwen3" } }
"/v1/embeddings" = "embed.wasm"
```

A driver is a file among the install's (`share/pie/drivers/`) or a path to a
component of your own (one with a `/`); `--driver chatml.wasm` mounts one at
`/`. With no route, every path but the gateway's own `/_pie/*` answers 404;
`pie run` needs none.

A route's `args` are its driver's own, handed to it with each request. A driver that writes more than one release's
template is told which by `format`, and refuses a request where it is missing or
unknown, listing those it has. Any other key changes one thing the format says,
for a fine-tune whose template differs there. A chat route's `model` is
the id `GET /v1/models` lists (unstated, the deployment's name).

`stop` in place of a `format` is a base model's: `turns` completes text up to that
token and refuses a chat.

## A text driver

Each chat driver is one model family over `compat`, the library every driver
shares: the HTTP API codecs (OpenAI's chat completions, completions and
responses, Anthropic's messages, Gemini's `generateContent`), each family's
chat formats (`compat::formats`), and the leaf functions a turn is made of
(`compat::turn`). A driver's `serve` reads the request, loads its model from
the route's `args`, and serves it:

```rust
#[inferlet::driver]
async fn serve(
    req: inferlet::Request,
    args: serde_json::Value,
) -> Result<inferlet::Response, inferlet::Response> {
    let (call, model) = compat::turn::open(&req, &args, false, Model::load)?;
    let reply = compat::turn::serve(call, &model.stops, |protocol, req, host| {
        model.open(protocol, req, host)
    });
    Ok(reply.await)
}
```

`turn::open` reads the request (its pictures too, where the third argument
says the family places them) and the model `load` makes of the `args`; a
request it refuses is answered in its protocol's shape, and arguments `load`
refuses are a server error. `turn::serve` generates each choice (sampling,
drafting, logprobs, stop tokens and stop sequences, the stream's events) and
sends the reply, given what is the family's own:

- the tokens that end its turn;
- `open`: one choice's prompt (`compat::prompt`, which counts the tokens it
  puts ahead of a completion's text, those its echo does not spell), the
  grammar its answer is held to, and the reader of its answer
  (`turn::Opened`).

A request the template cannot hold is refused by `open`, as a
`compat::ApiError` in the request's own API shape (`protocol.invalid`); a
failure of the model's is a server error in that shape too, 503 where the
pool is full.

The reader implements `compat::demux::Read`: it takes the answer a token at
a time and gives back `Event`s (reasoning, content, a tool call). A family
whose demux reads as `inferlet::demux` does wraps it in `Named`, which names
each call for the response and can write a call's arguments as the family
types them. A demux of its own implements `Read` (or `Unnamed`, under
`Named`) itself. `compat::tools` reads the calls the releases spell as
Python call lists or as XML elements.

`compat::guide` holds what a grammar is that no family owns: the call a
`tool_choice` forces, a `response_format`'s document or structural tag, and
how the two exclude each other. A family writes its calls' grammar (or holds
a document its own way) and leaves the rest to it. `compat::demux::past_thinking`
holds a whole-answer grammar past the thinking block that a cue opened.

A family's tests read an answer whole through `compat::turn::answer`, which
runs the same stop filter and call naming as a served reply.

## The drivers that answer no chat

- `embed`: OpenAI's `/v1/embeddings` over a model that pools each input to a
  vector.
- `latent`: OpenAI's `/v1/images/generations` over a diffusion model.
- `florence`: Florence-2's tasks over the OpenAI chat API.
- `asr`: OpenAI's `/v1/audio/transcriptions` and `/v1/audio/translations`
  over a Whisper-encoder speech model whose meta states its hearing and turn
  (`qwen3_asr`); the upload stays a blob the host decodes.
- `tts`: OpenAI's `/v1/audio/speech` over a speech model whose meta states its speakers, languages and turn (`qwen3_tts`).

```toml
[routes]
"/v1/audio/transcriptions" = "asr.wasm"
"/v1/audio/translations" = "asr.wasm"
"/v1/audio/speech" = "tts.wasm"
```

Each states its route's `args` in its crate's documentation.

## The lines of each model

A fine-tune takes the lines of the release it was tuned from, unless it ships a
template of its own.

| Model | | |
|---|---|---|
| `bert(size=all_minilm_l6_v2)` | `driver = "embed.wasm"` | |
| `bert(size=all_mpnet_base_v2)` | `driver = "embed.wasm"` | |
| `bert(size=bge_base_en_v1p5)` | `driver = "embed.wasm"` | |
| `bert(size=bge_large_en_v1p5)` | `driver = "embed.wasm"` | |
| `bert(size=bge_small_en_v1p5)` | `driver = "embed.wasm"` | |
| `bert(size=mini)` | `driver = "embed.wasm"` | |
| `deepseek3(size=r1)` | `driver = "deepseek.wasm"` | `args = { format = "r1" }` |
| `deepseek3(size=v3)` | `driver = "deepseek.wasm"` | `args = { format = "v3" }` |
| `deepseek3(size=v3p2)` | `driver = "deepseek.wasm"` | `args = { format = "v4" }` |
| `deepseek4(size=v41_flash)` | `driver = "deepseek.wasm"` | `args = { format = "v4" }` |
| `deepseek4(size=v41_flash_mini)` | `driver = "deepseek.wasm"` | `args = { format = "v4" }` |
| `deepseek4(size=v41_flash_trunc8)` | `driver = "deepseek.wasm"` | `args = { format = "v4" }` |
| `deepseek4(size=v4_flash)` | `driver = "deepseek.wasm"` | `args = { format = "v4" }` |
| `deepseek4(size=v4_flash_mini)` | `driver = "deepseek.wasm"` | `args = { format = "v4" }` |
| `deepseek4(size=v4_pro)` | `driver = "deepseek.wasm"` | `args = { format = "v4" }` |
| `deepseek4(size=v4_pro_mini)` | `driver = "deepseek.wasm"` | `args = { format = "v4" }` |
| `dots3_note(experts=16,layers=6)` | `driver = "invoke.wasm"` | `args = { format = "dots" }` |
| `dots3_note(size=prev)` | `driver = "invoke.wasm"` | `args = { format = "dots" }` |
| `ergo` | `driver = "ergo.wasm"` | |
| `ernie5` | `driver = "invoke.wasm"` | `args = { format = "ernie" }` |
| `falcon` | `driver = "turns.wasm"` | `args = { stop = "<\|endoftext\|>" }`; size=7b_instruct: `args = { format = "falcon" }` |
| `florence2` | `driver = "florence.wasm"` | |
| `flux(size=dev)` | `driver = "latent.wasm"` | `args = { format = "plain" }` |
| `flux(size=schnell)` | `driver = "latent.wasm"` | `args = { format = "plain" }` |
| `flux2(size=dev)` | `driver = "latent.wasm"` | `args = { format = "flux2" }` |
| `flux2(size=klein_4b)` | `driver = "latent.wasm"` | `args = { format = "flux2_klein" }` |
| `flux2(size=klein_9b)` | `driver = "latent.wasm"` | `args = { format = "flux2_klein" }` |
| `flux2(size=mini)` | `driver = "latent.wasm"` | `args = { format = "flux2_klein" }` |
| `flux2(size=mini_gqa)` | `driver = "latent.wasm"` | `args = { format = "flux2_klein" }` |
| `gemma2` | `driver = "gemma.wasm"` | `args = { format = "gemma2" }` |
| `gemma3` | `driver = "gemma.wasm"` | `args = { format = "gemma3" }` |
| `gemma4(size=12b)` | `driver = "gemma.wasm"` | `args = { format = "gemma4" }` |
| `gemma4(size=26b_a4b)` | `driver = "gemma.wasm"` | `args = { format = "gemma4" }` |
| `gemma4(size=31b)` | `driver = "gemma.wasm"` | `args = { format = "gemma4" }` |
| `gemma4(size=e2b)` | `driver = "gemma.wasm"` | `args = { format = "gemma4_e" }` |
| `gemma4(size=e4b)` | `driver = "gemma.wasm"` | `args = { format = "gemma4_e" }` |
| `gemma4(size=sim)` | `driver = "gemma.wasm"` | `args = { format = "gemma4_e" }` |
| `gigachat4(size=37b_a4b)` | `driver = "invoke.wasm"` | `args = { format = "gigachat" }` |
| `gigachat4(size=708b_a41b)` | `driver = "invoke.wasm"` | `args = { format = "gigachat" }` |
| `glm4(experts=16,layers=4,size=v45_air)` | `driver = "glm.wasm"` | `args = { format = "glm45" }` |
| `glm4(experts=16,layers=5,size=v47)` | `driver = "glm.wasm"` | `args = { format = "glm47" }` |
| `glm4(size=v45)` | `driver = "glm.wasm"` | `args = { format = "glm45" }` |
| `glm4(size=v45_air)` | `driver = "glm.wasm"` | `args = { format = "glm45" }` |
| `glm4(size=v46)` | `driver = "glm.wasm"` | `args = { format = "glm45" }` |
| `glm4(size=v47)` | `driver = "glm.wasm"` | `args = { format = "glm47" }` |
| `glm5(experts=8,layers=7,size=v53)` | `driver = "glm.wasm"` | `args = { format = "glm53" }` |
| `glm5(size=v53)` | `driver = "glm.wasm"` | `args = { format = "glm53" }` |
| `glm5_next(size=v53_flash)` | `driver = "glm.wasm"` | `args = { format = "glm53_flash" }` |
| `glm5_next(size=v53_flash_mini)` | `driver = "glm.wasm"` | `args = { format = "glm53_flash" }` |
| `gpt2` | `driver = "turns.wasm"` | `args = { stop = "<\|endoftext\|>" }` |
| `gpt_neox` | `driver = "turns.wasm"` | `args = { stop = "<\|endoftext\|>" }` |
| `gpt_oss` | `driver = "harmony.wasm"` | |
| `granite_docling` | `driver = "turns.wasm"` | `args = { format = "granite_docling" }` |
| `hunyuan4(size=mini)` | `driver = "hunyuan.wasm"` | |
| `hunyuan4(size=preview)` | `driver = "hunyuan.wasm"` | |
| `infix` | `driver = "turns.wasm"` | `args = { stop = "<｜end▁of▁sentence｜>" }` |
| `inkling` | `driver = "inkling.wasm"` | `args = { format = "inkling" }` |
| `inkling2` | `driver = "inkling.wasm"` | `args = { format = "inkling2" }` |
| `kimi_k3(size=k31_pro)` | `driver = "kimi.wasm"` | |
| `kimi_k3(size=k31_pro_mini)` | `driver = "kimi.wasm"` | |
| `kimi_k3(size=k3_2p8t)` | `driver = "kimi.wasm"` | |
| `kimi_k3(size=k3_l4)` | `driver = "kimi.wasm"` | |
| `kimi_k3(size=k3_mini)` | `driver = "kimi.wasm"` | |
| `krea2(size=12b)` | `driver = "latent.wasm"` | `args = { format = "krea2" }` |
| `krea2(size=mini)` | `driver = "latent.wasm"` | `args = { format = "krea2" }` |
| `lfm2_moe(size=24b_a2b)` | `driver = "lfm.wasm"` | `args = { format = "lfm25" }` |
| `lfm2_moe(size=8b_a1b)` | `driver = "lfm.wasm"` | `args = { format = "lfm2" }` |
| `lfm3` | `driver = "lfm.wasm"` | `args = { format = "lfm3" }` |
| `llama` | `driver = "turns.wasm"` | `args = { stop = "</s>" }` |
| `llama(size=2_13b_instruct)` | `driver = "inst.wasm"` | `args = { format = "sys" }` |
| `llama(size=2_70b_instruct)` | `driver = "inst.wasm"` | `args = { format = "sys" }` |
| `llama(size=2_7b_instruct)` | `driver = "inst.wasm"` | `args = { format = "sys" }` |
| `llama(size=mistral_7b_v0p1_instruct)` | `driver = "inst.wasm"` | `args = { format = "v1" }` |
| `llama(size=mistral_7b_v0p3_instruct)` | `driver = "inst.wasm"` | `args = { format = "v3" }` |
| `llama(size=mixtral_8x22b)` | `driver = "inst.wasm"` | `args = { format = "v3" }` |
| `llama(size=mixtral_8x7b_instruct)` | `driver = "inst.wasm"` | `args = { format = "v1" }` |
| `llama3` | `driver = "llama.wasm"` | `args = { format = "llama31" }` |
| `llama3(size=1b)` | `driver = "llama.wasm"` | `args = { format = "llama32" }` |
| `llama3(size=3b)` | `driver = "llama.wasm"` | `args = { format = "llama32" }` |
| `llama4` | `driver = "llama.wasm"` | `args = { format = "llama4" }` |
| `mimo2(layers=6,size=flash)` | `driver = "mimo.wasm"` | |
| `mimo2(size=flash)` | `driver = "mimo.wasm"` | |
| `mimo2(size=flash_mini)` | `driver = "mimo.wasm"` | |
| `mimo2(size=pro)` | `driver = "mimo.wasm"` | |
| `mimo2(size=pro_mini)` | `driver = "mimo.wasm"` | |
| `minicpm5` | `driver = "invoke.wasm"` | `args = { format = "minicpm" }` |
| `minimax_m2(experts=16,layers=4,size=m25)` | `driver = "minimax.wasm"` | `args = { format = "m25" }` |
| `minimax_m2(size=m25)` | `driver = "minimax.wasm"` | `args = { format = "m25" }` |
| `minimax_m2(size=m27)` | `driver = "minimax.wasm"` | `args = { format = "m27" }` |
| `minimax_m3(experts=8,layers=6,size=m3)` | `driver = "minimax.wasm"` | `args = { format = "m3" }` |
| `minimax_m3(experts=8,layers=6,size=m31_flash)` | `driver = "minimax.wasm"` | `args = { format = "m3p1" }` |
| `minimax_m3(size=m3)` | `driver = "minimax.wasm"` | `args = { format = "m3" }` |
| `minimax_m3(size=m31_flash)` | `driver = "minimax.wasm"` | `args = { format = "m3p1" }` |
| `mistral3(size=devstral_small_24b)` | `driver = "inst.wasm"` | `args = { format = "devstral" }` |
| `mistral3(size=mini)` | `driver = "inst.wasm"` | `args = { format = "v7" }` |
| `mistral3(size=ministral_8b)` | `driver = "inst.wasm"` | `args = { format = "v3_tight" }` |
| `mistral3(size=small_3p1_24b)` | `driver = "inst.wasm"` | `args = { format = "mistral_small_3p1" }` |
| `modernbert(size=mini)` | `driver = "embed.wasm"` | |
| `modernbert(size=modernbert_base)` | `driver = "embed.wasm"` | |
| `modernbert(size=modernbert_large)` | `driver = "embed.wasm"` | |
| `nanbeige4` | `driver = "chatml.wasm"` | `args = { format = "nanbeige43" }` |
| `nemotron_h(size=nano)` | `driver = "nemotron.wasm"` | `args = { format = "nano" }` |
| `nemotron_h(size=nano_4b)` | `driver = "nemotron.wasm"` | `args = { format = "nano" }` |
| `nemotron_h(size=nano_4b_mini)` | `driver = "nemotron.wasm"` | `args = { format = "nano" }` |
| `nemotron_h(size=super)` | `driver = "nemotron.wasm"` | `args = { format = "super" }` |
| `nemotron_h(size=ultra)` | `driver = "nemotron.wasm"` | `args = { format = "ultra" }` |
| `nomic_embed(size=gte_multilingual_base)` | `driver = "embed.wasm"` | `args = { format = "gte" }` |
| `nomic_embed(size=mini)` | `driver = "embed.wasm"` | `args = { format = "nomic_v1p5" }` |
| `nomic_embed(size=nomic_embed_text_v1p5)` | `driver = "embed.wasm"` | `args = { format = "nomic_v1p5" }` |
| `nomic_embed(size=snowflake_arctic_embed_l_v2p0)` | `driver = "embed.wasm"` | `args = { format = "arctic_v2" }` |
| `ornith15` | `driver = "chatml.wasm"` | `args = { format = "qwen38_max" }` |
| `p_image(size=mini)` | `driver = "latent.wasm"` | `args = { format = "plain" }` |
| `p_image(size=oss)` | `driver = "latent.wasm"` | `args = { format = "plain" }` |
| `paddleocr_vl` | `driver = "turns.wasm"` | `args = { format = "paddleocr_vl" }` |
| `phi2` | `driver = "turns.wasm"` | `args = { stop = "<\|endoftext\|>" }` |
| `phi4(size=14b)` | `driver = "turns.wasm"` | `args = { format = "phi4" }` |
| `phi4(size=mini_3p8b)` | `driver = "turns.wasm"` | `args = { format = "phi4_mini" }` |
| `phi4(size=mini_sim)` | `driver = "turns.wasm"` | `args = { format = "phi4_mini" }` |
| `qwen25(size=0p5b)` | `driver = "chatml.wasm"` | `args = { format = "qwen25" }` |
| `qwen25(size=14b)` | `driver = "chatml.wasm"` | `args = { format = "qwen25" }` |
| `qwen25(size=1p5b)` | `driver = "chatml.wasm"` | `args = { format = "qwen25" }` |
| `qwen25(size=32b)` | `driver = "chatml.wasm"` | `args = { format = "qwen25" }` |
| `qwen25(size=3b)` | `driver = "chatml.wasm"` | `args = { format = "qwen25" }` |
| `qwen25(size=72b)` | `driver = "chatml.wasm"` | `args = { format = "qwen25" }` |
| `qwen25(size=7b)` | `driver = "chatml.wasm"` | `args = { format = "qwen25" }` |
| `qwen25(size=mini)` | `driver = "chatml.wasm"` | `args = { format = "qwen25" }` |
| `qwen25(size=r1_distill_1p5b)` | `driver = "deepseek.wasm"` | `args = { format = "r1_distill" }` |
| `qwen25(size=sim)` | `driver = "chatml.wasm"` | `args = { format = "qwen25" }` |
| `qwen25_vl` | `driver = "chatml.wasm"` | `args = { format = "qwen25_vl" }` |
| `qwen3(size=0p6b)` | `driver = "chatml.wasm"` | `args = { format = "qwen3" }` |
| `qwen3(size=14b)` | `driver = "chatml.wasm"` | `args = { format = "qwen3" }` |
| `qwen3(size=1p7b)` | `driver = "chatml.wasm"` | `args = { format = "qwen3" }` |
| `qwen3(size=32b)` | `driver = "chatml.wasm"` | `args = { format = "qwen3" }` |
| `qwen3(size=4b)` | `driver = "chatml.wasm"` | `args = { format = "qwen3" }` |
| `qwen3(size=4b_2507)` | `driver = "chatml.wasm"` | `args = { format = "qwen3_instruct" }` |
| `qwen3(size=8b)` | `driver = "chatml.wasm"` | `args = { format = "qwen3" }` |
| `qwen3(size=sim)` | `driver = "chatml.wasm"` | `args = { format = "qwen3" }` |
| `qwen3(size=sim4)` | `driver = "chatml.wasm"` | `args = { format = "qwen3" }` |
| `qwen35` | `driver = "chatml.wasm"` | `args = { format = "qwen35" }` |
| `qwen36` | `driver = "chatml.wasm"` | `args = { format = "qwen35" }` |
| `qwen36_bonsai(size=27b_2p5)` | `driver = "chatml.wasm"` | `args = { format = "qwen38" }` |
| `qwen38` | `driver = "chatml.wasm"` | `args = { format = "qwen38" }` |
| `qwen38(size=max)` | `driver = "chatml.wasm"` | `args = { format = "qwen38_max" }` |
| `qwen38_flash_next` | `driver = "chatml.wasm"` | `args = { format = "qwen38" }` |
| `qwen3_embed(size=mini)` | `driver = "embed.wasm"` | `args = { format = "qwen3" }` |
| `qwen3_embed(size=qwen3_embedding_0p6b)` | `driver = "embed.wasm"` | `args = { format = "qwen3" }` |
| `qwen3_embed(size=qwen3_embedding_4b)` | `driver = "embed.wasm"` | `args = { format = "qwen3" }` |
| `qwen3_embed(size=qwen3_embedding_8b)` | `driver = "embed.wasm"` | `args = { format = "qwen3" }` |
| `qwen3_moe(size=235b_a22b)` | `driver = "chatml.wasm"` | `args = { format = "qwen3" }` |
| `qwen3_moe(size=235b_a22b_2507)` | `driver = "chatml.wasm"` | `args = { format = "qwen3_instruct" }` |
| `qwen3_moe(size=30b_a3b)` | `driver = "chatml.wasm"` | `args = { format = "qwen3" }` |
| `qwen3_moe(size=30b_a3b_2507)` | `driver = "chatml.wasm"` | `args = { format = "qwen3_instruct" }` |
| `qwen3_moe(size=coder_30b_a3b)` | `driver = "chatml.wasm"` | `args = { format = "qwen3_coder" }` |
| `qwen3_moe(size=coder_480b_a35b)` | `driver = "chatml.wasm"` | `args = { format = "qwen3_coder" }` |
| `qwen3_next` | `driver = "chatml.wasm"` | `args = { format = "qwen3_next" }` |
| `qwen3_vl` | `driver = "chatml.wasm"` | `args = { format = "qwen3_vl" }` |
| `qwen4(size=35b_a3b)` | `driver = "qwen4.wasm"` | |
| `qwen4(size=35b_a3b_mini)` | `driver = "qwen4.wasm"` | |
| `qwen_image(size=2p1)` | `driver = "latent.wasm"` | `args = { format = "qwen_image" }` |
| `qwen_image(size=2p1_mini)` | `driver = "latent.wasm"` | `args = { format = "qwen_image" }` |
| `unlimited_ocr` | `driver = "turns.wasm"` | `args = { format = "unlimited_ocr" }` |
| `xlm_roberta(size=bge_m3)` | `driver = "embed.wasm"` | |
| `xlm_roberta(size=mini)` | `driver = "embed.wasm"` | |
| `xlm_roberta(size=multilingual_e5_large)` | `driver = "embed.wasm"` | |
| `z_image(size=turbo)` | `driver = "latent.wasm"` | `args = { format = "z_image" }` |

Where a release could not be held to its template:

- `deepseek3(size=v3p2)` and `deepseek4(size=...)`: the releases state no
  default for thinking; these formats think unless a request says otherwise
  (`think_default = false` turns that around). They write no tools, so a request
  that offers any is refused. V4.1's own encoder adds an effort line and a system
  marker that `v4` does not write.
- `mimo2_*`: the template is the public `-RL` and `-MOPD` releases'; that
  `MiMo-V2.6-Flash` and `-Pro` chat alike is an assumption.
- `qwen3_*_2507`: the Instructs'. The Thinking releases share the configuration,
  and their template opens a thinking block this format does not.

`haru` is a speech model whose release has no text chat, so it has no line
here; `driver = "chatml.wasm"` with `args = { format = "qwen35" }` talks to it as
text.
