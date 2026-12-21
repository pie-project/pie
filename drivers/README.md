# Drivers

A driver serves a model's HTTP paths: it reads the request, writes the prompt
as the release's chat template does, and reads the answer back. The config
routes each path prefix to one (longest prefix wins):

```toml
[routes]
"/" = { driver = "chatml.wasm", args = { format = "qwen3" } }
"/v1/embeddings" = "embed.wasm"
```

- A driver is a file in `share/pie/drivers/` or a path to your own component.
  `--driver chatml.wasm` mounts one at `/`.
- With no route, every path but `/_pie/*` answers 404. `pie run` needs none.
- `args` go to the driver with each request. `format` picks the release's
  template; other keys override one thing the format says (for fine-tunes).
  `stop` instead of `format` serves a base model as plain completion.

## Writing a chat driver

Each chat driver is one model family over [`compat`](compat) (API codecs,
chat formats, turn helpers):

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

## Other drivers

- `embed`: `/v1/embeddings`
- `latent`: `/v1/images/generations` (diffusion models), and
  `/v1/audio/generations` for one whose latent decodes to audio
- `florence`: Florence-2 tasks over the chat API
- `seq2seq`: a text encoder-decoder (T5, BART) over the chat and completions APIs
- `asr`: `/v1/audio/transcriptions`, `/v1/audio/translations`
- `tts`: `/v1/audio/speech`

Each crate's docs list its `args`.

## Routes by model

A fine-tune takes the lines of the release it was tuned from, unless it ships a
template of its own.

| Model | | |
|---|---|---|
| `bart` | `driver = "seq2seq.wasm"` | |
| `bert(size=all_minilm_l6_v2)` | `driver = "embed.wasm"` | |
| `bert(size=all_mpnet_base_v2)` | `driver = "embed.wasm"` | |
| `bert(size=bge_base_en_v1p5)` | `driver = "embed.wasm"` | |
| `bert(size=bge_large_en_v1p5)` | `driver = "embed.wasm"` | |
| `bert(size=bge_small_en_v1p5)` | `driver = "embed.wasm"` | |
| `clip` | `driver = "embed.wasm"` | |
| `deepseek3(size=r1)` | `driver = "deepseek.wasm"` | `args = { format = "r1" }` |
| `deepseek3(size=v3)` | `driver = "deepseek.wasm"` | `args = { format = "v3" }` |
| `deepseek3(size=v3p2)` | `driver = "deepseek.wasm"` | `args = { format = "v4" }` |
| `deepseek4(size=v4p1_flash)` | `driver = "deepseek.wasm"` | `args = { format = "v4" }` |
| `deepseek4(size=v4_flash)` | `driver = "deepseek.wasm"` | `args = { format = "v4" }` |
| `deepseek4(size=v4_pro)` | `driver = "deepseek.wasm"` | `args = { format = "v4" }` |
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
| `flux3(size=klein)` | `driver = "latent.wasm"` | `args = { format = "flux3" }` |
| `gemma2` | `driver = "gemma.wasm"` | `args = { format = "gemma2" }` |
| `gemma3` | `driver = "gemma.wasm"` | `args = { format = "gemma3" }` |
| `gemma4(size=12b)` | `driver = "gemma.wasm"` | `args = { format = "gemma4" }` |
| `gemma4(size=26b_a4b)` | `driver = "gemma.wasm"` | `args = { format = "gemma4" }` |
| `gemma4(size=31b)` | `driver = "gemma.wasm"` | `args = { format = "gemma4" }` |
| `gemma4(size=e2b)` | `driver = "gemma.wasm"` | `args = { format = "gemma4_e" }` |
| `gemma4(size=e4b)` | `driver = "gemma.wasm"` | `args = { format = "gemma4_e" }` |
| `gigachat4(size=37b_a4b)` | `driver = "invoke.wasm"` | `args = { format = "gigachat" }` |
| `gigachat4(size=708b_a41b)` | `driver = "invoke.wasm"` | `args = { format = "gigachat" }` |
| `glm4(experts=16,layers=4,size=v4p5_air)` | `driver = "glm.wasm"` | `args = { format = "glm45" }` |
| `glm4(experts=16,layers=5,size=v4p7)` | `driver = "glm.wasm"` | `args = { format = "glm47" }` |
| `glm4(size=v4p5)` | `driver = "glm.wasm"` | `args = { format = "glm45" }` |
| `glm4(size=v4p5_air)` | `driver = "glm.wasm"` | `args = { format = "glm45" }` |
| `glm4(size=v4p6)` | `driver = "glm.wasm"` | `args = { format = "glm45" }` |
| `glm4(size=v4p7)` | `driver = "glm.wasm"` | `args = { format = "glm47" }` |
| `glm5(experts=8,layers=7,size=v5p3)` | `driver = "glm.wasm"` | `args = { format = "glm53" }` |
| `glm5(size=v5p3)` | `driver = "glm.wasm"` | `args = { format = "glm53" }` |
| `glm5_next(size=v5p3_flash)` | `driver = "glm.wasm"` | `args = { format = "glm53_flash" }` |
| `gpt2` | `driver = "turns.wasm"` | `args = { stop = "<\|endoftext\|>" }` |
| `gpt_neox` | `driver = "turns.wasm"` | `args = { stop = "<\|endoftext\|>" }` |
| `gpt_oss` | `driver = "harmony.wasm"` | |
| `granite_docling` | `driver = "turns.wasm"` | `args = { format = "granite_docling" }` |
| `hunyuan4(size=preview)` | `driver = "hunyuan.wasm"` | |
| `infix` | `driver = "turns.wasm"` | `args = { stop = "<｜end▁of▁sentence｜>" }` |
| `inkling` | `driver = "inkling.wasm"` | `args = { format = "inkling" }` |
| `inkling2` | `driver = "inkling.wasm"` | `args = { format = "inkling2" }` |
| `kimi_k3(size=2p8t)` | `driver = "kimi.wasm"` | |
| `kimi_k3(size=k3p1_pro)` | `driver = "kimi.wasm"` | |
| `krea2(size=12b)` | `driver = "latent.wasm"` | `args = { format = "krea2" }` |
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
| `mimo2(size=pro)` | `driver = "mimo.wasm"` | |
| `minicpm5` | `driver = "invoke.wasm"` | `args = { format = "minicpm" }` |
| `minimax_m2(experts=16,layers=4,size=m2p5)` | `driver = "minimax.wasm"` | `args = { format = "m25" }` |
| `minimax_m2(size=m2p5)` | `driver = "minimax.wasm"` | `args = { format = "m25" }` |
| `minimax_m2(size=m2p7)` | `driver = "minimax.wasm"` | `args = { format = "m27" }` |
| `minimax_m3(experts=8,layers=6,size=m3)` | `driver = "minimax.wasm"` | `args = { format = "m3" }` |
| `minimax_m3(experts=8,layers=6,size=m3p1_flash)` | `driver = "minimax.wasm"` | `args = { format = "m3p1" }` |
| `minimax_m3(size=m3)` | `driver = "minimax.wasm"` | `args = { format = "m3" }` |
| `minimax_m3(size=m3p1_flash)` | `driver = "minimax.wasm"` | `args = { format = "m3p1" }` |
| `mistral3(size=devstral_small_24b)` | `driver = "inst.wasm"` | `args = { format = "devstral" }` |
| `mistral3(size=ministral_8b)` | `driver = "inst.wasm"` | `args = { format = "v3_tight" }` |
| `mistral3(size=small_3p1_24b)` | `driver = "inst.wasm"` | `args = { format = "mistral_small_3p1" }` |
| `mistral5(size=flash)` | `driver = "inst.wasm"` | `args = { format = "v15" }` |
| `mistral5(size=nano)` | `driver = "inst.wasm"` | `args = { format = "v15" }` |
| `modernbert(size=base)` | `driver = "embed.wasm"` | |
| `modernbert(size=large)` | `driver = "embed.wasm"` | |
| `moondream2` | `driver = "turns.wasm"` | `args = { format = "moondream2" }` |
| `muse_glimmer(size=1p5_30b)` | `driver = "muse.wasm"` | |
| `nanbeige4` | `driver = "chatml.wasm"` | `args = { format = "nanbeige43" }` |
| `nemotron_h(size=nano)` | `driver = "nemotron.wasm"` | `args = { format = "nano" }` |
| `nemotron_h(size=nano_4b)` | `driver = "nemotron.wasm"` | `args = { format = "nano" }` |
| `nemotron_h(size=super)` | `driver = "nemotron.wasm"` | `args = { format = "super" }` |
| `nemotron_h(size=ultra)` | `driver = "nemotron.wasm"` | `args = { format = "ultra" }` |
| `nomic_embed(size=gte_multilingual_base)` | `driver = "embed.wasm"` | `args = { format = "gte" }` |
| `nomic_embed(size=snowflake_arctic_embed_l_v2p0)` | `driver = "embed.wasm"` | `args = { format = "arctic_v2" }` |
| `nomic_embed(size=text_v1p5)` | `driver = "embed.wasm"` | `args = { format = "nomic_v1p5" }` |
| `p_image(size=oss)` | `driver = "latent.wasm"` | `args = { format = "plain" }` |
| `paddleocr_vl` | `driver = "turns.wasm"` | `args = { format = "paddleocr_vl" }` |
| `phi2` | `driver = "turns.wasm"` | `args = { stop = "<\|endoftext\|>" }` |
| `phi4(size=14b)` | `driver = "turns.wasm"` | `args = { format = "phi4" }` |
| `phi4(size=mini_3p8b)` | `driver = "turns.wasm"` | `args = { format = "phi4_mini" }` |
| `qwen25(size=0p5b)` | `driver = "chatml.wasm"` | `args = { format = "qwen25" }` |
| `qwen25(size=14b)` | `driver = "chatml.wasm"` | `args = { format = "qwen25" }` |
| `qwen25(size=1p5b)` | `driver = "chatml.wasm"` | `args = { format = "qwen25" }` |
| `qwen25(size=32b)` | `driver = "chatml.wasm"` | `args = { format = "qwen25" }` |
| `qwen25(size=3b)` | `driver = "chatml.wasm"` | `args = { format = "qwen25" }` |
| `qwen25(size=72b)` | `driver = "chatml.wasm"` | `args = { format = "qwen25" }` |
| `qwen25(size=7b)` | `driver = "chatml.wasm"` | `args = { format = "qwen25" }` |
| `qwen25(size=r1_distill_1p5b)` | `driver = "deepseek.wasm"` | `args = { format = "r1_distill" }` |
| `qwen25_vl` | `driver = "chatml.wasm"` | `args = { format = "qwen25_vl" }` |
| `qwen3(size=0p6b)` | `driver = "chatml.wasm"` | `args = { format = "qwen3" }` |
| `qwen3(size=14b)` | `driver = "chatml.wasm"` | `args = { format = "qwen3" }` |
| `qwen3(size=1p7b)` | `driver = "chatml.wasm"` | `args = { format = "qwen3" }` |
| `qwen3(size=32b)` | `driver = "chatml.wasm"` | `args = { format = "qwen3" }` |
| `qwen3(size=4b)` | `driver = "chatml.wasm"` | `args = { format = "qwen3" }` |
| `qwen3(size=4b_2507)` | `driver = "chatml.wasm"` | `args = { format = "qwen3_instruct" }` |
| `qwen3(size=8b)` | `driver = "chatml.wasm"` | `args = { format = "qwen3" }` |
| `qwen35` | `driver = "chatml.wasm"` | `args = { format = "qwen35" }` |
| `qwen35(size=3p8_27b)` | `driver = "chatml.wasm"` | `args = { format = "qwen38" }` |
| `qwen35(size=3p8_max)` | `driver = "chatml.wasm"` | `args = { format = "qwen38_max" }` |
| `qwen35(size=next_80b_a3b)` | `driver = "chatml.wasm"` | `args = { format = "qwen3_next" }` |
| `qwen35(size=ornith1p5_397b)` | `driver = "chatml.wasm"` | `args = { format = "qwen38_max" }` |
| `qwen36_bonsai(size=27b_2p5)` | `driver = "chatml.wasm"` | `args = { format = "qwen38" }` |
| `qwen3_embed(size=embedding_0p6b)` | `driver = "embed.wasm"` | `args = { format = "qwen3" }` |
| `qwen3_embed(size=embedding_4b)` | `driver = "embed.wasm"` | `args = { format = "qwen3" }` |
| `qwen3_embed(size=embedding_8b)` | `driver = "embed.wasm"` | `args = { format = "qwen3" }` |
| `qwen3_moe(size=235b_a22b)` | `driver = "chatml.wasm"` | `args = { format = "qwen3" }` |
| `qwen3_moe(size=235b_a22b_2507)` | `driver = "chatml.wasm"` | `args = { format = "qwen3_instruct" }` |
| `qwen3_moe(size=30b_a3b)` | `driver = "chatml.wasm"` | `args = { format = "qwen3" }` |
| `qwen3_moe(size=30b_a3b_2507)` | `driver = "chatml.wasm"` | `args = { format = "qwen3_instruct" }` |
| `qwen3_moe(size=coder_30b_a3b)` | `driver = "chatml.wasm"` | `args = { format = "qwen3_coder" }` |
| `qwen3_moe(size=coder_480b_a35b)` | `driver = "chatml.wasm"` | `args = { format = "qwen3_coder" }` |
| `qwen3_vl` | `driver = "chatml.wasm"` | `args = { format = "qwen3_vl" }` |
| `qwen4(size=35b_a3b)` | `driver = "qwen4.wasm"` | |
| `qwen4(size=3p8_flash_next)` | `driver = "chatml.wasm"` | `args = { format = "qwen38" }` |
| `qwen_image(size=2p1)` | `driver = "latent.wasm"` | `args = { format = "qwen_image" }` |
| `siglip2` | `driver = "embed.wasm"` | `args = { format = "siglip" }` |
| `stable_audio(size=open_1p0)` | `driver = "latent.wasm"` (at `/v1/audio/generations`) | `args = { format = "plain" }` |
| `t5` | `driver = "seq2seq.wasm"` | |
| `unlimited_ocr` | `driver = "turns.wasm"` | `args = { format = "unlimited_ocr" }` |
| `xlm_roberta(size=bge_m3)` | `driver = "embed.wasm"` | |
| `xlm_roberta(size=multilingual_e5_large)` | `driver = "embed.wasm"` | |
| `z_image(size=turbo)` | `driver = "latent.wasm"` | `args = { format = "z_image" }` |

Known gaps against the release templates:

- `deepseek3(size=v3p2)`, `deepseek4`: think unless asked not to
  (`think_default = false` flips it); no tools.
- `mimo2_*`: template of the public `-RL`/`-MOPD` releases, assumed for the rest.
- `mistral5`: `reasoning_effort` `minimal` and `xhigh` read as `low` and `max`,
  which the release refuses; a JSON `response_format` is held only once the
  model closes a `[THINK]` block.
- `qwen3_*_2507`: the Instruct template; the Thinking releases differ.
- `muse_glimmer(size=1p5_30b)`: no video; a forced `tool_choice` is refused,
  and a chat's `response_format` document is stated, not grammar-held.
