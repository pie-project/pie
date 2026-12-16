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
`/`. With no route, every path but the gateway's own `/_pie/*` answers 404 and
`pie run` works as ever.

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
    let prefix = model.prefix_tokens(&call.req);
    let reply = compat::turn::serve(call, prefix, &model.stops, |protocol, req, host| {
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

- how many tokens the prompt puts ahead of a completion's text, which its
  echo does not spell;
- the tokens that end its turn;
- `open`: one choice's prompt (`compat::prompt`), the grammar its answer is
  held to, and the reader of its answer (`turn::Opened`).

A request the template cannot hold is refused before `serve`, by the
driver's own check (`compat::refusal` answers its error).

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
a document its own way) and leaves the rest to it. `past_thinking` holds a
whole-answer grammar past the thinking block that a cue opened.

A family's tests read an answer whole through `compat::turn::answer`, which
runs the same stop filter and call naming as a served reply.

## The lines of each model

A fine-tune takes the lines of the release it was tuned from, unless it ships a
template of its own.

| Model | | |
|---|---|---|
| `all_minilm_l6_v2` | `driver = "embed"` | |
| `all_mpnet_base_v2` | `driver = "embed"` | |
| `bert_embed_mini` | `driver = "embed"` | |
| `bge_base_en_v1p5` | `driver = "embed"` | |
| `bge_large_en_v1p5` | `driver = "embed"` | |
| `bge_m3` | `driver = "embed"` | |
| `bge_small_en_v1p5` | `driver = "embed"` | |
| `deepseek_r1` | `driver = "deepseek"` | `driver_args = { format = "r1" }` |
| `deepseek_v3` | `driver = "deepseek"` | `driver_args = { format = "v3" }` |
| `deepseek_v3p2` | `driver = "deepseek"` | `driver_args = { format = "v4" }` |
| `deepseek_v41_flash` | `driver = "deepseek"` | `driver_args = { format = "v4" }` |
| `deepseek_v41_flash_mini` | `driver = "deepseek"` | `driver_args = { format = "v4" }` |
| `deepseek_v41_flash_trunc8` | `driver = "deepseek"` | `driver_args = { format = "v4" }` |
| `deepseek_v4_flash` | `driver = "deepseek"` | `driver_args = { format = "v4" }` |
| `deepseek_v4_flash_mini` | `driver = "deepseek"` | `driver_args = { format = "v4" }` |
| `deepseek_v4_pro` | `driver = "deepseek"` | `driver_args = { format = "v4" }` |
| `deepseek_v4_pro_mini` | `driver = "deepseek"` | `driver_args = { format = "v4" }` |
| `devstral_small_24b` | `driver = "inst"` | `driver_args = { format = "devstral" }` |
| `dots3_note_prev` | `driver = "invoke"` | `driver_args = { format = "dots" }` |
| `dots3_note_prev_mini` | `driver = "invoke"` | `driver_args = { format = "dots" }` |
| `ergo_1p1t` | `driver = "ergo"` | |
| `ernie55_flash` | `driver = "invoke"` | `driver_args = { format = "ernie" }` |
| `falcon1_mini` | `driver = "turns"` | `driver_args = { stop = "<\|endoftext\|>" }` |
| `falcon_11b` | `driver = "turns"` | `driver_args = { stop = "<\|endoftext\|>" }` |
| `falcon_40b` | `driver = "turns"` | `driver_args = { stop = "<\|endoftext\|>" }` |
| `falcon_7b` | `driver = "turns"` | `driver_args = { stop = "<\|endoftext\|>" }` |
| `falcon_7b_instruct` | `driver = "turns"` | `driver_args = { format = "falcon" }` |
| `flux1_dev` | `driver = "latent"` | `driver_args = { format = "plain" }` |
| `flux1_schnell` | `driver = "latent"` | `driver_args = { format = "plain" }` |
| `flux2_dev` | `driver = "latent"` | `driver_args = { format = "flux2" }` |
| `flux2_klein_4b` | `driver = "latent"` | `driver_args = { format = "flux2_klein" }` |
| `flux2_klein_9b` | `driver = "latent"` | `driver_args = { format = "flux2_klein" }` |
| `flux2_mini` | `driver = "latent"` | `driver_args = { format = "flux2_klein" }` |
| `flux2_mini_gqa` | `driver = "latent"` | `driver_args = { format = "flux2_klein" }` |
| `gemma2_27b` | `driver = "gemma"` | `driver_args = { format = "gemma2" }` |
| `gemma2_2b` | `driver = "gemma"` | `driver_args = { format = "gemma2" }` |
| `gemma2_9b` | `driver = "gemma"` | `driver_args = { format = "gemma2" }` |
| `gemma2_mini` | `driver = "gemma"` | `driver_args = { format = "gemma2" }` |
| `gemma3_12b` | `driver = "gemma"` | `driver_args = { format = "gemma3" }` |
| `gemma3_1b` | `driver = "gemma"` | `driver_args = { format = "gemma3" }` |
| `gemma3_27b` | `driver = "gemma"` | `driver_args = { format = "gemma3" }` |
| `gemma3_4b` | `driver = "gemma"` | `driver_args = { format = "gemma3" }` |
| `gemma3_mini` | `driver = "gemma"` | `driver_args = { format = "gemma3" }` |
| `gemma4_12b` | `driver = "gemma"` | `driver_args = { format = "gemma4" }` |
| `gemma4_26b_a4b` | `driver = "gemma"` | `driver_args = { format = "gemma4" }` |
| `gemma4_26b_a4b_mini_e64` | `driver = "gemma"` | `driver_args = { format = "gemma4" }` |
| `gemma4_31b` | `driver = "gemma"` | `driver_args = { format = "gemma4" }` |
| `gemma4_31b_mini_l30` | `driver = "gemma"` | `driver_args = { format = "gemma4" }` |
| `gemma4_e2b` | `driver = "gemma"` | `driver_args = { format = "gemma4_e" }` |
| `gemma4_e4b` | `driver = "gemma"` | `driver_args = { format = "gemma4_e" }` |
| `gemma4_e4b_mini_l1` | `driver = "gemma"` | `driver_args = { format = "gemma4_e" }` |
| `gemma4_e4b_mini_l24` | `driver = "gemma"` | `driver_args = { format = "gemma4_e" }` |
| `gemma4_e4b_mini_l30` | `driver = "gemma"` | `driver_args = { format = "gemma4_e" }` |
| `gemma4_e4b_mini_l36` | `driver = "gemma"` | `driver_args = { format = "gemma4_e" }` |
| `gemma4_e4b_mini_l6` | `driver = "gemma"` | `driver_args = { format = "gemma4_e" }` |
| `gemma4_sim` | `driver = "gemma"` | `driver_args = { format = "gemma4_e" }` |
| `gigachat4_37b_a4b` | `driver = "invoke"` | `driver_args = { format = "gigachat" }` |
| `gigachat4_708b_a41b` | `driver = "invoke"` | `driver_args = { format = "gigachat" }` |
| `glm45` | `driver = "glm"` | `driver_args = { format = "glm45" }` |
| `glm45_air` | `driver = "glm"` | `driver_args = { format = "glm45" }` |
| `glm45_air_mini` | `driver = "glm"` | `driver_args = { format = "glm45" }` |
| `glm46` | `driver = "glm"` | `driver_args = { format = "glm45" }` |
| `glm47` | `driver = "glm"` | `driver_args = { format = "glm47" }` |
| `glm47_mini` | `driver = "glm"` | `driver_args = { format = "glm47" }` |
| `glm53` | `driver = "glm"` | `driver_args = { format = "glm53" }` |
| `glm53_flash` | `driver = "glm"` | `driver_args = { format = "glm53_flash" }` |
| `glm53_flash_mini` | `driver = "glm"` | `driver_args = { format = "glm53_flash" }` |
| `glm53_mini` | `driver = "glm"` | `driver_args = { format = "glm53" }` |
| `gpt2_large` | `driver = "turns"` | `driver_args = { stop = "<\|endoftext\|>" }` |
| `gpt2_medium` | `driver = "turns"` | `driver_args = { stop = "<\|endoftext\|>" }` |
| `gpt2_mini` | `driver = "turns"` | `driver_args = { stop = "<\|endoftext\|>" }` |
| `gpt2_small` | `driver = "turns"` | `driver_args = { stop = "<\|endoftext\|>" }` |
| `gpt2_xl` | `driver = "turns"` | `driver_args = { stop = "<\|endoftext\|>" }` |
| `gpt_neox_20b` | `driver = "turns"` | `driver_args = { stop = "<\|endoftext\|>" }` |
| `gpt_neox_mini` | `driver = "turns"` | `driver_args = { stop = "<\|endoftext\|>" }` |
| `gpt_neox_pythia_12b` | `driver = "turns"` | `driver_args = { stop = "<\|endoftext\|>" }` |
| `gpt_neox_pythia_1b` | `driver = "turns"` | `driver_args = { stop = "<\|endoftext\|>" }` |
| `gpt_neox_pythia_2p8b` | `driver = "turns"` | `driver_args = { stop = "<\|endoftext\|>" }` |
| `gpt_neox_pythia_410m` | `driver = "turns"` | `driver_args = { stop = "<\|endoftext\|>" }` |
| `gpt_neox_pythia_6p9b` | `driver = "turns"` | `driver_args = { stop = "<\|endoftext\|>" }` |
| `gpt_neox_pythia_70m` | `driver = "turns"` | `driver_args = { stop = "<\|endoftext\|>" }` |
| `gpt_oss_120b` | `driver = "harmony"` | |
| `gpt_oss_120b_mini_e64` | `driver = "harmony"` | |
| `gpt_oss_20b` | `driver = "harmony"` | |
| `gpt_oss_20b_mini` | `driver = "harmony"` | |
| `gte_multilingual_base` | `driver = "embed"` | `driver_args = { format = "gte" }` |
| `hy4_mini` | `driver = "hunyuan"` | |
| `hy4_preview` | `driver = "hunyuan"` | |
| `infix_v1` | `driver = "turns"` | `driver_args = { stop = "<｜end▁of▁sentence｜>" }` |
| `inkling2_mini` | `driver = "inkling"` | `driver_args = { format = "inkling2" }` |
| `inkling2_mini_l12_e16` | `driver = "inkling"` | `driver_args = { format = "inkling2" }` |
| `inkling2_mini_l24_e16` | `driver = "inkling"` | `driver_args = { format = "inkling2" }` |
| `inkling_l66` | `driver = "inkling"` | `driver_args = { format = "inkling" }` |
| `inkling_mini_l7_e8` | `driver = "inkling"` | `driver_args = { format = "inkling" }` |
| `inkling_small` | `driver = "inkling"` | `driver_args = { format = "inkling" }` |
| `inkling_small_mini_l7_e8` | `driver = "inkling"` | `driver_args = { format = "inkling" }` |
| `kimi_k31_pro` | `driver = "kimi"` | |
| `kimi_k31_pro_mini` | `driver = "kimi"` | |
| `kimi_k3_2p8t` | `driver = "kimi"` | |
| `kimi_k3_l4` | `driver = "kimi"` | |
| `kimi_k3_mini` | `driver = "kimi"` | |
| `krea2_mini` | `driver = "latent"` | `driver_args = { format = "krea2" }` |
| `krea_2` | `driver = "latent"` | `driver_args = { format = "krea2" }` |
| `lfm2_moe_24b_a2b` | `driver = "lfm"` | `driver_args = { format = "lfm25" }` |
| `lfm2_moe_24b_a2b_mini` | `driver = "lfm"` | `driver_args = { format = "lfm25" }` |
| `lfm2_moe_8b_a1b` | `driver = "lfm"` | `driver_args = { format = "lfm2" }` |
| `lfm3_1p7b` | `driver = "lfm"` | `driver_args = { format = "lfm3" }` |
| `lfm3_1p7b_mini` | `driver = "lfm"` | `driver_args = { format = "lfm3" }` |
| `llama1_13b` | `driver = "turns"` | `driver_args = { stop = "</s>" }` |
| `llama1_30b` | `driver = "turns"` | `driver_args = { stop = "</s>" }` |
| `llama1_65b` | `driver = "turns"` | `driver_args = { stop = "</s>" }` |
| `llama1_7b` | `driver = "turns"` | `driver_args = { stop = "</s>" }` |
| `llama1_mini` | `driver = "turns"` | `driver_args = { stop = "</s>" }` |
| `llama2_13b` | `driver = "turns"` | `driver_args = { stop = "</s>" }` |
| `llama2_13b_instruct` | `driver = "inst"` | `driver_args = { format = "sys" }` |
| `llama2_70b` | `driver = "turns"` | `driver_args = { stop = "</s>" }` |
| `llama2_70b_instruct` | `driver = "inst"` | `driver_args = { format = "sys" }` |
| `llama2_7b` | `driver = "turns"` | `driver_args = { stop = "</s>" }` |
| `llama2_7b_instruct` | `driver = "inst"` | `driver_args = { format = "sys" }` |
| `llama2_mini` | `driver = "turns"` | `driver_args = { stop = "</s>" }` |
| `llama31_8b` | `driver = "llama"` | `driver_args = { format = "llama31" }` |
| `llama32_1b` | `driver = "llama"` | `driver_args = { format = "llama32" }` |
| `llama32_3b` | `driver = "llama"` | `driver_args = { format = "llama32" }` |
| `llama33_70b` | `driver = "llama"` | `driver_args = { format = "llama31" }` |
| `llama33_70b_mini_l4` | `driver = "llama"` | `driver_args = { format = "llama31" }` |
| `llama4_maverick_17b_128e` | `driver = "llama"` | `driver_args = { format = "llama4" }` |
| `llama4_mini` | `driver = "llama"` | `driver_args = { format = "llama4" }` |
| `llama4_scout_17b_16e` | `driver = "llama"` | `driver_args = { format = "llama4" }` |
| `mimo2_flash` | `driver = "mimo"` | |
| `mimo2_flash_l6` | `driver = "mimo"` | |
| `mimo2_flash_mini` | `driver = "mimo"` | |
| `mimo2_pro` | `driver = "mimo"` | |
| `mimo2_pro_mini` | `driver = "mimo"` | |
| `minicpm5_15b_a2p5b` | `driver = "invoke"` | `driver_args = { format = "minicpm" }` |
| `minicpm5_15b_a2p5b_mini` | `driver = "invoke"` | `driver_args = { format = "minicpm" }` |
| `minimax_m25` | `driver = "minimax"` | `driver_args = { format = "m25" }` |
| `minimax_m25_mini` | `driver = "minimax"` | `driver_args = { format = "m25" }` |
| `minimax_m27` | `driver = "minimax"` | `driver_args = { format = "m27" }` |
| `minimax_m31_flash` | `driver = "minimax"` | `driver_args = { format = "m3p1" }` |
| `minimax_m31_flash_mini` | `driver = "minimax"` | `driver_args = { format = "m3p1" }` |
| `minimax_m3_lm` | `driver = "minimax"` | `driver_args = { format = "m3" }` |
| `minimax_m3_mini` | `driver = "minimax"` | `driver_args = { format = "m3" }` |
| `ministral_8b` | `driver = "inst"` | `driver_args = { format = "v3_tight" }` |
| `mistral1_mini` | `driver = "turns"` | `driver_args = { stop = "</s>" }` |
| `mistral3_mini` | `driver = "inst"` | `driver_args = { format = "v7" }` |
| `mistral_7b_v0p1` | `driver = "turns"` | `driver_args = { stop = "</s>" }` |
| `mistral_7b_v0p1_instruct` | `driver = "inst"` | `driver_args = { format = "v1" }` |
| `mistral_7b_v0p3` | `driver = "turns"` | `driver_args = { stop = "</s>" }` |
| `mistral_7b_v0p3_instruct` | `driver = "inst"` | `driver_args = { format = "v3" }` |
| `mistral_small_3p1_24b` | `driver = "inst"` | `driver_args = { format = "mistral_small_3p1" }` |
| `mixtral_8x22b` | `driver = "inst"` | `driver_args = { format = "v3" }` |
| `mixtral_8x7b` | `driver = "turns"` | `driver_args = { stop = "</s>" }` |
| `mixtral_8x7b_instruct` | `driver = "inst"` | `driver_args = { format = "v1" }` |
| `mixtral_mini` | `driver = "turns"` | `driver_args = { stop = "</s>" }` |
| `modernbert_base` | `driver = "embed"` | |
| `modernbert_large` | `driver = "embed"` | |
| `modernbert_mini` | `driver = "embed"` | |
| `multilingual_e5_large` | `driver = "embed"` | |
| `nanbeige43_3b` | `driver = "chatml"` | `driver_args = { format = "nanbeige43" }` |
| `nanbeige43_3b_mini` | `driver = "chatml"` | `driver_args = { format = "nanbeige43" }` |
| `nemotron_h_nano` | `driver = "nemotron"` | `driver_args = { format = "nano" }` |
| `nemotron_h_nano_4b` | `driver = "nemotron"` | `driver_args = { format = "nano" }` |
| `nemotron_h_nano_4b_mini` | `driver = "nemotron"` | `driver_args = { format = "nano" }` |
| `nemotron_h_nano_mini` | `driver = "nemotron"` | `driver_args = { format = "nano" }` |
| `nemotron_h_super` | `driver = "nemotron"` | `driver_args = { format = "super" }` |
| `nemotron_h_super_mini` | `driver = "nemotron"` | `driver_args = { format = "super" }` |
| `nemotron_h_ultra` | `driver = "nemotron"` | `driver_args = { format = "ultra" }` |
| `nemotron_h_ultra_mini` | `driver = "nemotron"` | `driver_args = { format = "ultra" }` |
| `nomic_embed_mini` | `driver = "embed"` | `driver_args = { format = "nomic_v1p5" }` |
| `nomic_embed_text_v1p5` | `driver = "embed"` | `driver_args = { format = "nomic_v1p5" }` |
| `ornith15_397b` | `driver = "chatml"` | `driver_args = { format = "qwen38_max" }` |
| `ornith15_397b_mini` | `driver = "chatml"` | `driver_args = { format = "qwen38_max" }` |
| `p_image_mini` | `driver = "latent"` | `driver_args = { format = "plain" }` |
| `p_image_oss` | `driver = "latent"` | `driver_args = { format = "plain" }` |
| `paddleocr_vl_1p8` | `driver = "turns"` | `driver_args = { format = "paddleocr_vl" }` |
| `paddleocr_vl_mini` | `driver = "turns"` | `driver_args = { format = "paddleocr_vl" }` |
| `phi2_2p7b` | `driver = "turns"` | `driver_args = { stop = "<\|endoftext\|>" }` |
| `phi2_mini` | `driver = "turns"` | `driver_args = { stop = "<\|endoftext\|>" }` |
| `phi4_14b` | `driver = "turns"` | `driver_args = { format = "phi4" }` |
| `phi4_mini_3p8b` | `driver = "turns"` | `driver_args = { format = "phi4_mini" }` |
| `phi4_mini_sim` | `driver = "turns"` | `driver_args = { format = "phi4_mini" }` |
| `qwen25_0p5b` | `driver = "chatml"` | `driver_args = { format = "qwen25" }` |
| `qwen25_14b` | `driver = "chatml"` | `driver_args = { format = "qwen25" }` |
| `qwen25_1p5b` | `driver = "chatml"` | `driver_args = { format = "qwen25" }` |
| `qwen25_32b` | `driver = "chatml"` | `driver_args = { format = "qwen25" }` |
| `qwen25_3b` | `driver = "chatml"` | `driver_args = { format = "qwen25" }` |
| `qwen25_72b` | `driver = "chatml"` | `driver_args = { format = "qwen25" }` |
| `qwen25_7b` | `driver = "chatml"` | `driver_args = { format = "qwen25" }` |
| `qwen25_mini` | `driver = "chatml"` | `driver_args = { format = "qwen25" }` |
| `qwen25_sim` | `driver = "chatml"` | `driver_args = { format = "qwen25" }` |
| `qwen25_vl_32b` | `driver = "chatml"` | `driver_args = { format = "qwen25_vl" }` |
| `qwen25_vl_3b` | `driver = "chatml"` | `driver_args = { format = "qwen25_vl" }` |
| `qwen25_vl_72b` | `driver = "chatml"` | `driver_args = { format = "qwen25_vl" }` |
| `qwen25_vl_7b` | `driver = "chatml"` | `driver_args = { format = "qwen25_vl" }` |
| `qwen25_vl_mini` | `driver = "chatml"` | `driver_args = { format = "qwen25_vl" }` |
| `qwen35_122b_a10b` | `driver = "chatml"` | `driver_args = { format = "qwen35" }` |
| `qwen35_122b_a10b_mini` | `driver = "chatml"` | `driver_args = { format = "qwen35" }` |
| `qwen35_397b_a17b` | `driver = "chatml"` | `driver_args = { format = "qwen35" }` |
| `qwen35_a3b` | `driver = "chatml"` | `driver_args = { format = "qwen35" }` |
| `qwen35_d0p8b` | `driver = "chatml"` | `driver_args = { format = "qwen35" }` |
| `qwen35_d2b` | `driver = "chatml"` | `driver_args = { format = "qwen35" }` |
| `qwen35_d3b` | `driver = "chatml"` | `driver_args = { format = "qwen35" }` |
| `qwen35_d4b` | `driver = "chatml"` | `driver_args = { format = "qwen35" }` |
| `qwen35_d9b` | `driver = "chatml"` | `driver_args = { format = "qwen35" }` |
| `qwen35_tiny` | `driver = "chatml"` | `driver_args = { format = "qwen35" }` |
| `qwen36_27b` | `driver = "chatml"` | `driver_args = { format = "qwen35" }` |
| `qwen36_27b_bonsai_2p5` | `driver = "chatml"` | `driver_args = { format = "qwen38" }` |
| `qwen36_27b_bonsai_mini` | `driver = "chatml"` | `driver_args = { format = "qwen38" }` |
| `qwen36_27b_mini` | `driver = "chatml"` | `driver_args = { format = "qwen35" }` |
| `qwen36_35b_a3b` | `driver = "chatml"` | `driver_args = { format = "qwen35" }` |
| `qwen36_35b_a3b_mini` | `driver = "chatml"` | `driver_args = { format = "qwen35" }` |
| `qwen36_35b_a3b_mini64` | `driver = "chatml"` | `driver_args = { format = "qwen35" }` |
| `qwen38_27b` | `driver = "chatml"` | `driver_args = { format = "qwen38" }` |
| `qwen38_27b_mini` | `driver = "chatml"` | `driver_args = { format = "qwen38" }` |
| `qwen38_flash_next` | `driver = "chatml"` | `driver_args = { format = "qwen38" }` |
| `qwen38_flash_next_mini` | `driver = "chatml"` | `driver_args = { format = "qwen38" }` |
| `qwen38_max` | `driver = "chatml"` | `driver_args = { format = "qwen38_max" }` |
| `qwen38_max_mini` | `driver = "chatml"` | `driver_args = { format = "qwen38_max" }` |
| `qwen3_0p6b` | `driver = "chatml"` | `driver_args = { format = "qwen3" }` |
| `qwen3_14b` | `driver = "chatml"` | `driver_args = { format = "qwen3" }` |
| `qwen3_1p7b` | `driver = "chatml"` | `driver_args = { format = "qwen3" }` |
| `qwen3_235b_a22b` | `driver = "chatml"` | `driver_args = { format = "qwen3" }` |
| `qwen3_235b_a22b_2507` | `driver = "chatml"` | `driver_args = { format = "qwen3_instruct" }` |
| `qwen3_235b_a22b_2507_mini` | `driver = "chatml"` | `driver_args = { format = "qwen3_instruct" }` |
| `qwen3_30b_a3b` | `driver = "chatml"` | `driver_args = { format = "qwen3" }` |
| `qwen3_30b_a3b_2507` | `driver = "chatml"` | `driver_args = { format = "qwen3_instruct" }` |
| `qwen3_30b_a3b_mini` | `driver = "chatml"` | `driver_args = { format = "qwen3" }` |
| `qwen3_32b` | `driver = "chatml"` | `driver_args = { format = "qwen3" }` |
| `qwen3_4b` | `driver = "chatml"` | `driver_args = { format = "qwen3" }` |
| `qwen3_4b_2507` | `driver = "chatml"` | `driver_args = { format = "qwen3_instruct" }` |
| `qwen3_8b` | `driver = "chatml"` | `driver_args = { format = "qwen3" }` |
| `qwen3_coder_30b_a3b` | `driver = "chatml"` | `driver_args = { format = "qwen3_coder" }` |
| `qwen3_coder_480b_a35b` | `driver = "chatml"` | `driver_args = { format = "qwen3_coder" }` |
| `qwen3_coder_480b_a35b_mini` | `driver = "chatml"` | `driver_args = { format = "qwen3_coder" }` |
| `qwen3_embed_mini` | `driver = "embed"` | `driver_args = { format = "qwen3" }` |
| `qwen3_embedding_0p6b` | `driver = "embed"` | `driver_args = { format = "qwen3" }` |
| `qwen3_embedding_4b` | `driver = "embed"` | `driver_args = { format = "qwen3" }` |
| `qwen3_embedding_8b` | `driver = "embed"` | `driver_args = { format = "qwen3" }` |
| `qwen3_next_80b_a3b` | `driver = "chatml"` | `driver_args = { format = "qwen3_next" }` |
| `qwen3_next_80b_a3b_mini` | `driver = "chatml"` | `driver_args = { format = "qwen3_next" }` |
| `qwen3_sim` | `driver = "chatml"` | `driver_args = { format = "qwen3" }` |
| `qwen3_sim4` | `driver = "chatml"` | `driver_args = { format = "qwen3" }` |
| `qwen3_vl_2b` | `driver = "chatml"` | `driver_args = { format = "qwen3_vl" }` |
| `qwen3_vl_30b_a3b` | `driver = "chatml"` | `driver_args = { format = "qwen3_vl" }` |
| `qwen3_vl_4b` | `driver = "chatml"` | `driver_args = { format = "qwen3_vl" }` |
| `qwen3_vl_8b` | `driver = "chatml"` | `driver_args = { format = "qwen3_vl" }` |
| `qwen3_vl_mini` | `driver = "chatml"` | `driver_args = { format = "qwen3_vl" }` |
| `qwen4_35b_a3b` | `driver = "qwen4"` | |
| `qwen4_35b_a3b_mini` | `driver = "qwen4"` | |
| `qwen_image_2p1` | `driver = "latent"` | `driver_args = { format = "qwen_image" }` |
| `qwen_image_2p1_mini` | `driver = "latent"` | `driver_args = { format = "qwen_image" }` |
| `r1_distill_qwen_1p5b` | `driver = "deepseek"` | `driver_args = { format = "r1_distill" }` |
| `snowflake_arctic_embed_l_v2p0` | `driver = "embed"` | `driver_args = { format = "arctic_v2" }` |
| `xlm_roberta_embed_mini` | `driver = "embed"` | |
| `z_image_turbo` | `driver = "latent"` | `driver_args = { format = "z_image" }` |

Where a release could not be held to its template:

- `deepseek_v3p2`, `deepseek_v4_*` and `deepseek_v41_*`: the releases state no
  default for thinking; these formats think unless a request says otherwise
  (`think_default = false` turns that around). They write no tools, so a request
  that offers any is refused. V4.1's own encoder adds an effort line and a system
  marker that `v4` does not write.
- `mimo2_*`: the template is the public `-RL` and `-MOPD` releases'; that
  `MiMo-V2.6-Flash` and `-Pro` chat alike is an assumption.
- `qwen3_*_2507`: the Instructs'. The Thinking releases share the configuration,
  and their template opens a thinking block this format does not.

`haru_4b` is a speech model whose release has no text chat, so it has no line
here; `driver = "chatml"` with `format = "qwen35"` talks to it as text.
