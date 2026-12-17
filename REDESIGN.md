# Model-Agnostic Pie & Poem Redesign — Engineering Handoff

## 1. Purpose & Non-Negotiable Principles

Pie's core goal is to be a **100% model-agnostic and modality-agnostic tensor & Wasm inferlet virtual machine**. Over time, attempts to make a single universal built-in inferlet (`compat-openai.wasm`) work automatically across 110+ models pushed model-specific assumptions downward into the Rust host engine, WIT ABI, and `.zt` tensor files.

This document specifies the target architecture and concrete implementation contracts to eliminate every model-specific and framework-abstraction smell from the codebase.

> [!IMPORTANT]
> Every design choice in this handoff follows three hard invariants:
> 1. **100% Model- & Modality-Agnostic Host VM**: Zero Rust code or host WIT interface may name a model family, chat template, `<think>` tag, tool-call syntax, speculative drafter (`mtp`, `dflash`, `eagle`), or diffusion schedule.
> 2. **`.poem` as the Pure Mathematical Single Source of Truth (SSOT)**: `.poem` files live outside the Rust binary, use standard relative file imports, and describe **only** tensor graphs, weight reading contracts, and tokenizer contracts — zero `SPECS` registries, zero `config.json` guesswork, and zero upward references to HTTP or `.wasm` drivers.
> 3. **Zero Evil Abstractions in Guest Space**: No `trait Chat`, no `trait Decode`, no inversion-of-control loops, no guest-to-guest WIT plugin layers (`pie:chat/codec`), and **never `minijinja`**. Drivers own flat procedural `for` loops and call concrete leaf functions operating on plain data structs.

---

## 2. System Architecture & Strict Downward Layering

Dependencies flow strictly downward. No lower layer knows why or how an upper layer invokes it.

```mermaid
flowchart TD
    Client["HTTP / WebSocket Clients (OpenAI, Anthropic, Gemini, pie CLI)"]
    Gateway["pie-gateway / pie-server Ingress (Generic /v1/* & /v1beta/* Relay)"]
    Driver["Driver Inferlet (.wasm in share/pie/drivers/ — Flat Loop + Leaf Helpers)"]
    Examples["Ad-hoc Inferlets (pie run my_app.wasm / examples/)"]
    Compat["Guest Leaf Crates (crates/inferlet + concrete wire/step helpers, 0 traits)"]
    HostVM["Host VM (crates/runtime, engine, backend-*, tokenizer, grammar)"]
    Poem["External Model Program (.poem in share/pie/models/ — Math & Tokenizer SSOT)"]
    Weights["Pure Checkpoint Data (.safetensors, .gguf, pure .zt + tokenizer data)"]

    Client --> Gateway
    Gateway -->|"HTTP Envelope JSON"| Driver
    Client -->|"WebSocket pie run"| Examples
    Driver --> Compat
    Examples --> Compat
    Compat -->|"Minimal WIT: forward, working-set, tokenizer, grammar, channel"| HostVM
    HostVM -->|"Evaluates 1 target file + relative loads"| Poem
    HostVM -->|"Reads raw tensors & merge tables"| Weights
    Poem -.->|"Declares tensor & tokenizer contracts"| Weights
```

### 2.1 Repository Layout vs Installed FHS Layout

Eliminating `crates/builtins` (and its nested sub-Cargo `crates/builtins/build.rs`) removes all compile-time Wasm/Poem embedding from host binaries and resolves the current three-way `inferlet` directory collision (`crates/inferlet` vs `crates/builtins/inferlets` vs `inferlets/`).

| Repository Path | Build Target | Installed Path (`<prefix>/`) | Responsibility |
|---|---|---|---|
| `bin/*` | Native host | `bin/pie*` | `pie` (thin CLI), `pie-server`, `pie-worker`, `pie-controller`, `pie-gateway`, `pie-pool` |
| `tools/*` | Native host | `bin/{ztensor,pie-tune,pie-doctor}` | Offline tensor conversion, hardware tuning, diagnostics |
| `crates/*` | Native `rlib` (+ `wasm32` for guest SDK) | *(linked)* | Host VM crates + guest leaf SDK crates (`inferlet`, `inferlet-macros`, `inferlet-wire`) |
| `kernels/*` | GPU / JIT | *(backend packs)* | Hardware compute kernels (CUDA, Metal, Vulkan, WebGPU) |
| `models/` | Plain text (`.poem`) | `share/pie/models/` | Modular `.poem` architectures, `lib/*.poem` math/codec helpers, size entrypoints |
| `drivers/` | `wasm32-wasip3` (`cdylib`) | `share/pie/drivers/*.wasm` | Official HTTP-serving inferlets (`chatml.wasm`, `deepseek.wasm`, `latent.wasm`, …) |
| `policies/` | `wasm32` PLEX component | `share/pie/policies/*.wasm` | Worker & cluster scheduling policies (moved out of `crates/builtins/policies`) |
| `examples/` | `wasm32-wasip3` / Py / JS | *(not shipped)* | The 50+ tutorial, sampling, and paper benchmark inferlets (moved from `inferlets/`) |
| `packages/*` | Language bindings | SDK packages | Python, Node/Web, C, Kotlin, Swift SDKs |

---

## 3. Design Decision 1: External Modular `.poem` DSL

### 3.1 What Changes
1. **Zero Embedded `.poem` Bytes**: Delete `crates/runtime/build.rs` and remove embedded `CODEC` (`//pie/codec.poem`) from `crates/poem/src/star/package.rs` (L65). Move `codec.poem` to `models/lib/codec.poem`.
2. **Standard Relative Imports (`load("./...")`)**: Replace `//lib/` and `//pie/` virtual prefixes with standard filesystem-relative resolution anchored at the importing `.poem` file's parent directory:
   - Canonicalize resolved paths, cache frozen `FrozenModule`s by canonical path so shared `lib/*.poem` modules evaluate once per load, and reject import cycles with the full import chain.
   - For filesystem-less hosts (`wasm32-unknown-unknown` in `packages/javascript/server-web/rust/page.rs` L201-L213), accept an in-memory map `{ relative_path: source_text }` resolved by the same relative-path normalizer.
3. **Eliminate `SPECS`, `schema(...)`, and Deployment Slugs**:
   - Delete `SPECS = [spec(...)]`, `schema(...)`, and string-slug parsing (`"qwen35-d0.8b-u4g64-kv-bf16-yarn4-tp2"` in `crates/poem/src/star/manifest.rs` L564-L620 and `crates/runtime/src/model.rs` L24-L42).
   - Every runnable `.poem` entrypoint exports a single `MODEL = model(...)` value.
   - Architecture families factor shared graph logic into an ordinary `.poem` module (`qwen4.poem`) and expose 3-line per-size entrypoints (`qwen4_8b.poem`, `qwen4_32b.poem`). Users with custom layer counts or pruned checkpoints write a 3-line local `.poem` importing `qwen4.poem`.
   - Weight quantization recipes (`bf16`, `e4m3tile128`, `nvfp4`, `u4g64`) are **not** separate `.poem` files; `checkpoints(b, s)` inspects stored tensor dtypes via `stored(name)` in `lib/codec.poem`. Runtime knobs (`kv_dtype`, `tp`, `pp`, `ep`) live strictly in `config.toml` / daemon flags.
4. **Explicit Resolution Without Directory Scanning**:
   - `spec` in `config.toml` (or `<spec>` on CLI):
     - If it contains `/` or ends with `.poem` (e.g. `./my_qwen.poem`), open that exact path.
     - Otherwise treat it as a stem name (e.g. `qwen4_8b`) and open `<exe_dir>/../share/pie/models/qwen4_8b.poem` (with workspace dev fallback `<exe_dir>/../../models/qwen4_8b.poem`).
   - Boot opens **one** entry `.poem` file and its transitive `load(...)` imports — never scanning 110 unrelated model files. Delete `[runtime] models_dir`.

### 3.2 Concrete `.poem` Examples

#### A. Shared Architecture + Per-Size Entrypoint (`qwen4.poem` + `qwen4_8b.poem`)
```python
# models/qwen4.poem
load("./lib/nn.poem", "attention", "rmsnorm", "swiglu")
load("./lib/elemwise.poem", "residual_add")
load("./lib/codec.poem", "read_weight")
load("./lib/tokenizers.poem", "QWEN4_SPLIT_REGEX")

def layer(hidden, q_heads, kv_heads, head_dim, inter, theta, eps):
    s = struct(
        attn_norm = rmsnorm(hidden, eps = eps),
        attn      = attention(hidden, q_heads, kv_heads, head_dim, theta = theta, eps = eps),
        mlp_norm  = rmsnorm(hidden, eps = eps),
        mlp       = swiglu(hidden, inter),
    )

    def forward(s, x, kv, pos):
        x = residual_add(x, s.attn(s.attn_norm(x), kv = kv, pos = pos))
        x = residual_add(x, s.mlp(s.mlp_norm(x)))
        return x

    return module(s, forward)

def qwen4(layers, hidden, q_heads, kv_heads, head_dim, inter, vocab = 248320, theta = 1000000.0, eps = 1e-6, tied = False):
    s = struct(
        tok = tokenizer.byte_bpe(
            vocab = vocab,
            split = QWEN4_SPLIT_REGEX,
            prefer_whole_token = True,
            specials = {
                "<|endoftext|>": 151643,
                "<|im_start|>":  151644,
                "<|im_end|>":    151645,
                "<think>":       151667,
                "</think>":      151668,
            },
        ),
        embed  = embed(vocab, hidden),
        layers = [layer(hidden, q_heads, kv_heads, head_dim, inter, theta, eps) for _ in range(layers)],
        norm   = rmsnorm(hidden, eps = eps),
        head   = None if tied else linear(hidden, vocab),
    )

    def forward(s, inputs):
        x = s.embed(inputs.tokens())
        for i, l in enumerate(s.layers):
            x = l(x, kv = inputs.kv(i), pos = inputs.positions())
        logits = ops.linear.lm_head(s.norm(x), s.embed if tied else s.head)
        output("logits", logits, readout = True)

    def checkpoints(b, s):
        b.read_tokenizer(s.tok, ["tokenizer.json", "tiktoken.model"])
        read_weight(b, s.embed, "model.embed_tokens.weight")
        for i, l in enumerate(s.layers):
            p = "model.layers.{}.".format(i)
            read_weight(b, l.attn_norm.weight, p + "input_layernorm.weight")
            read_weight(b, l.attn.qkv, [p + "self_attn.q_proj.weight", p + "self_attn.k_proj.weight", p + "self_attn.v_proj.weight"])
            read_weight(b, l.attn.o,   p + "self_attn.o_proj.weight")
            read_weight(b, l.mlp_norm.weight, p + "post_attention_layernorm.weight")
            read_weight(b, l.mlp.gate_up, [p + "mlp.gate_proj.weight", p + "mlp.up_proj.weight"])
            read_weight(b, l.mlp.down,    p + "mlp.down_proj.weight")
        read_weight(b, s.norm.weight, "model.norm.weight")
        if not tied:
            read_weight(b, s.head, "lm_head.weight")

    return model(s, forward, checkpoints = checkpoints)
```

```python
# models/qwen4_8b.poem  (zero mention of HTTP, drivers, or chat templates!)
load("./qwen4.poem", "qwen4")

MODEL = qwen4(layers = 36, hidden = 4096, q_heads = 32, kv_heads = 8, head_dim = 128, inter = 12288)
```

#### B. Multi-Tokenizer Model (`flux.poem`, `-a size=dev`) & Zero-Tokenizer Model (`dino3_vitl.poem`)
```python
# models/flux.poem (excerpt: multiple named tokenizers bound cleanly)
s = struct(
    clip_tok = tokenizer.char_bpe(
        vocab = 49408,
        lowercase = True,
        split = CLIP_SPLIT_REGEX,
        end_of_word = "</w>",
        specials = {"<|startoftext|>": 49406, "<|endoftext|>": 49407},
    ),
    t5_tok = tokenizer.unigram(
        vocab = 32128,
        replacement = "▁",
        prepend_always = True,
        unk_id = 2,
        specials = {"<pad>": 0, "</s>": 1, "<unk>": 2},
    ),
    clip_embed = embed(49408, 768),
    t5_embed   = embed(32128, 4096),
    # ... DiT & VAE blocks ...
)

def checkpoints(b, s):
    b.read_tokenizer(s.clip_tok, ["tokenizer/tokenizer.json"])
    b.read_tokenizer(s.t5_tok,   ["tokenizer_2/tokenizer.json", "tokenizer_2/spiece.model"])
    # ...
```

```python
# models/dino3_vitl.poem (excerpt: no tokenizer field -> 0 tokenizers loaded!)
s = struct(
    patch_embed = conv2d(3, 1024, kernel = 16, stride = 16),
    layers      = [vit_block(1024, heads = 16) for _ in range(24)],
)
```

---

## 4. Design Decision 2: Pure Checkpoints & `.zt` De-Stamping

Checkpoints (`.safetensors`, `.gguf`, `.zt`) are treated strictly as **passive tensor containers** (`{ name -> (dtype, shape, bytes) }`):
- **No `config.json` dependency**: Dimension mismatches fail immediately at boot when `checkpoints(b, s)` validates declared parameter shapes against stored tensor extents.
- **Restore 100% `.zt` format purity**:
  - Delete `pie.serving/1` header stamps (`Stamp` in `crates/checkpoint/src/serving.rs`) and `__meta__/*` hidden non-tensor blobs (`crates/checkpoint/src/file/meta.rs`).
  - `tools/ztensor` becomes a pure, model-agnostic tensor container converter/inspector (`safetensors` / `gguf` / `npy` ↔ `.zt` with Zstd/zero-copy alignment), free of `runtime` or `.poem` dependencies.
  - Backend-specific tile repacking happens at engine load time in memory (or transparently cached under `<os_cache>/pie/blobs/` keyed by content hash + hardware layout), so a single `.zt` file is 100% portable across CUDA, Metal, Vulkan, WebGPU, and CPU.

---

## 5. Design Decision 3: Tokenizer as a Discrete Weight Resource

> [!NOTE]
> A 250k-vocab BPE merge table + regex/Aho-Corasick automaton occupies ~35–60 MiB in RAM. Because Pie isolates each request in its own pooled Wasm linear memory (`crates/server/src/config.rs` L436-L448, up to 1,024 slots) and precompiles grammar bitmask tries across the full vocabulary, **BPE/Unigram/WordPiece & Grammar execution stays in the Host VM**, while **all model-specific pipeline parameters move into `.poem`**.

1. **Purge Model Names from `crates/tokenizer`**:
   - Delete `KIMI_TIKTOKEN_REGEX`, `QWEN4_TIKTOKEN_REGEX`, `KIMI_PROFILE`, `QWEN4_PROFILE` from `crates/tokenizer/src/loader/tiktoken.rs` (L10-L31) and `"qwen2"` / `"qwen35"` branches from `crates/tokenizer/src/loader/gguf.rs`.
   - `crates/tokenizer` accepts a pure `TokenizerSpec` (built from `.poem`'s `tokenizer.byte_bpe(...)`, `unigram(...)`, `wordpiece(...)`, `char_bpe(...)`, `sentencepiece_bpe(...)`) plus raw vocab/merge bytes from `tokenizer.json`, `*.tiktoken`, `spiece.model`, or `.gguf` KV tables, and verifies `vocab` count + pinned `specials` IDs at boot.
2. **Delete Dummy Tokenizer Heuristics**:
   - Delete `allows_absent_tokenizer` (`vocab <= 2048`) and `Tokenizer::from_vocab(&["</s>"])` in `crates/runtime/src/model.rs` (L67-L125). Host holds `BTreeMap<String, Arc<Tokenizer>>` matching the exact tokenizer fields declared on `s` in `.poem` (empty map when none declared).
3. **Path Resolution in `config.toml`**:
   - When `weights` is a directory (e.g. `./Qwen4-8B`) or `.gguf`, `b.read_tokenizer(s.tok, [...])` resolves relative to `weights`.
   - When `weights` is a standalone pure `.zt` / `.safetensors` file without sidecar tokenizer files, `[model] tokenizer` overrides the path (`tokenizer = "./tokenizer.json"` for single-tokenizer models, or `tokenizer = { clip_tok = "...", t5_tok = "..." }` for multi-tokenizer models).

---

## 6. Design Decision 4: Host WIT, Daemon CLI & `config.toml` Contract

### 6.1 Host WIT Cleanup (`crates/inferlet/wit/`)

- **Delete files completely**: `chat.wit`, `reasoning.wit`, `tools.wit`; delete host crate `crates/chat-template` (all 22 vendor files, 5,689 LOC).
- **Trim `model.wit`**:
  - Delete `architecture`, `block-drafter`, `draft-block`, `draft-depth`, `latent-space`, `latent`, `schedule-kind`, and diffusion schedule functions.
  - Keep pure graph introspection: `name`, `switches`, `lane(switches) -> result<lane-decl, error>` (`inputs`, `outputs`, `state`, `embeds`). Draft heads (`mtp`, `dflash`), vision towers, and VAE stages are simply ordinary named switches/inputs/outputs declared by `.poem`.
- **Generalize `tokenizer.wit` & `grammar.wit` to Named Resource Handles**:
  ```wit
  interface tokenizer {
      use types.{error};

      record token {
          id: u32,
          bytes: list<u8>,
      }

      resource handle {
          encode: func(text: string) -> list<u32>;
          /// Encode raw text without matching special-token literals (prevents prompt injection).
          encode-ordinary: func(text: string) -> list<u32>;
          decode: func(tokens: list<u32>) -> result<string, error>;
          token-id: func(special: string) -> option<u32>;
          token-bytes: func(tokens: list<u32>) -> list<list<u8>>;
          tokens-with-prefix: func(prefix: list<u8>) -> list<u32>;
          vocab-size: func() -> u32;
          special-tokens: func() -> list<token>;
      }

      /// Look up a tokenizer resource declared in `.poem` (e.g. "tok", "clip_tok", "t5_tok").
      get: func(name: string) -> option<handle>;
      /// Names of all tokenizers bound by the loaded `.poem` (empty for vision-only backbones).
      list: func() -> list<string>;
  }
  ```
  *(Note: `grammar` constructors take `borrow<tokenizer.handle>` so constrained decoding works cleanly even on multi-tokenizer models.)*
- **De-bias `media.wit`**: Remove VLM-specific placeholder token splicing (`<|vision_start|>` + pad run + `<|vision_end|>`) and dead `Gemma4AudioFeatureExtractor` stubs from the host; keep pure codec decoding/resampling (`frames.wit`: PNG/JPEG/GIF/WAV ↔ raw pixel/PCM buffers) while `.poem` ports receive tensor patches/features directly and drivers assemble their own token IDs.

### 6.2 `config.toml` & Daemon CLI (`pie-server` / `pie-worker`)

`.poem` contains zero `driver` references. HTTP API serving is bound explicitly in `config.toml` or via `--driver`:

```toml
[model]
name = "qwen4-8b"
spec = "qwen4_8b"                   # share/pie/models/qwen4_8b.poem, or "./custom.poem"
weights = "./Qwen4-8B"              # checkpoint dir, .gguf, or pure .zt
# tokenizer = "./tokenizer.json"    # optional; needed only when weights has no co-located tokenizer
driver = "chatml"                   # optional; share/pie/drivers/chatml.wasm, or "./my_driver.wasm"
# driver_args = { thinking = true } # optional opaque JSON table passed to driver envelope
# kv_dtype = "bf16"                 # optional runtime KV cache dtype override

[engine]
kind = "cuda"
device = "cuda:0"
```

CLI shorthand:
```bash
# Compute-only VM (serves `pie run <inferlet.wasm>` over WebSocket; HTTP /v1/* returns 404):
pie-server qwen4_8b ./Qwen4-8B

# With HTTP serving driver mounted on /v1/* and /v1beta/*:
pie-server qwen4_8b ./Qwen4-8B --driver chatml

# Full configuration file:
pie-server -c config.toml
```

> [!WARNING]
> Delete obsolete `[model]` fields from `crates/server/src/config.rs` (L576-L654) (`source` → `weights`, delete `weight_precision`, `skip_parts`, `drafter`, `rope_scaling`) and delete `[runtime] models_dir`. Unknown keys must continue to fail fast with file/line diagnostics.

---

## 7. Design Decision 5: Zero-Abstraction `drivers/` & Leaf Helpers

### 7.1 Ontology: `Inferlet` (Mechanism) vs `Driver` (Role)
- **Inferlet**: Any Wasm component targeting `pie:inferlet` (`#[inferlet::main]`).
- **Driver**: An inferlet bound via `[model] driver` to handle HTTP `/v1/{*rest}` and `/v1beta/{*rest}` requests relayed by `crates/gateway/src/ingress/compat.rs`.
  - Delete `COMPAT_ROUTES` from `crates/client/src/lib.rs` (L13-L19).
  - Gateway forwards `{"method", "path", "query", "headers", "body", "time", "driver_args"}` to the bound driver inferlet (or returns HTTP `404` explaining no `[model] driver` is configured).

### 7.2 Inversion Removed: Concrete Leaf Helpers + Flat Driver Loop
Instead of `compat-openai.wasm` owning `main()` and calling down through traits (`Instruct`, `ChatDecoder`, `ReasoningDecoder`, `ToolDecoder` — 12,292 LOC across `chat-template` + `builtins/inferlets`), **each driver owns `main()` and its `for` loop**, calling pure data/step leaf functions from `crates/inferlet` (or `crates/inferlet-wire`):

- **Wire Leaf Functions (`inferlet_wire`)**: Plain `serde` structs and formatting functions — `parse_chat_request(&envelope) -> Result<(ChatProtocol, ChatRequest)>`, `sse_text(proto, id, text) -> String`, `sse_reasoning(...)`, `sse_tool_call(...)`, `sse_done(proto, usage)`, `parse_embeddings_request(...)`, `parse_image_request(...)`. **Zero traits, zero callbacks.**
- **Step Leaf Functions (`inferlet::step`)**: Single-round GPU submission helpers — `prefill(&pipe, &mut kv, &tokens, &sampling)`, `step_one(&pipe, &mut kv, token, &sampling, matcher)`, `step_mtp(...)`, `step_dflash(...)`, `verify_point_rows(...)`. **Never owns the outer loop.**

#### Example: `drivers/chatml/src/lib.rs` (Zero-Trait Flat Control Flow)
```rust
use inferlet::grammar::{Grammar, Matcher};
use inferlet::step::{prefill, step_dflash, step_mtp, step_one};
use inferlet::{Tokenizer, WorkingSet};
use inferlet_wire::{ChatProtocol, Envelope, Role, emit_error, emit_json, emit_sse, parse_chat, sse_content, sse_done, sse_reasoning, sse_tool_call};

#[inferlet::main]
async fn main(raw: String) -> Result<String, String> {
    let env = Envelope::parse(&raw)?;
    let (proto, req) = match parse_chat(&env) {
        Ok(parsed) => parsed,
        Err(api_err) => return Err(emit_error(api_err)),
    };

    let tok = Tokenizer::get("tok").ok_or("model declares no `tok` tokenizer")?;
    let im_start  = tok.token_id("<|im_start|>").ok_or("missing <|im_start|>")?;
    let im_end    = tok.token_id("<|im_end|>").ok_or("missing <|im_end|>")?;
    let eot       = tok.token_id("<|endoftext|>");
    let stops: Vec<u32> = [Some(im_end), eot].into_iter().flatten().collect();
    let think_open  = tok.token_id("<think>");
    let think_close = tok.token_id("</think>");
    let tool_open   = tok.token_id("<tool_call>");
    let tool_close  = tok.token_id("</tool_call>");

    // 1. Token-exact prompt construction (`encode_ordinary` prevents special-token injection)
    let mut prompt = Vec::new();
    for msg in &req.messages {
        prompt.push(im_start);
        prompt.extend(tok.encode_ordinary(msg.role.as_str()));
        prompt.extend(tok.encode_ordinary("\n"));
        prompt.extend(tok.encode_ordinary(&msg.content));
        prompt.push(im_end);
        prompt.extend(tok.encode_ordinary("\n"));
    }
    prompt.push(im_start);
    prompt.extend(tok.encode_ordinary("assistant\n"));

    let mut in_think = false;
    if let (true, Some(open), Some(close)) = (req.enable_thinking, think_open, think_close) {
        prompt.push(open);
        prompt.extend(tok.encode_ordinary("\n"));
        in_think = true;
    } else if let (false, Some(open), Some(close)) = (req.enable_thinking, think_open, think_close) {
        prompt.extend([open, close]);
        prompt.extend(tok.encode_ordinary("\n\n"));
    }

    // 2. Flat generation loop owned directly by main — kv, grammar, and parser share one scope
    let mut kv = WorkingSet::new()?;
    let tool_grammar = req.tool_json_schema().map(|s| Grammar::from_json_schema(&tok, &s)).transpose()?;
    let mut active_matcher: Option<Matcher> = req
        .response_json_schema()
        .map(|s| Grammar::from_json_schema(&tok, &s).map(|g| Matcher::new(&g, &stops)))
        .transpose()?;

    let has_dflash = inferlet::model::has_switch("mode", "dflash");
    let has_mtp    = inferlet::model::has_output("mtp.drafts");

    let mut pending = Vec::new();
    let mut tool_buf: Option<String> = None;
    pending.push(prefill(&mut kv, &prompt, &req.sampling, active_matcher.as_mut()).await?);

    let mut generated = 0usize;
    'outer: while generated < req.max_tokens {
        for cur in pending.drain(..) {
            if cur == im_end || Some(cur) == eot {
                break 'outer;
            }
            generated += 1;

            if in_think && Some(cur) == think_close {
                in_think = false;
                continue;
            }
            if tool_buf.is_none() && Some(cur) == tool_open {
                tool_buf = Some(String::new());
                if let Some(g) = &tool_grammar {
                    active_matcher = Some(Matcher::new(g, &stops));
                }
                continue;
            }
            if let Some(buf) = &mut tool_buf {
                if Some(cur) == tool_close {
                    emit_sse(sse_tool_call(proto, &req.id, buf));
                    tool_buf = None;
                    active_matcher = None;
                } else {
                    buf.push_str(&tok.decode(&[cur])?);
                }
                continue;
            }

            let piece = tok.decode(&[cur])?;
            if req.stream {
                if in_think { emit_sse(sse_reasoning(proto, &req.id, &piece)); }
                else        { emit_sse(sse_content(proto, &req.id, &piece)); }
            }
        }

        // Speculative or single-token step with coordinated KV + grammar rollback in one place
        let last = kv.last_token();
        if has_dflash {
            pending = step_dflash(&mut kv, last, &req.sampling, active_matcher.as_mut()).await?;
        } else if has_mtp {
            pending = step_mtp(&mut kv, last, &req.sampling, active_matcher.as_mut()).await?;
        } else {
            pending.push(step_one(&mut kv, last, &req.sampling, active_matcher.as_mut()).await?);
        }
    }

    if req.stream {
        emit_sse(sse_done(proto, prompt.len(), generated));
        Ok(String::new())
    } else {
        Ok(emit_json(proto, &req.id, prompt.len(), generated))
    }
}
```

### 7.3 Canonical `drivers/` Naming Rules & Roster

1. **Flat namespace, zero redundant affixes**: Never add `driver`, `serve`, `compat`, `openai`, or `llm`; never nest subdirectories under `drivers/`.
2. **Protocol/class name for shared contracts; lineage stem for proprietary contracts**: Use `chatml` (not `qwen`), `latent` (not `flux`), `embed` (not `bert`).
3. **Never split filenames by speculative head (`-mtp`, `-dflash`) or minor generation (`glm45`/`glm47`)**: Draft heads are leaf step calls inside the driver loop.
4. **Single lowercase word preferred; `snake_case` when compound**: Matches `models/README.md` (L49) and Cargo's `cdylib` output rule (`<crate_name>.wasm`), ensuring `folder == crate == <name>.wasm == config driver`.

| Driver (`drivers/<name>/`) | Artifact | Scope & Endpoints |
|---|---|---|
| `raw` | `raw.wasm` | Base completion models (`gpt2`, `falcon`, `llama2`); `/v1/completions` |
| `chatml` | `chatml.wasm` | Standard ChatML class (`qwen*`, `ernie5`, `gigachat4`, `infix`, `lfm2`, …); OpenAI / Anthropic / Gemini |
| `harmony` | `harmony.wasm` | OpenAI Harmony channel protocol (`gpt_oss`) |
| `llama` | `llama.wasm` | Llama 3 / 4 header & python-tag protocol |
| `gemma` | `gemma.wasm` | Gemma 2 / 3 / 4 turn & thought protocol |
| `deepseek` | `deepseek.wasm` | DeepSeek V3 / R1 / V4 turn & tool protocol |
| `glm` | `glm.wasm` | GLM 4 / 4.5 / 4.7 / 5 unified protocol |
| `kimi` | `kimi.wasm` | Kimi K2 / K3 unified protocol |
| `minimax` | `minimax.wasm` | MiniMax M1 / M2 / M3 unified protocol |
| `embed` | `embed.wasm` | Embeddings class (`bert`, `modernbert`, `xlm_roberta`, `nomic_embed`, `qwen3_embed`, `clip`); `/v1/embeddings` |
| `latent` | `latent.wasm` | Rectified-flow / diffusion image & video class (`flux*`, `sd*`, `wan2`, `ltx2`, `hunyuan_video`, …); `/v1/images/*` |
| `discrete` | `discrete.wasm` | Discrete block-diffusion language models (`gemma4_diffusion`) |
| `qwen3_asr` | `qwen3_asr.wasm` | Speech transcription (`qwen3_asr`); `/v1/audio/transcriptions` |
| `qwen3_tts` | `qwen3_tts.wasm` | Speech synthesis (`qwen3_tts`); `/v1/audio/speech` |
| `prefill` | `prefill.wasm` | Internal worker helper for disaggregated PD prefill offload |

---

## 8. Phased Migration & Deletion Plan

Execute in six self-contained phases so every intermediate state compiles and passes CI gates:

### Phase 1 — Pure External `.poem` Loader & Relative `load("./...")`
- Move `crates/poem/src/star/codec.poem` to `models/lib/codec.poem` and add `models/lib/tokenizers.poem`.
- Implement relative-path `load("./...")` with canonical-path caching & cycle detection in `crates/poem/src/star/package.rs`.
- Add single-entry `MODEL = model(...)` evaluation alongside first-class named `tokenizer.*` resources and `b.read_tokenizer(...)` in `crates/poem/src/star/`.
- Migrate compiler/backend unit tests (`backend-cpu`, `backend-cerebras`, `poem-compiler`, `tools/wafer`) off `poem_compiler::catalog::repository()` onto minimal synthetic micro-fixtures under `tests/fixtures/*.poem`.

### Phase 2 — De-Stamp `.zt` & Purge Model Names from `crates/tokenizer`
- Remove `pie.serving/1` (`crates/checkpoint/src/serving.rs`) and `__meta__` (`crates/checkpoint/src/file/meta.rs`); update `tools/ztensor` to pure format conversion/inspection.
- Refactor `crates/tokenizer` to build pipelines directly from Poem's `TokenizerSpec`, deleting `KIMI_TIKTOKEN_REGEX`, `QWEN4_TIKTOKEN_REGEX`, and GGUF model-name branches.
- Delete `vocab <= 2048` dummy-tokenizer heuristics in `crates/runtime/src/model.rs` (L67-L125).

### Phase 3 — Convert `models/*.poem` to Modular Architecture + Entrypoint Files
- Convert `models/*.poem` from monolithic `SPECS` arrays to modular `<family>.poem` + `<family>_<size>.poem` files with relative `./lib/...` imports and zero `template(...)` calls.
- Delete `crates/runtime/build.rs` and `runtime::catalog` embedded static tables; wire `<exe_dir>/../share/pie/models/` resolution.

### Phase 4 — Host WIT Pruning & Named Tokenizer Resource
- Delete `chat.wit`, `reasoning.wit`, `tools.wit`, and `crates/chat-template`.
- Trim `model.wit` and `media.wit`; update `tokenizer.wit` and `grammar.wit` to named `tokenizer.handle` resources; run `scripts/sync-wit.sh`.

### Phase 5 — `drivers/`, `policies/`, `examples/` & Leaf Wire/Step Helpers
- Move current `inferlets/*` tutorials/benchmarks to `examples/`.
- Extract `crates/builtins/policies/*` to top-level `policies/` (`<prefix>/share/pie/policies/`).
- Create concrete leaf helpers (`crates/inferlet-wire` + `inferlet::step`) and build canonical `drivers/*` workspace (`<prefix>/share/pie/drivers/`), then delete `crates/builtins`.

### Phase 6 — Daemon Config, Generic Gateway Relay, Packaging & Verification
- Update `[model]` in `crates/server/src/config.rs` (`spec`, `weights`, optional `tokenizer`, optional `driver`, `driver_args`, `kv_dtype`), `pie-server` / `pie-worker` CLI (`<spec> <weights> [--driver ...]`), and language SDK configs (`packages/{python,javascript,c,kotlin,swift}`).
- Generalize `crates/gateway/src/ingress/compat.rs` to relay `/v1/*` and `/v1beta/*` to the bound `driver` inferlet; delete `COMPAT_ROUTES`.
- Update `scripts/install.sh`, `.github/workflows/build.yml`, `scripts/dag-audit.py`, and `README.md`.
- Pass all static audits (`dag-audit.py`, `cfg-feature-audit.py`, `workflow-ref-audit.py`), full 7-gate Clippy matrix (`-D warnings`, including `wasm32-unknown-unknown`), and live GPU E2E tests across `chatml`, `deepseek`, `embed`, `latent`, and pure `.zt`/`.safetensors` loading.
