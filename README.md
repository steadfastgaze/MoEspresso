<img src="docs/assets/hero.webp" alt="MoEspresso" width="100%">

# MoEspresso

MoEspresso is a research engine that runs large Mixture-of-Experts language
models on Apple Silicon, including Macs with much less memory than the model,
and in its 4.x releases it brings Cache-Prior routing out of research and into
an engine you can use every day. It keeps the experts the model uses most in
unified memory, loads the others from the SSD when the router asks for them
and, when the choice is close, prefers the ones already in memory, so every
expert stays available while far fewer bytes are read for each token. The
runtime is written in Rust with native Metal kernels and provides local
generation and an OpenAI-compatible server for chat, reasoning and coding
agents.

With the 165 GiB Q4 GGUF file of Qwen3.8-Flash-Next, MoEspresso decodes 27 to 28
tokens per second, and 34 to 38 with speculative decoding, on an M3 Max with
128 GB whose GPU is limited to 32 GiB. That limit simulates a smaller Mac only
in part, and a Mac that really has 32 GB is slower, as the next paragraph
reports.

MoEspresso 4.0 was measured on a borrowed 2021 M1 Max with 32 GB, which made it
look like an engine for older Macs, while development has since moved to an M3
Max with 128 GB, where smaller Macs are simulated by limiting how much memory
the GPU may wire. On such an M1 Max, with the disk cache off and without
speculative decoding, 4.1 decodes about 10 to 11 tokens per second from the Q2
file with Cache-Prior and about 7 without it, and about 13 from the native
package, which stays faster there because it leaves room for more expert slots,
201 against 179 at most.

## Model inputs

MoEspresso reads the GGUF files of Qwen3.8-Flash-Next, a 125B MoE with 6B
parameters active per token, that Salvatore Sanfilippo (antirez) published for
[DwarfStar](https://github.com/antirez/ds4) in
[antirez/qwen3.8-flash-next-gguf](https://huggingface.co/antirez/qwen3.8-flash-next-gguf),
and uses them as they are, with their own tokenizer and chat template and
without conversion. The two files differ only in their routed experts, which
take 63.4 GiB in `Qwen3.8-Flash-Next-Q4.gguf` and 35.4 GiB in
`Qwen3.8-Flash-Next-Q2.gguf`, while both keep the model's original BF16 PLE
memory on the SSD. On a Mac with 32 GB start with Q2, which fits almost twice as
many experts in the same memory and is also the smaller download, 137 GiB
against 165, and from 64 GB choose Q4, which stays much closer to the original
model ([see below](#cache-prior-under-a-memory-limit)).

Earlier releases used a native package,
[Qwen3.8-Flash-Next-MoEspressoV3](https://huggingface.co/steadfastgaze/Qwen3.8-Flash-Next-MoEspressoV3),
whose experts are stored in the IQ_K formats of ik_llama.cpp, chosen for their
quality at two bits per weight at the price of a slower prefill. Over the last
two months it became clear that prefill speed, which decides how long you wait
for the first token after pasting a long file or resuming an agent session,
matters as much in everyday use as decode speed does: on an M3 Max with 128 GB a
1,745-token prompt prefills at about 610 tokens per second from the Q2 file and
at about 430 from the native package. On that Mac decode is as fast as before
without speculative decoding and 25 to 40% faster with it, even with a bounded
expert pool, because antirez's files include the model's prediction block,
which speculative decoding uses to draft tokens, and the native package was
published without it. On a Mac with 32 GB speculative decoding has run only
with the pool held at 40 slots, so no gain is claimed for it there. Work on
prefill itself is under way, but until it lands these files are a good common
standard, so the native package keeps working without conversion and is
deprecated.

Older DeepSeek and Ornith packages are no longer supported in MoEspresso 4.0.
To use them, install MoEspresso 3 instead:

```sh
brew install steadfastgaze/tap/moespresso@3
```

## Install and run

Use an Apple Silicon Mac with Metal support and enough SSD space for the
selected file. Install the engine and the Hugging Face CLI with Homebrew, then
download the Q2 file into the `Models` folder in your home directory, or the Q4
file on a Mac with 64 GB or more by changing its name:

```sh
brew install steadfastgaze/tap/moespresso
brew install hf
hf download antirez/qwen3.8-flash-next-gguf Qwen3.8-Flash-Next-Q2.gguf \
  --local-dir "$HOME/Models/qwen3.8-flash-next-gguf"
```

Start the OpenAI-compatible server:

```sh
moespresso serve "$HOME/Models/qwen3.8-flash-next-gguf/Qwen3.8-Flash-Next-Q2.gguf"
```

The server exposes `POST /v1/chat/completions` and `GET /health` on
`127.0.0.1:8080`. Thinking is enabled at medium effort by default. Requests can
select `low`, `medium` or `xhigh` through `reasoning_effort`. The server runs
one request at a time and keeps conversation state for subsequent turns.
It has no authentication; keep the listener on loopback.

For one generation without the HTTP server:

```sh
moespresso generate "$HOME/Models/qwen3.8-flash-next-gguf/Qwen3.8-Flash-Next-Q2.gguf" \
  --prompt "Explain why B-trees work well on SSDs." --max-tokens 512
```

The `PACKAGE` argument also accepts the directory of a native package, and
memory, routing and cache options apply to both inputs.

### Measure speed

With the server running, use the built-in speed check:

```sh
moespresso speed
```

Each topic result prints as its request finishes, with prefill and decode
rates, first-token latency and cache reuse. A separate approximately 4K-token
prefill follows, then an interactive prompt offers a longer 32K test.
The report includes the server's capacity, context, routing and cache settings.
See [speed measurement](docs/speed_comparison.md) for timing definitions and
repeatable comparisons.

### Use it with OpenCode

With the server running and [OpenCode](https://opencode.ai/docs/) installed,
paste this function into Bash or zsh. It selects the local provider without
changing OpenCode's global configuration:

```sh
moecode() {
  OPENCODE_DISABLE_MODELS_FETCH=1 \
  OPENCODE_CONFIG_CONTENT='{
    "enabled_providers": ["moespresso"],
    "provider": {
      "moespresso": {
        "npm": "@ai-sdk/openai-compatible",
        "name": "MoEspresso (local)",
        "options": {
          "baseURL": "http://127.0.0.1:8080/v1",
          "apiKey": "local-placeholder"
        },
        "models": {
          "Qwen3.8-Flash-Next": {
            "name": "Qwen3.8-Flash-Next @ MoEspresso",
            "tool_call": true,
            "reasoning": true,
            "temperature": true,
            "interleaved": "reasoning_content",
            "limit": { "context": 131072, "output": 32768 },
            "options": {
              "reasoningEffort": "medium",
              "chat_template_kwargs": {
                "enable_thinking": true,
                "preserve_thinking": true
              }
            }
          }
        }
      }
    },
    "model": "moespresso/Qwen3.8-Flash-Next",
    "small_model": "moespresso/Qwen3.8-Flash-Next"
  }' opencode "$@"
}

moecode
```

Run `moecode` from the project directory you want to work on. Reasoning is
returned in `reasoning_content`, and native tool calls are translated to the
OpenAI-compatible response format. The API key is a local placeholder.
Keep OpenCode's context limit at or below the server's `--max-context`.
See [client setup](docs/clients.md) for persistent configuration, thinking
variants and streaming requests.

### Main serving controls

- `--max-memory-gb GIB` caps the automatic memory budget, including the adaptive
  operating ceiling. It is not a process RSS limit.
- `--max-context N` selects the context limit. The default is 131,072 tokens;
  an explicit limit must fit the package and memory budget.
- `--no-adaptive-memory` keeps automatically selected expert capacity fixed.
- `--cache-routing off` disables Cache-Prior. The default is `prefer-resident`;
  fully resident execution stays unbiased.
- `--no-mtp` disables speculative decoding, which GGUF files use by default
  when automatic sizing fits at least 64 expert slots with it.
- `--thinking off` disables thinking by default; requests can override it.
- `--prompt-cache-gb GIB` bounds retained in-memory conversation state. The
  default is 1 GiB; zero disables memory retention.
- `--no-disk-cache` disables disk reads and writes without deleting saved state.
- `--disk-cache-mode full` also saves completed prompts and generated state.
  The default `prefix` mode writes only prefill anchors within the first 16K tokens.
- `--disk-cache-dir PATH` and `--disk-cache-gb GIB` set disk-cache location and
  size. The default retention budget is 8 GiB.

Run `moespresso serve --help`, `moespresso generate --help` or
`moespresso speed --help` for the complete options.

### Speculative decoding

`serve` and `generate` draft tokens with the prediction block of a GGUF model
and check them in one target pass. Both supported GGUF files carry the block,
so speculative decoding is on by default, at full residency and with a bounded
pool alike; `--no-mtp` turns it off. Native packages have no prediction block
and decode one token at a time; `--mtp` requires the block and fails without
it. The block adds about 1.4 GiB of resident weights plus about 220 MiB of
rollback state. Automatic sizing sets these aside before it chooses the expert
capacity, and when they would leave fewer than 64 expert slots, the smallest
pool that adaptive memory can grow, it sizes the pool again without them and
starts without speculative decoding, logging `mtp=false` with the reason. The
choice is made once at startup, and `--mtp` keeps speculative decoding at any
pool size. Verified rows in a bounded pool follow `--cache-routing` as decode
does. Medians of alternating greedy runs of 256 tokens on prose and C code on
an M3 Max with 128 GB, against plain decode at the same capacity:

| Expert slots | Plain t/s | MTP t/s | Gain |
| ---: | ---: | ---: | ---: |
| 512 | 35.7 | 51.2, 57.2 | 43%, 60% |
| 384 | 30.2, 30.0 | 40.2, 42.1 | 33%, 40% |
| 256 | 30.4, 30.2 | 40.4, 42.6 | 33%, 41% |
| 128 | 29.9 | 39.8, 42.2 | 33%, 41% |
| 64 | 27.4, 28.1 | 35.0, 39.7 | 28%, 41% |

The Q4 file, measured the same way:

| Expert slots | Plain t/s | MTP t/s | Gain |
| ---: | ---: | ---: | ---: |
| 512 | 33.9, 34.6 | 44.7, 50.4 | 32%, 45% |
| 384 | 28.1, 28.2 | 35.8, 39.1 | 27%, 38% |
| 256 | 28.3, 28.6 | 36.5, 39.8 | 29%, 39% |
| 128 | 27.5, 28.5 | 34.9, 39.9 | 27%, 40% |
| 64 | 23.6, 26.3 | 29.8, 36.4 | 26%, 38% |

Accepted drafts commit without sampling, so sampled requests lean toward top
tokens. `--mtp-exact-sampling` keeps the sampling distribution, with lower
acceptance. Speculative rounds draw through a sparse sampler that matches the
reference filters and weights, without seeded token parity with `--no-mtp`.
Verified rows use different kernels from one-token decode, so a greedy
continuation can differ from `--no-mtp` wherever two tokens nearly tie.
Caches from speculative engines keep a separate producer version.

On an M3 Max with 128 GB, ten prompts of code and prose reach 50 to 66 tokens/s
with greedy decode. Against DwarfStar on the same file and prompts, medians of
three runs give a geometric mean of 110%, with no prompt below 106%. Sampling at
temperature 1 and `top_p=0.95` gives 122 to 126% over ten seeds, in both
sampling modes. Code accepts about 90% of drafts, prose about 70%.

## Cache-Prior under a memory limit

A Q4 expert takes 1.82 times the bytes of a Q2 expert, so the same memory holds
about half as many and every missing one costs more to read, and Cache-Prior is
what keeps both files practical when they do not fit. Offline measurements on
this model, with the native package's 2-bit experts and a uniform Q4_K
quantization standing in for the two files, at pools of 223 or 112 experts per
layer, sizes that come from a simulated budget and are larger than a Mac with
32 GB holds, show what MoEspresso's default preference does to the expert bytes
read from the SSD for each generated token and to the KL divergence from the
BF16 model:

| Experts in memory | Original routing | Cache-Prior, default |
| --- | ---: | ---: |
| 2-bit, 223 per layer | 31.8 MiB, KL 0.301 | 5.8 MiB, KL 0.307 |
| Q4_K, 112 per layer | 225 MiB, KL 0.038 | 67 MiB, KL 0.077 |

The 2-bit experts read less than a fifth as much at almost no cost in quality,
while the Q4_K experts read less than a third as much and, although their
divergence doubles, stay four times closer to the BF16 model, which is why Q2
suits a 32 GB Mac, where few experts fit and each read has to stay small, and Q4
a Mac with 64 GB or more, where most of its experts fit and its quality shows.

The effect on speed was measured with the larger file on an M3 Max with 128 GB
whose GPU was limited to 32 GiB. In that setup DwarfStar runs the Q2 file with
its SSD streaming, which keeps 213 experts per layer in memory, and MoEspresso
runs the Q4 file with Cache-Prior and 164 expert slots, or 150 with speculative
decoding:

| Decode, tokens/s, prose and C code | DwarfStar, Q2 | MoEspresso, Q4 |
| --- | ---: | ---: |
| One token at a time | 23.3, 23.0 | 27.3, 27.7 |
| Speculative decoding | 31.1, 34.6 | 34.3, 38.1 |

Each value is the median of three sessions of 256-token greedy answers,
measured after both engines had filled their expert caches. With 64 GiB the
whole Q2 file fits in memory, which is how DwarfStar is meant to run it on such
a Mac, and there it decodes 30 to 40% faster than MoEspresso with Q4, so the
gain shown here belongs to the 32 GiB limit of this setup.

A Mac that really has 32 GB holds fewer experts than this setup and is slower.
An M1 Max with 32 GB gives the planner 23.96 GiB where the simulation gives 31,
which is room for at most 179 slots of Q2 or 98 of Q4, and for 153 or 84 once
speculative decoding has reserved its memory. A server also sizes its first
pool from the memory that is free when it starts, which left a budget of about
12 to 18 GiB when that Mac was measured, so the Q2 pool began at 66 slots and
had grown to 96 by the end of the run. The limit on the M3 Max holds back only
the GPU, so expert rows that were read once stay in the file cache of the
remaining memory and a later miss is served from RAM, while a Mac with 32 GB has
little memory left for that cache and reads them from the SSD again. The M1 Max
is also an older chip. On it Cache-Prior still takes the Q2 file from about 7
tokens per second to 10 or 11.

## Quality

This comparison was run with the native package, the recommended input before
4.1, and uses a frozen set of 48 questions: four from each of two tasks in each
of six public LiveBench categories. The categories are coding, data analysis,
instruction following, language, math and reasoning. Answers are scored with the
official task scorers. This is a custom comparison, not the official LiveBench
leaderboard.

| Model and effort | Macro score |
| --- | ---: |
| Hosted Qwen3.8 Flash, xhigh | 90.7% |
| GPT-6 Sol, medium | 89.2% |
| Claude Opus 5.5, low | 87.6% |
| GPT-6 Luna, xhigh | 81.4% |
| Claude Opus 4.8, xhigh | 80.3% |
| MoEspresso, Cache-Prior 2/2, 223 resident slots, medium | 80.2% |
| MoEspresso, fully resident, unbiased routing, medium | 79.4% |

Both native configurations use the same IQ_K package, greedy generation and
medium thinking. All 48 answers in each configuration stopped naturally,
without reaching the output cap. Hosted scores are retained from the earlier
same-question comparison through OpenRouter; hosted Qwen used fixed sampling
controls, while GPT and Claude used their provider defaults.

The 2/2 score is lower than the earlier release's 84.3%. On this small panel,
the change is not considered a material quality regression: 2/2 remains above
fully resident, unbiased execution, which is the target reference.

## How the model runs on 32 GB

Qwen3.8-Flash-Next activates ten of its 512 routed experts in each MoE layer.
MoEspresso keeps dense weights, routers, norms, shared experts, attention state
and a bounded set of routed experts in unified memory. Missing expert rows are
loaded from SSD into per-layer pools as routing selects them.

The startup planner reserves memory for the context, resident tensors,
workspaces, conversation caches and safety headroom, then assigns the remaining
budget to expert slots. During serving, adaptive memory can grow the pools
beyond their starting size during healthy serving or idle periods, or release
slots under memory pressure and sustained active VM churn. Prepared slots are
populated on demand and validated through successful inference. Resizing does
not invalidate conversation caches.
See [adaptive memory](docs/adaptive_memory.md) for the policy and its limits.

### Cache-Prior routing

Bounded serving uses a policy inspired by
[Cache-Prior](https://arxiv.org/html/2412.00099v2). During single-token decode,
resident experts receive a factor-two ranking preference while the two
strongest routes from the model's original selection remain protected.
Contribution weights come from the original router probabilities, normalized
over the selected experts.

Prefill is never biased, and layers 0 and 1 retain original routing during
decode. Every expert remains available on SSD, so a sufficiently strong
nonresident route still loads and runs. Fully resident execution stays unbiased.

The policy can change the selected experts and the model's output, so the 2/2
configuration has its own quality measurement. Read
[Cache-Prior routing](docs/cache_prior.md) for the algorithm and eviction policy.

### PLE and KVarN

The model's 51B-parameter PLE memory remains in its original BF16 form. Its
102.40 GB payload stays on SSD, and the runtime reads selected rows rather than
loading the complete table into unified memory.

Attention uses a KVarN K4/V4 cache with an exact BF16 sink and recent suffix.
Conversation state also includes Gated DeltaNet recurrence and PLE history.
All components advance to the same committed token frontier and are restored
together for prefix reuse.

## Prefix reuse and disk cache

The memory cache reuses the longest compatible exact token prefix, including
consumed generated tokens and short conversations. Both cache tiers are enabled
by default. Disk caching saves shallow prefill prefixes within the first 16K
tokens, allowing common harness instructions and tools to be reused after a
restart without saving a growing snapshot at every turn.

Use `--disk-cache-mode full` for deeper conversation persistence, including
short prompts and generated state. It adds blocking writes before the first
token and after generation. In default `prefix` mode, a restart or RAM-cache
eviction requires reprocessing the conversation after its saved prefix. This
also applies when a conversation snapshot exceeds `--prompt-cache-gb`.
Neither disk mode limits conversation length.

The default disk store is below `~/.cache/moespresso/v4/disk_kv`, or under
`XDG_CACHE_HOME` when set. Its 8 GiB retention budget is shared across managed
cache roots. Invalid or incompatible checkpoints fall back to another valid
prefix or ordinary prefill.

For uncached speed measurements, start the server with both tiers disabled by
adding `--no-disk-cache --prompt-cache-gb 0` to `moespresso serve`.

See [disk checkpoints](docs/disk_checkpoints.md) for storage, retention and
recovery behavior.

## The package contract

A native MoEspresso package records the architecture, tensor formats, byte
layouts, tokenizer assets and chat template required by the runtime. Routed layers
store expert bundles in safetensors shards; each expert row contains its gate,
up and down projection payloads in the layout consumed by the Metal kernels.

For GGUF, the runtime reads the model metadata, tensor inventory, tokenizer and
chat template directly from the file. It validates shapes, storage ranges and
parameter conventions before execution.

Loading validates declared structure and file sizes without hashing complete
weight payloads; download models from a trusted source. This repository loads
native packages and the supported GGUF artifact and does not include package
construction tools.

## Build from source

Source builds require Rust 1.99 or newer and Apple's developer command-line
tools and SDK. `Cargo.toml` declares that minimum, so an older toolchain stops
with a version message before compiling:

```sh
cargo build --locked --release
```

The executable is `target/release/moespresso`. It can run outside the source
checkout with an explicit package path.

## Correctness and documentation

Changes to quantized math, attention, routing, package loading and cache state
are checked against reference logits and generated-answer tests. Cache tests
exercise conversation continuation through resizing, interleaving, disk restore
and interrupted requests. Performance changes use matched artifacts and explicit
A/B conditions.

- [Validation](docs/testing.md): regular tests, real-package checks, quality
  gates and OpenCode acceptance.
- [Client setup](docs/clients.md): request options, tool calls, streaming and
  cache reporting.
- [Adaptive memory](docs/adaptive_memory.md): admission, expert pools and
  pressure response.
- [Cache-Prior routing](docs/cache_prior.md): resident preference and eviction.
- [Disk checkpoints](docs/disk_checkpoints.md): conversation persistence and
  recovery.
- [Speed measurement](docs/speed_comparison.md): timing and comparison rules.
- [Contributor guide](AGENTS.md) and [distribution](docs/distribution.md):
  development and packaging.

## Acknowledgements

MoEspresso builds on a large body of open work:

- The [Qwen team](https://huggingface.co/Qwen) trained and released the model.
- [Iwan Kawrakow](https://github.com/ikawrakow) designed the IQ_K formats and
  published their reference implementation in
  [ik_llama.cpp](https://github.com/ikawrakow/ik_llama.cpp).
- The [MoEspresso M1 fork](https://github.com/ashe-wb/moespressoV3-m1-fork)
  contributed improvements to routing, kernels and expert loading.
- [Asher Feldman](https://github.com/asher)'s
  [mlx-kquant](https://github.com/asher/mlx-kquant), Apple's
  [MLX](https://github.com/ml-explore/mlx) and
  [MLX LM](https://github.com/ml-explore/mlx-lm),
  [mlx-serve](https://github.com/ddalcu/mlx-serve) and
  [DwarfStar](https://github.com/antirez/ds4) provided implementations adapted for
  the native runtime.
- [Georgi Gerganov](https://github.com/ggerganov),
  [ggml](https://github.com/ggml-org/ggml) and
  [llama.cpp](https://github.com/ggml-org/llama.cpp) established the
  block-quantization ecosystem and important reference implementations.
- The [KVarN authors](https://github.com/huawei-csl/KVarN) developed the cache
  codec adapted for native Rust and Metal execution.

## License

MoEspresso is dual-licensed under [Apache 2.0](LICENSE-APACHE-2.0) or
[MIT](LICENSE-MIT), at your option. Third-party code notices are in
[THIRD-PARTY-NOTICES](THIRD-PARTY-NOTICES).
