<h1 align="center">Biasi-ROCm</h1>

<p align="center"><b>Qwen4-35B in Q8_0 on a Strix Halo laptop, fast.</b><br>
Prebuilt llama.cpp with custom GPU kernels for the AMD Ryzen AI Max (gfx1151).</p>

<p align="center">
<a href="https://github.com/ftoleedo/biasi/releases/latest"><img alt="Latest release" src="https://img.shields.io/github/v/release/ftoleedo/biasi?label=release&color=257de0"></a>
<img alt="GPU: gfx1151" src="https://img.shields.io/badge/GPU-gfx1151-257de0">
<img alt="ROCm 10.2" src="https://img.shields.io/badge/ROCm-10.2-257de0">
<img alt="Linux x86_64" src="https://img.shields.io/badge/Linux-x86__64-257de0">
</p>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/numbers-dark.svg">
  <img alt="2,694 tokens/s reading a 12,000-token prompt; 75 tokens/s writing in one conversation; 105 tokens/s writing in three conversations added up; 296 ms to the first token of a 437-token prompt" src="assets/numbers-light.svg" width="100%">
</picture>

<p align="center"><sub>Qwen4-35B-A3B Q8_0 with the official draft head, on an ASUS ProArt PX13 (Ryzen AI Max+ 395, 128 GB). How we measured is <a href="#performance">below</a>.</sub></p>

## Install

```bash
curl -fsSLO https://github.com/ftoleedo/biasi/releases/latest/download/install.sh
bash install.sh --model      # leave out --model if you already have the files
~/.local/bin/biasi-qwen4
```

Then open **http://127.0.0.1:8080**, or point any OpenAI-compatible client at `http://127.0.0.1:8080/v1`.

The installer needs no root. It checks your machine, installs in `~/.local/share/biasi`, gets the ROCm libraries from AMD (a 2.2 GB
download, 0.6 GB installed), and confirms that the GPU answers. `--model` also downloads Qwen4-35B-A3B Q8_0 from
[ggml-org](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF) (52 GB) and checks every file.
`bash install.sh --check` only checks the machine, and `bash install.sh --uninstall` removes everything except the models.

<details>
<summary><b>Install by hand</b></summary>

1. Download `biasi-rocm-gfx1151-20261208.tar.gz` and `SHA256SUMS` from the [latest release](https://github.com/ftoleedo/biasi/releases/latest).
   Run `sha256sum -c SHA256SUMS --ignore-missing`, then `tar xf biasi-rocm-gfx1151-20261208.tar.gz`.
2. Get the ROCm 10.2.0 runtime for gfx1151 from
   [AMD](https://stable.repo.amd.com/rocm/core/tarball/therock-dist-linux-gfx1151-10.2.0.tar.gz), extract it, and set `ROCM_LIB` to its `lib` folder.
3. Download the model at the revision we tested:

   ```bash
   hf download ggml-org/Qwen4-35B-A3B-GGUF --revision a13293c9b6e09d4a3d767b3f5cad8e0b8491eb11 --include '*Q8_0*' --local-dir ~/models/Qwen4-35B-A3B-GGUF
   ```
4. Run `./biasi-qwen4.sh ~/models/Qwen4-35B-A3B-GGUF`.
</details>

### What you need

| | |
|---|---|
| **GPU** | Ryzen AI Max / Strix Halo (gfx1151). The binaries do not run on other GPUs. |
| **Memory** | The server takes about 57 GB with the full 262,144-token cache. A smaller cache takes less: `biasi-qwen4 -c 65536`. |
| **System** | Linux with glibc 2.43 or newer. We measured on CachyOS. On Ubuntu 26.04 we tested the installation and that the GPU answers, not the speed. |

**GPU memory.** Linux lets the GPU use only part of the RAM by default. If the installer warns about it, add these kernel options and reboot (values
for a 128 GB machine, the ones we use): `amdgpu.gttsize=126976 ttm.pages_limit=32505856 ttm.page_pool_size=32505856`.

## Performance

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/speed-dark.svg">
  <img alt="Bar chart of the table below: this release against the release of 2026-12-05" src="assets/speed-light.svg" width="100%">
</picture>

| | Release 2026-12-05 | This release | |
|---|---:|---:|---:|
| Reading a 12,000-token prompt, tok/s | 1,902 <sub>(1,829–2,027)</sub> | **2,694** <sub>(2,586–2,815)</sub> | 1.42× |
| Reading a 44,000-token prompt, tok/s | 1,835 <sub>(1,720–1,944)</sub> | **2,554** <sub>(2,468–2,671)</sub> | 1.39× |
| Reading 4,096 tokens on top of 131,072, tok/s † | 1,321 | **2,581** | 1.95× |
| Writing, one conversation, temperature 0, tok/s | 67.7 <sub>(64.8–70.6)</sub> | **74.8** <sub>(74.4–75.1)</sub> | 1.10× |
| Writing, one conversation, sampled, with tools and follow-ups, tok/s | 58.7 <sub>(55.7–61.7)</sub> | **64.0** <sub>(63.3–64.8)</sub> | 1.09× |
| Writing, three conversations added up, tok/s | 62.4 <sub>(61.6–63.2)</sub> | **105.2** <sub>(99.3–111.1)</sub> | 1.69× |
| First token, 76-token prompt | 226 ms <sub>(215–236)</sub> | **182 ms** <sub>(158–205)</sub> | 1.24× |
| First token, 437-token prompt | 510 ms <sub>(486–535)</sub> | **296 ms** <sub>(283–308)</sub> | 1.73× |
| First token, 3,536-token prompt | 1,812 ms <sub>(1,729–1,896)</sub> | **1,296 ms** <sub>(1,252–1,340)</sub> | 1.40× |

Average of all runs, with the lowest and highest in parentheses. † `llama-bench`, one series of 2 repetitions without the draft head; the other rows are the server.

**How we measured.** Both releases ran in the same session on 2026-12-08, in the order old, new, new, old, plugged in and on the performance profile.
The new one was installed with `install.sh` and started with `biasi-qwen4`; the old one ran the command from its own README. The model files are the same
public ones, except the draft head: the new release uses the one Qwen updated on 2026-12-07. Runs of the same release varied by up to 13 %, and by more in the
shortest first-token test, so read small differences with care. Writing at temperature 0 is the total of 8 prompts (code, math, lists, translation, a story, shell, a question about a
6,000-token document, reasoning), 2,639 tokens. Draft acceptance was 75 % (66 % before).

**Without the draft head** (`llama-bench`, this release):

| | empty | after 16,384 tokens | after 131,072 tokens |
|---|---:|---:|---:|
| Reading 4,096 tokens, tok/s | 3,229 | 3,098 | 2,581 |
| Writing 64 tokens, tok/s | 46.2 | 44.4 | 42.7 |

<details>
<summary><b>The llama-bench command</b></summary>

```bash
LLAMA_QSA_POOL_F16=1 GGML_CUDA_BF16_CHUNK_MAX=95 GGML_CUDA_PP_MIN_N=64 GGML_CUDA_MOE_WMMA_MIN=64 \
  biasi-bench -m Qwen4-35B-A3B-Q8_0-00001-of-00003.gguf -ngl 999 -fa 1 -b 4096 -ub 4096 \
  -ot per_layer_token_embd=CPU -t 4 -p 4096 -n 64 -d 0,16384,131072 -r 2
```
</details>

**Qwen3.8-Flash-Next** (unsloth UD-IQ4_XS, `llama-bench`, no draft head): reading 1,429 tok/s, writing 32.0 tok/s. The previous release gave
1,440 and 31.3 in the same session. Older numbers, including the October comparison with other engines, are in [HISTORY.md](HISTORY.md).

## Quality

The speed does not come from a smaller model: the weights are ggml-org's Q8_0 files, unchanged. We compare the output with the original llama.cpp running on the CPU, with the same files and text (wikitext-2).

| | KL divergence | Same most likely token | Perplexity, ours / original |
|---|---:|---:|---:|
| 8 chunks of 512 tokens | 0.0219 | 93.9 % | 7.034 / 7.044 |
| One 16,384-token chunk | 0.0178 | 95.5 % | 3.933 / 3.930 |
| *Original against itself, with another attention kernel, 8 × 512* | *0.0158* | *95.3 %* | |

The last row is the noise floor of this model: its sparse attention and its expert router make yes-or-no choices, so a rounding difference already changes the output that much.

## What changed since 2026-12-05

- **Fixed: sampling with Qwen4.** With temperature above 0, the previous release could leave out tokens it should have considered: 6 % of the 20 most likely ones
  were missing, worth 0.6 % of the probability on average and up to 18 %. Now 0.23 % are missing, worth 0.001 %. **If you use Qwen4 on the previous release, please update**, or set `LLAMA_HEAD_2STAGE=0` there.
- **Fixed: two images of the same size in one message** were joined as if they were video frames, and the model saw a mixture.
- **Faster reading**, most of all in long conversations, and a faster first token on prompts of a few hundred tokens.
- **Faster writing** with several conversations at once, after an image, and in tool calls.
- **An installer**, and `biasi-qwen4`, which starts the server with the settings we measured.

## Using it

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": "What is 17*23?"}], "reasoning_effort": "off"}'
```

- **Thinking** is on by default. Set `reasoning_effort` per request: `xhigh`, `high`, `low` or `off`. `medium` counts as `high`. The reasoning comes back in `reasoning_content`.
- **Tools**: send OpenAI-style `tools`; calls come back in `tool_calls`.
- **Images**: send them as `image_url` parts.
- **Options**: anything after the model folder goes to `llama-server`, for example `biasi-qwen4 ~/models/Qwen4-35B-A3B-GGUF --port 9000 --parallel 1`.
- **Repeatable text**: at temperature 0, sending the same request again can give a different text, because the first token is computed in a faster way. `LLAMA_CKPT_TAIL_BACK=0 biasi-qwen4` turns that off.
- **Other models**: `biasi-server -m model.gguf -ngl 999 -fa on -c 65536 --jinja` runs any GGUF that llama.cpp supports. `examples/models.ini` is a preset for switching between models.

## About this repository

It has binaries only, no source code. Each release has the package, the installer and `SHA256SUMS`.

Biasi-ROCm derives from [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT, see [LICENSE](LICENSE)). Some kernels derive from MIT-licensed code by the
[gufo](https://github.com/gufo-org/gufo) contributors and headbouyJB; the package includes their notices in `THIRD-PARTY-NOTICES`. Provided as is, without warranty.
Not affiliated with AMD, Alibaba/Qwen, ggml.ai, halogen, gufo or strata.
