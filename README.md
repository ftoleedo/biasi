# Biasi-ROCm — llama.cpp with custom HIP kernels for AMD Strix Halo (gfx1151)

Prebuilt binaries (see **Releases**) of **Biasi-ROCm**, a llama.cpp fork tuned for the Radeon 8060S iGPU in the Ryzen AI Max+ 395 ("Strix Halo", gfx1151). Binaries only, no source.

It runs the usual `llama-server` / `llama-bench` / `llama-perplexity`. The prefill and decode paths of the models below use custom kernels: MoE experts on WMMA, sparse attention (QSA), Gated DeltaNet, hyper-connections, fused norms, and an MTP speculative decoding path.

### Qwen4-35B-A3B (new in release 20261205, build `2a553ef88`)

Qwen4-35B-A3B uses the same architecture code as Qwen3.8-Flash-Next (`qwen4exp`): Gated DeltaNet, sparse attention
(QSA, 2,048 positions picked per query by an indexer), hyper-connections, 256 experts with 8 active per token, and an
n-gram embedding table read a few rows per token. It runs on our HIP kernels.

What we checked, with the files listed in step 1. Ryzen AI Max+ 395, Radeon 8060S, 128 GB, AC power, performance
profile, 2026-12-05:

| Check | Result |
|---|---|
| Output vs upstream llama.cpp (its CPU build, same files, wikitext-2 test, 8 × 512 tokens) | mean KLD 0.0222, same top token 93.97 %, PPL 7.057 vs upstream's 7.057 |
| Upstream vs itself, only the attention kernel changed (`-fa off`), same text | mean KLD 0.0158, same top token 95.29 % |
| Output vs upstream at 16K context (one 16,384-token chunk, sparse attention active) | mean KLD 0.0180, same top token 94.98 % |
| Prompt reading, `llama-bench` pp2048 / pp4096 (mean ± deviation of 2 runs) | 2,301 ± 223 / 2,246 ± 212 tok/s |
| Writing, `llama-bench` tg64 | 42.3 tok/s |
| Same with 16K tokens already in the cache (pp4096 / tg64 at depth 16384) | 1,959 ± 167 / 39.6 tok/s |
| Writing in the server, one conversation, temperature 0, prose / code: no draft | 45 / 46 tok/s |
| Same with the MTP head (`--spec-draft-n-max 2`) | 62–64 / 60–63 tok/s, draft acceptance 50–58 % |
| Qwen3.8-Flash-Next and Qwen3.6-35B-A3B with this build | every graph node gives the same bits as build `0f85dd90d` (release 20261013) in our node-by-node check (greedy decode and 4-token batches); Flash-Next speed 0.97× (pp4096) and 1.00× (tg64) of 20261013 |

The second row is this model's noise floor. The sparse attention and the expert router both make discrete picks; when a
rounding difference flips one pick, the rest of the computation changes, so upstream against itself, with only the order
of the attention sums changed, already differs that much. Where our build differs from upstream, traced node by node with
both on the CPU (no GPU code): the first layers match, then the attention of layer 3 differs by about 1e-5. Our ggml is
version 0.22.0 and upstream's is 1.1.1, and their CPU kernels round a little differently (the flash-attention kernel, and
with flash attention off, the Q·K product). On the CPU alone that gives KLD 0.0195 to 0.0213 against upstream; on the GPU
we measured 0.0207 to 0.0222, the same range, so the GPU kernels and the Q8_0 weights of the current upload do not add to
it. Perplexity matches upstream's (7.057 vs 7.057; the floor run gives 7.122).

`llama-bench` settings: `-ngl 999 -fa 1 -ub 2048 -b 4096 -ot per_layer_token_embd=CPU -r 2`, no draft head. Server:
the command in step 2, one request at a time.

**1. Download the model** from [ggml-org/Qwen4-35B-A3B-GGUF](https://huggingface.co/ggml-org/Qwen4-35B-A3B-GGUF) at the
revision we tested. ggml-org replaced its first upload on 2026-12-04 (our first tests used that single-file upload,
with the n-gram table at Q8_0) and the repo is still changing, so pin the revision:

```bash
hf download ggml-org/Qwen4-35B-A3B-GGUF --revision d41263c4956a3c8eaec6b6f3b7139b0f82fb7f2e \
  Qwen4-35B-A3B-Q8_0-00001-of-00003.gguf Qwen4-35B-A3B-Q8_0-00002-of-00003.gguf Qwen4-35B-A3B-Q8_0-00003-of-00003.gguf \
  mtp-Qwen4-35B-A3B-Q8_0.gguf mmproj-Qwen4-35B-A3B-Q8_0.gguf --local-dir ~/models/Qwen4-35B-A3B-GGUF
```

| File | Size (bytes) | SHA-256 |
|---|---:|---|
| `Qwen4-35B-A3B-Q8_0-00001-of-00003.gguf` | 10,948,032 | `b03df4acf9c15005f646f0fe5800e08f6612d8e91542037c5efec740752afe97` |
| `Qwen4-35B-A3B-Q8_0-00002-of-00003.gguf` | 42,619,392,576 | `3c4409015f3c39342f41797094ba5d0789c4001c8cf5ad0162292f9737146ff7` |
| `Qwen4-35B-A3B-Q8_0-00003-of-00003.gguf` | 6,373,625,248 | `1711040e2f336c3772a028c25efd184327278ee07461ae4f2e913da883f15a8d` |
| `mtp-Qwen4-35B-A3B-Q8_0.gguf` (optional MTP draft head) | 2,006,806,176 | `665a2bdff3350c3fece326cb27c93d181ef1a24eeaf7490cc07b9127714ab0e4` |
| `mmproj-Qwen4-35B-A3B-Q8_0.gguf` (vision encoder, only for images) | 614,194,208 | `a9a7a9f782a7865bf7df063814d0c7914d4c726979c397f9bcad7bd8a79cc491` |

**2. Start the server** (OpenAI-compatible). This is how we run it daily: three conversations sharing a 262,144-token
cache, MTP drafting 2 tokens, images on:

```bash
./biasi-server.sh -m ~/models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-Q8_0-00001-of-00003.gguf \
  -md ~/models/Qwen4-35B-A3B-GGUF/mtp-Qwen4-35B-A3B-Q8_0.gguf --spec-type draft-mtp --spec-draft-n-max 2 -ngld 99 \
  --mmproj ~/models/Qwen4-35B-A3B-GGUF/mmproj-Qwen4-35B-A3B-Q8_0.gguf \
  -ngl 999 -fa on -c 262144 --parallel 3 --kv-unified --ctx-checkpoints 8 -cram 6144 -b 4096 -ub 2048 -t 4 \
  --jinja --chat-template-file examples/qwen4-35b.jinja \
  --override-tensor per_layer_token_embd=CPU --host 127.0.0.1 --port 8080
```

- `--override-tensor per_layer_token_embd=CPU` keeps the n-gram table (11.5 GB, IQ4_NL) in system memory, read from
  the file mapping. The other ~37.5 GB go to the GPU.
- `-md … --spec-type draft-mtp --spec-draft-n-max 2 -ngld 99` turns on the MTP head. 2 was faster than 3 for us: the
  third drafted token was rarely accepted. Drop these four options to run without it.
- Memory: this command took 50.2 GiB of GPU memory. The model accepts up to 1,048,576 tokens (`-c 1048576`); that took
  84.5 GiB, which leaves little room on a 128 GB machine. Both measured with the first upload's files (BF16 vision
  encoder and hyper-connection weights), which are a little larger on the GPU than the current ones.
- `--mmproj …` is only needed for images. Send them as OpenAI `image_url` parts (we tested a `data:` URI). For grounding
  tasks (boxes, points), llama.cpp warns that Qwen-VL encoders need at least 1024 image tokens: add
  `--image-min-tokens 1024`.
- `--chat-template-file examples/qwen4-35b.jinja` is the GGUF's own template with one change: it accepts the
  `reasoning_effort` values OpenAI-style clients send (`medium` becomes `high`, `minimal` becomes `low`, `max` becomes
  `xhigh`). The original accepts only `xhigh`, `high`, `low` and `off` and fails the request (HTTP 500) for the rest.

**3. Thinking.** The model thinks by default (effort `high`). Set it per request with `reasoning_effort`: `"xhigh"`,
`"high"`, `"low"` or `"off"` (`"none"` also turns it off). The reasoning comes back in `reasoning_content`, the answer in
`content`. We compared the server's prompt token IDs with Qwen's reference encoder on 23 test conversations (multi-turn,
reasoning, tool results, a user typing a literal `<think>`): all 23 match. The server uses the sampling stored in the GGUF (temperature 1.0, top_p 0.95, top_k 20) unless the request
sets its own.

```bash
curl -s http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' -d '{
  "messages": [{"role": "user", "content": "What is 17*23?"}], "reasoning_effort": "off"}'
```

**4. Tool calls.** Pass OpenAI-style `tools`. Calls come back in `tool_calls` with `finish_reason: "tool_calls"`.

**5. Router.** `examples/models.ini` has a `[qwen4]` section with the settings above; edit its paths. To start with
Qwen4 instead of Flash-Next, move `load-on-startup = true` from `[next]` to `[qwen4]` and pass `--models-default qwen4`.
A request's `model` field switches between sections.

### Latest numbers (2026-10-12, build `0f85dd90d`, release 20261013)

These come from the build we run in production, published as release `biasi-rocm-gfx1151-20261013`. ASUS ProArt PX13 (Ryzen AI Max+ 395, Radeon 8060S, 128 GB), AC power, performance profile, server warm.

**Several conversations at once** (Qwen3.8-Flash-Next UD-IQ4_XS, 8 slots, MTP; distinct ~3.5–4.5K-token prompts, 300
tokens written each, all conversations start together; every engine measured in the same session, one at a time):

| Engine | Writing, 1 conv. | 3 at once | 8 at once | Reading prompts, 1 conv. | Reading, 8 at once |
|---|---:|---:|---:|---:|---:|
| **Biasi-ROCm** | **52.5** | **76.5** | **105.2** | 1,307 | 1,114 |
| gufo v0.11.0 (UD-Q4_K_XL) | 31.8 | 70.6 | 103.7 | 1,328 | 989 |
| halogen 0.16.4 | 36.7 | 53.6 | 82.5 | 1,358 | 1,356 |
| strata v0.1.43 | 49.2 | 70.7 | 75.7 | 1,088 | 838 |
| llama.cpp ROCm (upstream) | 20.4 | 35.3 | 41.3 | 384 | 274 |

Writing = tokens/s summed over all conversations, counted in real time while all of them are writing. Reading = prompt
tokens ÷ time until the last conversation gets its first token (queueing included). halogen reads prompts one after
another and turns MTP off with more than one request.

**One long prompt, Flash-Next:**

| Test | tok/s |
|---|---:|
| Server, one ~34K-token prompt (MTP on) | 1,528 |
| Server, 19K-token prompt (production check) | 1,420–1,500 |
| `llama-bench` pp4096 / pp16384 (no draft head) | 1,676 / 1,590 |
| Writing, short prompt, MTP draft 3 | 61–63 |

**What changed since the 20261009 release** (prompt reading, Flash-Next): scheduler no longer rebuilt on every request
(2.5–3× on a 4K prompt with 8 slots), QSA top-k on unaligned batches, hyper-connection down-projection, MoE tiles,
Gated DeltaNet "Y" form, prompt-table prefetch, and a fix for re-sent requests (they now wait for the slot that already
holds the conversation instead of re-reading it). Prompt reading with one conversation went from 963 to 1,307 tok/s
on the ruler above; writing speed is unchanged. The Gated DeltaNet change alters long outputs slightly (paired
perplexity on wikitext not significantly different, KL 1.06× of the previous path; `GGML_HIP_GDN_FORM=wy` restores the
old path).

We publish the same-session, real-use ruler on purpose: measured "headline style" (repetitive text, each request's own
speed summed, prompts read before timing starts), the same build shows 79 tok/s with one conversation and 223 with
eight.

### Release 20261009 (build `4b950e621`)

| Model | Prefill (tok/s) | Decode | Decode with MTP |
|---|---:|---:|---:|
| Qwen3.8-Flash-Next (unsloth UD-IQ4_XS), ~8.5K prompt | 1602 | 29.7 | 50.5 |
| Qwen3.6-35B-A3B (unsloth UD-Q4_K_XL), ~7.6K prompt | 2884 | 63.5 | 93.6 |
| gpt-oss-120b (MXFP4), ~7.4K prompt | 1392 | 51.2 | n/a |

These were measured on an ASUS ProArt PX13 (128 GB) on AC power, performance profile, 2026-10-09. The Flash-Next row is the best of 5 sessions; session-to-session spread was ~10% for prefill. The full comparison against llama.cpp upstream and halogen is in the release notes.

## Requirements

- **GPU**: AMD gfx1151 (Ryzen AI Max / Max+ 395 / 390 / 385). The binaries are built for gfx1151 only.
- **ROCm 10.0.0 runtime libraries for gfx1151** (TheRock build). Point `ROCM_LIB` at its `lib` directory; the default is `~/rocm-10.0.0/lib`.
- **Linux with glibc ≥ 2.43, libstdc++ with GLIBCXX_3.4.32, and OpenSSL 4** (`libssl.so.4`, `libcrypto.so.4`; release 20261013 used OpenSSL 3). Built on CachyOS; a current Arch-based distro works.
- **Enough GPU-visible memory for the model.** For the 87 GiB Flash-Next on a 128 GB machine we boot with `amdgpu.gttsize=126976 ttm.pages_limit=32505856 ttm.page_pool_size=32505856`. Qwen4-35B-A3B Q8_0 puts ~37.5 GB on the GPU and reads its 11.5 GB n-gram table from the file.

## Usage

```bash
# download biasi-rocm-gfx1151-20261205.tar.gz from Releases (check it against SHA256SUMS), then:
tar xf biasi-rocm-gfx1151-20261205.tar.gz && cd biasi-rocm-gfx1151-20261205
./biasi-server.sh --version

# one model, OpenAI-compatible server
./biasi-server.sh -m /path/to/model.gguf -ngl 999 -fa on -c 65536 --jinja --host 127.0.0.1 --port 8080

# Qwen3.8-Flash-Next + MTP speculative decoding (as we run it daily)
./biasi-server.sh -m /path/to/Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00003.gguf \
  -md /path/to/mtp-Qwen3.8-Flash-Next-Q8_0.gguf --spec-type draft-mtp --spec-draft-n-max 3 -ngld 99 \
  -ngl 999 -fa on -c 262144 -b 8192 -ub 4096 --parallel 3 --kv-unified -bs --jinja \
  --override-tensor per_layer_token_embd=CPU --host 127.0.0.1 --port 8080

# router: several models, one loaded at a time (edit the paths in examples/models.ini first)
./biasi-server.sh --models-preset examples/models.ini --models-max 1 --models-default next --host 127.0.0.1 --port 8080

./biasi-bench.sh -m /path/to/model.gguf -p 4096 -n 128 -fa on -ngl 999
```

The `biasi-*.sh` wrappers set the library path and the defaults we run in production: `GGML_CUDA_BLOCKING_SYNC=1`, `LLAMA_HEAD_2STAGE=256` and `LLAMA_RS_REPLAY=1`. Override any of them in the environment.

## Switches

Each of these environment variables turns off one optimization:

| Variable | Effect |
|---|---|
| `GGML_CUDA_FA_GATHER_WMMA9=0` | sparse-attention (QSA) WMMA kernel off; uses the scalar kernel |
| `GGML_CUDA_HC_RES16=0` | f32 hyper-connection residual instead of f16 |
| `GGML_CUDA_CONV_QKN_RAW=1` | GDN conv writes the raw q/k channels again |
| `LLAMA_HEAD_2STAGE=0` | full LM head every token |
| `GGML_HIP_GDN_FORM=wy` | previous Gated DeltaNet prefill path (outputs identical to release 20261009 for that part) |
| `GGML_CUDA_MOE_DN_BM=64` | previous MoE down-projection tiles |
| `GGML_CUDA_TOPK_QSA_TAIL=0` | QSA top-k without the padded-batch fix |
| `LLAMA_SRV_WAIT_SLOT_MIN=0` | a re-sent request no longer waits for the slot that holds its conversation |

## Files

| Path | Contents |
|---|---|
| `bin/` | `llama-server`, `llama-bench`, `llama-perplexity` and their libraries (RUNPATH `$ORIGIN`) |
| `biasi-server.sh`, `biasi-bench.sh`, `biasi-perplexity.sh` | the wrappers above |
| `examples/models.ini` | the router preset we use (Flash-Next + Qwen3.6-35B + Qwen4-35B-A3B) |
| `examples/qwen4-35b.jinja` | Qwen4's chat template with the `reasoning_effort` map (see the Qwen4 section) |
| `BUILD.txt` | build details |
| `LICENSE` | llama.cpp (MIT) |
| `THIRD-PARTY-NOTICES` | notices for code derived from gufo and headbouyJB/inkling2-gufo (MIT) and for the Qwen4 template (Apache-2.0) |

## License and disclaimer

Biasi-ROCm is a derivative of [llama.cpp](https://github.com/ggml-org/llama.cpp), MIT License (see `LICENSE`). Some kernels derive from MIT-licensed code by the gufo contributors and headbouyJB (see `THIRD-PARTY-NOTICES`). Binaries are provided as-is, without warranty. This is not affiliated with AMD, Alibaba/Qwen, ggml.ai, halogen, gufo or strata. ROCm is not included.
