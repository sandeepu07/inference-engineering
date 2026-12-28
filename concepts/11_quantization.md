# Quantization: fewer bytes per weight, and what that buys

Rounding the weights of Llama 3.1 8B to 4 bits can make a decode step up to 3.7 times faster with one chat, but at most 1.2 times faster with 128. With 128 chats, halving the KV cache saves more than cutting the weights to a quarter. A prefill gets no faster when only the weights shrink.

Our view:

- **Find what limits the step before you choose a format.** 4-bit weights help a few chats, an FP8 KV cache helps many chats, and 8-bit arithmetic helps prefill.
- **The group that shares a scale matters as much as the bit count.** One large weight sets the rounding step for every weight in its group.
- **For chats with fresh 2,000-token prompts, FP8 weights plus an FP8 KV cache cost the least** in our calculation, less than 4-bit weights with the same cache.
- **Test each change on your own task, one slice at a time.** An average can stay flat while one kind of question breaks.

We calculated the speeds, capacities and costs below with the model and GPU from [Foundations](00_foundations.md#1-the-reference-setup). The answer-quality results come from published studies, linked where we use them.

---

## 1. What can be stored in fewer bits

**Quantization** stores a number in a smaller format than the one the model was trained in. Three kinds of number move between VRAM and the chip, and each can be quantized separately.

```mermaid
flowchart LR
  subgraph S["What is stored or moved"]
    W["Weights<br/>16 GB, read once per step"]
    K["KV cache<br/>295 MB per chat,<br/>read on every step"]
    A["Activations<br/>8 KB per token<br/>between layers"]
  end
  W -->|"4 or 8 bits"| D["Fewer bytes per decode step<br/>and a larger KV pool"]
  K -->|"8 bits"| D
  K -->|"8 bits"| F["Twice the tokens<br/>in the same pool"]
  A -->|"8 bits, with 8-bit weights"| M["Faster arithmetic:<br/>1,979 instead of 989 TFLOPS"]
  D --> R1["Decode speeds up"]
  M --> R2["Prefill speeds up"]
```

Look at the two results on the right. Only the activation route reaches prefill.

**W4A16** means 4-bit weights with 16-bit activations. **W8A8** means 8 bits for both, in INT8 or FP8. The KV cache format is a separate setting. [Number formats](10_number_formats.md) explains how each format spends its bits.

---

## 2. Scale, round, restore

A 4-bit integer holds a whole number from −7 to 7 in the symmetric scheme we use here. A weight such as 0.21 has to be mapped onto that range. The **scale** is the size of one step:

```math
s=\frac{\max|w|}{2^{b-1}-1}\qquad q=\mathrm{round}\left(\frac{w}{s}\right)\qquad \hat w=q\,s
```

The checkpoint stores the whole number $`q`$ and the scale $`s`$. The GPU works with $`\hat w`$, the **restored** weight. Any weight smaller than half a step rounds to 0.

Take 16 weights, 15 of them between −0.24 and 0.35, and one **outlier** of 1.96. With one scale for all of them, the step is 1.96 / 7 = 0.28:

- 0.21 / 0.28 = 0.75, which rounds to 1 and is restored as 0.28.
- −0.12 / 0.28 = −0.43, which rounds to 0. The weight no longer has any effect.
- 1.96 / 0.28 = 7, restored exactly.

The largest weight is always restored exactly, and the small ones lose most of their precision. The usual fix is to keep the 4 bits and let fewer weights share a scale:

![Sixteen weights rounded with one scale per matrix, per row and per four weights](diagrams/11_outlier_rounding.svg)

Look at the first row. With its own scale, none of its weights becomes 0. With groups of four, the outlier harms only the three weights beside it.

| One scale per | Step sizes | Weights that became 0 | Mean error |
|---|---|---:|---:|
| matrix | 0.280 | 7 of 16 | 0.068 |
| row | 0.050, 0.280 | 3 of 16 | 0.041 |
| 4 weights | 0.050, 0.040, 0.280, 0.036 | 2 of 16 | 0.020 |

### What the scales cost

Each group stores its own scale, usually in 16 bits. For $`b`$-bit weights in groups of $`g`$:

```math
\text{bits per weight}=b+\frac{16}{g}
```

For one 4096 × 4096 matrix, which is 33.55 MB in BF16:

| One scale per | Scales | Bits per weight | Size |
|---|---:|---:|---:|
| matrix | 1 | 4.000 | 8.39 MB |
| row | 4,096 | 4.004 | 8.40 MB |
| 128 weights | 131,072 | 4.125 | 8.65 MB |
| 32 weights | 524,288 | 4.500 | 9.44 MB |
| 4 weights | 4,194,304 | 8.000 | 16.78 MB |

Groups of four use as many bytes as 8-bit weights. A group of 128 adds only 3%, which is why it is a common choice. Some schemes also store a **zero point**, a small integer that shifts the range so that it need not be centred on 0. At 4 bits per group of 128, that makes 4.156 bits per weight.

When someone reports good quality at 2 or 3 bits, ask for the group size. Two-bit weights with a 16-bit scale for every pair take 10 bits each.

---

## 3. Where the scales are applied

Both kinds of quantization shrink the weights in VRAM. They differ in what the arithmetic units receive.

![Weight-only and 8-bit arithmetic pipelines for one matrix multiply](diagrams/11_two_pipelines.svg)

Compare the thick arrows. In the upper pipeline the weights pass through a restore step before the multiply. In the lower one they reach the multiply as they are.

**Weight-only (W4A16).** The compressed weights travel from VRAM to an SM, one of the GPU's independent compute blocks. The kernel multiplies each number by its group's scale and gets a BF16 [tile](02_tiling.md). The restored tile stays on the chip, so VRAM never holds a 16-bit copy. The multiply then runs in BF16, exactly as it would for an unquantized model. The [vLLM documentation](https://docs.vllm.ai/en/latest/features/quantization/formats/) says that the matrix multiply stays in 16 bits unless the activations are quantized too.

The restore needs one extra multiply per weight per step. The whole batch then uses the restored tile, so the extra work does not grow with the number of tokens. Against two FLOPs per weight per token it adds 50% with one chat, 0.4% with 128, and 0.025% in a 2,000-token prefill. With one chat, the arithmetic units are more than 99% idle, so even 50% costs no time. That assumes a kernel with small tiles. One that computes a [full tile of 128 rows](02_tiling.md#7-decode-the-same-matrix-with-very-few-rows) for a single chat needs about 2.1 ms for the mostly empty rows, and the gain falls from 3.7 to about 2.2 times. Unpacking the 4-bit numbers takes some instructions as well, so expect prefill to stay the same or get slightly slower.

**Weights and activations (W8A8).** If one scale covers every weight in an output's sum and another covers every input, both can be moved outside the sum:

```math
\sum_i (s_w q_i)(s_x p_i)=s_w s_x\sum_i q_i p_i
```

Here $`q_i`$ is a stored weight and $`p_i`$ a stored activation. The Tensor Cores multiply 8-bit numbers and keep the running sum in a wider format. H100 FP8 units [accumulate in FP16 or FP32](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/). The kernel then scales each finished sum once.

This decides which groups suit 8-bit arithmetic. The scheme vLLM recommends for FP8 has [one weight scale per output channel and one activation scale per token](https://docs.vllm.ai/en/latest/features/quantization/llm_compressor/fp8/), so each output needs one rescale. With groups of 128 inside a row of 4,096, each output would need 32 partial sums and 32 rescales.

The two scales are also found at different times. Weights are known in advance, so their scales are in the checkpoint. Activations depend on the prompt. A **dynamic** scale is computed from each token during the step. A **static** one is estimated earlier from sample prompts, which is called **calibration**.

---

## 4. Why decode speeds up and prefill may not

A step is limited by arithmetic or by bytes. [Foundations](00_foundations.md#6-compute-bound-or-memory-bound) puts the border at 295 FLOPs per byte for BF16 on an H100. FP8 arithmetic runs at [1,979 TFLOPS](https://www.nvidia.com/en-us/data-center/h100/) (half the 3,958 that NVIDIA lists with sparsity), so its border is 591.

Decode rows count weight and KV reads. The prefill row counts the weight read, as in Foundations.

| Work | BF16 | W4A16 | FP8 W8A8 | Limited by |
|---|---:|---:|---:|---|
| Decode, 1 chat | 1.0 | 3.6 | 1.9 | memory in all three |
| Decode, 128 chats | 38 | 49 | 45 | memory, except the weight multiplies in W4A16 |
| Prefill, 2,000 tokens | 2,000 | 7,758 | 4,000 | arithmetic in all three |

**Decode is below the border, so fewer bytes means less time.** With one chat, 4-bit weights cut the read from 16.3 to 4.4 GB and the step from 4.9 to 1.3 ms. With 128 chats, the read falls from 53.7 to 41.9 GB, because 37.7 GB of it is KV that did not shrink. Quantizing the weights raises the intensity of the whole step, but not enough to cross the border.

**One part of the W4A16 step does cross it.** The weight multiplies and the KV reads run one after another, so each has its own limit. With 128 chats the weight multiplies need 2.07 ms of BF16 arithmetic at peak, and the 4-bit weights arrive in 1.23 ms. With another 11.27 ms to read the KV, the step takes 13.3 ms. Counting bytes alone would give 12.5. [Tiling](02_tiling.md#11-using-these-numbers) shows the same effect for one matrix.

**Prefill is already far above the border.** Our 2,000-token prompt needs 32 TFLOP. At the 989 TFLOPS peak that takes 32 ms, whether the weights arrive in 4.8 ms or in 1.2 ms. Reading the weights never set the time. FP8 arithmetic does shorten it, to 16 ms at peak. If FP8 kernels reach the same share of peak as BF16 kernels, our 55 ms prefill becomes 27.5 ms. That is the best case, and we use it below. Blackwell GPUs also [multiply 4-bit floats](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/), so a W4A4 format such as NVFP4 can shorten prefill there.

---

## 5. What each choice does on our H100

We take 8 billion weights at 4.125 bits as 4.1 GB. Capacity is the number of chats at 2,250 tokens that fit in the pool. A step is the longer of reading the weights and multiplying by them at peak rate, plus the time to read the KV.

| Format | Weights | KV pool | Chats that fit | Step, 1 chat | Step, 128 chats | Prefill |
|---|---:|---:|---:|---:|---:|---:|
| BF16 everywhere | 16.0 GB | 52.0 GB | 176 | 4.9 ms | 16.0 ms | 55 ms |
| FP8 weights (W8A8) | 8.0 GB | 60.0 GB | 203 | 2.5 ms | 13.7 ms | 27.5 ms |
| 4-bit weights (W4A16) | 4.1 GB | 63.9 GB | 216 | 1.3 ms | 13.3 ms | 55 ms |
| FP8 KV only | 16.0 GB | 52.0 GB | 352 | 4.8 ms | 10.4 ms | 55 ms |
| FP8 weights and KV | 8.0 GB | 60.0 GB | 406 | 2.4 ms | 8.0 ms | 27.5 ms |
| 4-bit weights, FP8 KV | 4.1 GB | 63.9 GB | 433 | 1.3 ms | 7.7 ms | 55 ms |

These times are lower bounds. At the 58% of peak that our 55 ms prefill implies, W4A16 with 128 chats needs 14.8 ms, more than FP8 weights. So do not expect 4-bit weights to beat FP8 weights at this batch size.

![Bytes read per decode step for six formats with 128 chats](diagrams/11_step_bytes.svg)

Compare the third and fourth bars. Weights at a quarter of the size save 11.9 GB per step. KV at half the size saves 18.9 GB. The KV saving is larger once the batch passes about **80 chats** at this context length. FP8 weights save less, 8 GB, so FP8 KV saves more than they do from about 54 chats.

FP8 KV also doubles the number of chats that fit. 4-bit weights add 11.9 GB to the pool, which is 40 more chats, or 23%.

### Cost per token, with prefill included

If the engine runs each prefill alone, a request uses 55 ms of prefill plus its share of 500 decode steps. At USD 2.50 an hour:

![GPU time per request for six formats, split into prefill and decode](diagrams/11_request_time.svg)

Compare the last two bars. At peak speed, 4-bit weights with FP8 KV have the shortest decode of all six, but the request takes 45% longer than with FP8 for both, because its prefill stays at 55 ms. FP8 weights with FP8 KV halve both parts and halve the cost, from USD 0.16 to USD 0.08 per million output tokens.

Published measurements of the two weight formats point the same way. [Kurtic et al.](https://arxiv.org/abs/2411.02355) served Llama 3.1 70B with vLLM on 4 × H100. Averaged over seven workloads, throughput rose 1.77× with FP8 and 1.55× with 4-bit weights. In a separate test with one request at a time, 4-bit weights on one H100 had lower latency than FP8 on one H100 or BF16 on two.

### What a real checkpoint weighs

The input embedding table and the output matrix usually stay at 16 bits. In our model they hold 1.05 billion of the 8.03 billion parameters. With a zero point per group of 128:

```math
6.98\times10^9\times\frac{4.156}{8}+1.05\times10^9\times2=3.63+2.10=5.73\ \text{GB}
```

A [public AWQ checkpoint](https://huggingface.co/hugging-quants/Meta-Llama-3.1-8B-Instruct-AWQ-INT4) of this model is 5.73 GB on disk. Plan capacity with that figure and not with 4.1 GB. It costs 1.6 GB of pool, about 5 chats.

---

## 6. AWQ, GPTQ and SmoothQuant

Plain rounding looks only at the weights. The model's output also depends on the inputs they are multiplied by, so three widely used methods look at sample inputs first. All three run once, offline. AWQ and GPTQ produce weight-only 4-bit models. SmoothQuant prepares a model for W8A8.

```mermaid
flowchart LR
  R["Rounding error<br/>× large input =<br/>large output error"]
  R --> A1["AWQ: find channels with<br/>large average activations"] --> A2["Multiply their weights by k,<br/>divide those inputs by k"] --> A3["Round weights to 4 bits,<br/>groups of 128"]
  R --> G1["GPTQ: round<br/>one column to 4 bits"] --> G2["Shift the columns not yet<br/>rounded to cancel its error"] --> G3["Repeat to the<br/>last column"]
  R2["Activation outlier =<br/>coarse scale for all<br/>other activations"]
  R2 --> Q1["SmoothQuant: find<br/>activation channels<br/>with outliers"] --> Q2["Divide those inputs by k,<br/>multiply their weights by k"] --> Q3["Round weights and<br/>activations to 8 bits"]
```

Compare the middle boxes of the first and third rows. The step is the same, but AWQ protects weights and SmoothQuant protects activations.

**AWQ** ([paper](https://arxiv.org/abs/2306.00978)). Take weights (0.04, 0.70) and inputs (10, 1). The true output is 1.10. The scale is 0.1, so 0.04 becomes 0 and the output falls to 0.70. Now multiply the first weight by 4 and divide its input by 4. The weight 0.16 rounds to 0.2, and the output is 0.2 × 2.5 + 0.7 = 1.20. The error drops from 0.40 to 0.10. The largest weight in the group did not change, so the scale did not either. The division is folded into the previous operation and adds no work while serving.

**GPTQ** ([paper](https://arxiv.org/abs/2210.17323)). Take weights (0.34, 0.33) with a scale of 0.1 and two inputs that are always equal. Rounding each alone gives 0.3 + 0.3 = 0.6 where the true sum is 0.67. GPTQ rounds the first to 0.3, sees that 0.04 is missing, and raises the second to 0.37. That rounds to 0.4, and the sum is 0.7. Real inputs are only partly correlated. GPTQ measures how they move together on the sample data and uses that to size each correction.

**SmoothQuant** ([paper](https://arxiv.org/abs/2211.10438)). Take activations (100, 1) and weights (0.02, 0.5). An INT8 scale of 100 / 127 = 0.79 stores the 1 as a single step and restores it as 0.79, an error of 21%. Divide the first activation by 10 and multiply its weight by 10. The scale is now 0.079, the 1 is restored as 1.02, and the product is unchanged. The factor is a compromise. If it is too large, the weights get the outlier instead.

FP8 W8A8 often needs none of this. Its exponent covers a wide range, and the [vLLM guide](https://docs.vllm.ai/en/latest/features/quantization/llm_compressor/fp8/) uses plain rounding for the weights and dynamic activation scales, with no sample data.

The sample decides what a calibrated method protects. If it contains only English product questions, weights that matter for Japanese or for JSON tool calls may be rounded badly.

---

## 7. The KV cache in 8 bits

The engine writes each key and value once and reads it at every later step, so rounding errors in the cache stay for the life of the chat. The format is FP8, usually E4M3. With 1 byte per number, a vLLM block of 16 tokens takes 1 MiB instead of 2 MiB.

```mermaid
sequenceDiagram
  participant L as Layer (BF16)
  participant C as KV cache (FP8)
  participant A as Attention kernel
  L->>C: new key and value ÷ scale, round to FP8<br/>64 KiB per token, once
  Note over C: Default scale is 1.0. Values beyond the<br/>FP8 maximum cannot be stored correctly
  loop every decode step
    C->>A: all past keys and values<br/>147 MB per chat instead of 295 MB
    A->>L: attention output in BF16
  end
```

Check the scale in the first arrow. Both engines read key and value scales from the checkpoint and use **1.0** if it has none. The [vLLM page](https://docs.vllm.ai/en/latest/features/quantization/quantized_kvcache/) recommends calibrating on a dataset with llm-compressor. The [SGLang page](https://docs.sglang.io/docs/advanced_features/quantized_kv_cache) warns that the 1.0 default may cause accuracy issues.

The attention kernel must read FP8 directly. SGLang's page warns that a backend which restores the cache as a separate step can be extremely slow. In the current vLLM docs, the Flash Attention 3 backend also converts the queries to FP8 and computes attention in that format, so the setting can change results in two places.

The FP8 cost is small in published tests, but it depends on the task. SGLang's table for Qwen3-235B shows 91.7% on GSM8K with a 16-bit cache and 91.8% with FP8. On AIME 2025, a set of hard competition problems, it shows 77.3% and 73.3%. AIME has 30 problems a year, so a gap of 4 points is about one problem. That is a reason to test, not proof of harm.

---

## 8. Testing quality on your own task

Start from published results. These are from [Kurtic et al.](https://arxiv.org/abs/2411.02355) for Llama 3.1 8B Instruct:

| Test | BF16 | FP8 W8A8 | INT8 W8A8 | INT4 W4A16 |
|---|---:|---:|---:|---:|
| Average of seven common tests | 74.1 | 73.6 | 74.3 | 73.1 |
| TruthfulQA | 54.5 | 54.3 | 54.7 | 52.8 |
| MMLU-Pro, harder questions | 30.8 | 31.2 | 30.9 | 28.8 |
| HumanEval+, code | 60.7 | 61.3 | 60.0 | 59.1 |
| RULER, long context | 82.8 | 82.8 | 82.8 | 81.1 |

FP8 stays within 0.6 points of BF16 on every row and is higher on two. At 4 bits the average drops by 1.3%, but MMLU-Pro drops from 30.8 to 28.8, which is 6.5% of its score.

Averages hide failures in two ways.

- **Small slices disappear.** Suppose 85% of the store assistant's requests are simple English questions and lose 0.2 points, 10% are refund sums and lose 5, and 5% are in Japanese and lose 8. The overall loss is 0.17 + 0.5 + 0.4 = 1.1 points. That looks acceptable, although one customer group lost 8. [Marchisio et al.](https://arxiv.org/abs/2407.03211) found such a gap with 4-bit weights in a 103B model. Automatic tests in Japanese showed a 1.7% drop. Human reviewers compared answers side by side on the authors' harder prompts, and the quantized model's win rate was 16.0% below an even split.
- **Gains cancel losses.** If 20 answers out of 400 go from right to wrong and 12 from wrong to right, accuracy falls by only 2 points, but 32 answers changed. [Dutta et al.](https://arxiv.org/abs/2407.09141) call these changes **flips** and show that they occur even when accuracy barely moves.

So run the same prompts through both versions and compare them pair by pair:

```mermaid
flowchart TD
  P["400 or more real prompts per slice:<br/>policy lookup, refund sums,<br/>tool-call JSON, each language"]
  P --> B["BF16 baseline<br/>temperature 0"]
  P --> Q["One change only:<br/>weights or KV"]
  B --> F["Pair the answers: count<br/>losses and gains"]
  Q --> F
  F --> N{"Any slice worse<br/>than its limit?"}
  N -->|"yes, KV changed"| K["Calibrate KV scales,<br/>or return KV to BF16,<br/>then test again"]
  N -->|"yes, weights changed"| W["Smaller groups, better<br/>sample data, or FP8<br/>in place of 4 bits,<br/>then test again"]
  N -->|"no"| T["Send 5% of live traffic,<br/>compare the same slices"]
```

The decision in the diamond is made per slice. Set the limits before you see the results, and make them strict where an error costs money.

Small tests cannot settle small differences. With 20 losses and 12 gains, the net change is 8, and chance alone gives a spread of about √32 = 5.7. That is 1.4 standard deviations, so it is weak evidence. The same ratio over 2,000 prompts, 100 losses against 60 gains, is 3.2 standard deviations. Speed needs the same care, and [Benchmarking](06_benchmarking.md) covers it.

---

## 9. Turning it on

For an already quantized model, both engines read the method from the checkpoint's configuration, so no weight flag is needed.

| Change | vLLM | SGLang |
|---|---|---|
| Quantized checkpoint | `vllm serve <repo>` | `sglang serve --model-path <repo>` |
| FP8 weights from a BF16 checkpoint | `--quantization fp8_per_tensor` | `--quantization fp8` |
| FP8 KV cache | `--kv-cache-dtype fp8` | `--kv-cache-dtype fp8_e4m3` |
| Calibrated KV scales | in the checkpoint, written by llm-compressor | in the checkpoint, or a JSON file through `--quantization-param-path` |

For our best case, on either engine:

```bash
vllm serve RedHatAI/Meta-Llama-3.1-8B-Instruct-FP8-dynamic --kv-cache-dtype fp8

sglang serve --model-path RedHatAI/Meta-Llama-3.1-8B-Instruct-FP8-dynamic \
  --kv-cache-dtype fp8_e4m3
```

The two KV flags alone do not add calibrated scales, so either calibrate them or test with 1.0. Four details from the current docs affect the result:

- **Do not combine a quantized checkpoint with an online method in SGLang.** Its [quantization page](https://docs.sglang.io/docs/advanced_features/quantization) says not to add `--quantization` for a pre-quantized model, with a few named exceptions.
- **vLLM can fall back to weight-only without stopping.** If no kernel can run the requested 8-bit activations, W8A8 [runs as W8A16 with a logged warning](https://docs.vllm.ai/en/latest/features/quantization/#activation-quantization-fallbacks). The weights are still small, but the prefill gain is gone. Set `VLLM_STRICT_QUANT_SCHEME=1` to forbid the fallback.
- **`fp8_per_tensor` uses one scale per weight tensor**, the coarsest grouping in section 2. A prepared per-channel checkpoint is the safer choice. The [online quantization page](https://docs.vllm.ai/en/latest/features/quantization/online/) lists the schemes.
- **INT8 depends on the GPU generation.** vLLM's page says [INT8 is not supported on Blackwell](https://docs.vllm.ai/en/latest/features/quantization/llm_compressor/int8_w8a8/) and points to FP8.

---

## 10. Which one to choose

```mermaid
flowchart TD
  S["Start: BF16 baseline"] --> F{"Do weights plus the<br/>KV you need fit?"}
  F -->|"no"| F1["FP8 weights first,<br/>W4 if still too large,<br/>or more GPUs"]
  F -->|"yes"| L{"What takes the<br/>most GPU time?"}
  F1 --> L
  L -->|"prefill: long,<br/>uncached prompts"| P["FP8 W8A8<br/>prefill up to 2× faster<br/>(on an A100, INT8 W8A8)"]
  L -->|"decode"| C{"Chats × context above<br/>181,000 cached tokens?"}
  C -->|"no, few chats"| W["4-bit weights<br/>1 chat: 4.9 → 1.3 ms<br/>at best"]
  C -->|"yes, many chats"| K["FP8 KV first<br/>128 chats: 16.0 → 10.4 ms"]
  K --> K2["then FP8 weights<br/>8.0 ms and faster prefill"]
  P --> E["Test every slice<br/>before live traffic"]
  W --> E
  K2 --> E
```

The 181,000 tokens are the 80 chats from section 5, where FP8 KV starts to save more.

---

## 11. Using these numbers

### We quantized to 4 bits and nvidia-smi shows the same memory use. Did it work?

Probably. vLLM claims a fixed share of the GPU and gives whatever the weights do not use to the KV pool. The total stays near the configured share, 72 GB at 0.90, while the pool grows from 52 to about 62 GB with the 5.73 GB checkpoint. Read the weight size and the KV token count in the startup log. [vLLM performance](07_vllm_performance.md) covers that budget.

### Does the choice change when prompts share a prefix?

No, but the gap narrows. In the store assistant, 1,536 of the 2,000 prompt tokens are the same for everyone and come from the prefix cache. Only 464 tokens need a prefill, which takes 12.8 ms in BF16 and 6.4 ms in FP8.

| Format | Prefill | Decode share | Total | USD per 1M |
|---|---:|---:|---:|---:|
| BF16 everywhere | 12.8 ms | 62.7 ms | 75.4 ms | 0.105 |
| FP8 weights and KV | 6.4 ms | 31.3 ms | 37.7 ms | 0.052 |
| 4-bit weights, FP8 KV | 12.8 ms | 30.1 ms | 42.9 ms | 0.060 |

4-bit weights now cost 14% more than FP8, not 45%, because less of the time is prefill. The quality results in section 8 also favour FP8. [Serving with SGLang](05_serving_with_sglang.md) shows how to keep a prefix reusable.

### The store assistant runs 404 chats and each token takes 40 ms. What helps?

An FP8 KV cache. With 404 chats a step reads 119 GB of KV and 16 GB of weights, which takes 40.3 ms. FP8 KV cuts the reads to 22.6 ms. 4-bit weights save nothing here. Multiplying by the weights for 404 rows takes 6.5 ms of BF16 arithmetic, longer than the 4.8 ms needed to read them in BF16. That arithmetic adds about 2 ms to both totals.

FP8 KV also doubles the pool to 49,591 blocks, so 811 chats would fit. Admitting them all would bring the step to about 49 ms, of which 13 ms is arithmetic. Choose shorter steps or more chats, then set the engine's running limit to match.

### Is a 70B model at 4 bits better than an 8B model at 16 bits?

The 70B needs 39.8 GB with its embeddings at 16 bits, so one H100 has 28 GB left for KV. In FP8 the weights alone take about 73 GB, which is more than the 72 GB we allow. It is also the better model in Kurtic et al.: 80.5% on HumanEval at 4 bits, against 67.3% for the 8B in BF16. But 4 bits cut the bytes and not the FLOPs:

| | 8B, BF16 | 70B, 4 bits |
|---|---:|---:|
| Weights | 16 GB | 39.8 GB |
| KV per token | 128 KiB | 320 KiB |
| Chats that fit (2,250 tokens) | 176 | 38 |
| Prefill, 2,000 tokens | 55 ms | about 485 ms |
| USD per 1M output tokens | 0.16 at 128 chats | about 1.04 at 38 chats |

The 70B costs about 6 times as much per token.

For an equal number of weight bytes, the evidence favours the larger model. [Dettmers and Zettlemoyer](https://arxiv.org/abs/2212.09720) ran 35,000 experiments and found 4 bits to be almost always the best use of a fixed number of bits, judged by zero-shot accuracy.

---

## 12. A calculator

This reproduces the main table and the cost figures.

```python
KV, CTX, BW = 131_072, 2250, 3.35e12        # BF16 KV bytes per token, context, bytes/s

def bits(b, group, scale_bits=16):
    return b + scale_bits / group

def serve(w_bits, kv_bits, flops=989e12, chats=128, out=500, params=8e9, usd=2.50):
    weights = params * w_bits / 8
    per_chat = CTX * KV * kv_bits / 16
    pool = 72e9 - 4e9 - weights
    def step(n):                                              # ms, two parts in series
        multiply = max(weights / BW, n * 2 * params / flops)  # read or arithmetic
        return (multiply + n * per_chat / BW) * 1e3
    prefill = 55 * 989e12 / flops                             # ms, best case for FP8
    request = prefill + out * step(chats) / chats             # GPU ms per request
    cost = request / 3.6e6 * usd / out * 1e6                  # USD per 1M output tokens
    return pool / 1e9, int(pool // per_chat), step(1), step(chats), request, cost

w4 = bits(4, 128)
print("bits per weight, groups of 128, 32, 4:", w4, bits(4, 32), bits(4, 4))
print(f"{'format':12}{'pool GB':>9}{'chats':>7}{'1 chat':>8}{'128':>7}{'request':>9}{'USD':>7}")
for name, w, kv, flops in [("BF16", 16, 16, 989e12), ("FP8", 8, 16, 1979e12),
                           ("W4", w4, 16, 989e12), ("KV8", 16, 8, 989e12),
                           ("FP8+KV8", 8, 8, 1979e12), ("W4+KV8", w4, 8, 989e12)]:
    pool, fit, one, many, request, cost = serve(w, kv, flops)
    print(f"{name:12}{pool:9.1f}{fit:7}{one:8.1f}{many:7.1f}{request:9.1f}{cost:7.3f}")
cross = next(n for n in range(1, 200) if serve(16, 8, chats=n)[3] < serve(w4, 16, chats=n)[3])
print("KV8 saves more than W4 from", cross, "chats")
```

It leaves out attention arithmetic, scale loading and kernel launch time. Real steps take longer, and a small quantized model reaches those other limits sooner.

### Numbers to remember

| Quantity | Value |
|---|---|
| 4-bit weights with one 16-bit scale per 128 | 4.125 bits per weight |
| The same with one scale per 32 | 4.5 bits per weight |
| Decode step, 1 chat, BF16 to 4-bit weights | 4.9 to 1.3 ms at best |
| Decode step, 128 chats, BF16 to 4-bit weights | 16.0 to 13.3 ms at best |
| Decode step, 128 chats, BF16 to FP8 KV | 16.0 to 10.4 ms |
| FP8 KV saves more than 4-bit weights above | about 80 chats of 2,250 tokens |
| Prefill gain from weight-only quantization | none |
| Cheapest format for our chat | FP8 weights and KV, USD 0.08 per 1M tokens |

### Where this connects

| Document | What it adds |
|---|---|
| [Number formats](10_number_formats.md) | what 16, 8 and 4 bits can store, and where FP8 overflows |
| [Tiling](02_tiling.md) | the tile that a 4-bit weight is restored into |
| [vLLM performance](07_vllm_performance.md) | how freed weight memory becomes KV pool |
| [Benchmarking](06_benchmarking.md) | how to measure whether the speedup is real |
| [Serving with SGLang](05_serving_with_sglang.md) | prefix reuse, which narrows the gap between formats |
| [Mixture of experts](12_mixture_of_experts.md) | models whose stored weights are far larger than the weights each token uses |

**Next:** [Mixture of experts](12_mixture_of_experts.md) covers a different way to spend memory, where each token uses only a small part of the weights.
