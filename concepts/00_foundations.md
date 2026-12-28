# 00 · Foundations: LLM inference is a memory problem

Serving a language model looks like a compute problem and mostly isn't. To write one token for one chat, an H100 spends about 4.8 ms reading the weights of an 8B model and 0.016 ms doing maths on them. Almost everything a serving engine does follows from that gap.

Our view in four lines:

- **Decode is limited by memory bandwidth.** One chat leaves the arithmetic units more than 99% idle.
- **Batching is the main lever**, because many chats can share one read of the weights.
- **The KV cache is the price.** It fills VRAM, and every step re-reads it.
- **So capacity planning is byte counting.** Know the bytes per step and you know the latency, the concurrency and the cost.

The numbers below are calculated from published hardware specifications and model shapes, not measured. Treat latencies as lower bounds. To run the ideas, start with the [starter notebook](../notebook/00_llm_inference_fundamentals_starter.ipynb) and then the [deep dive](../notebook/00_llm_inference_fundamentals_deep_dive.ipynb).

**Contents:** [Reference setup](#1-the-reference-setup) · [Generation loop](#2-the-generation-loop) · [Attention and the KV cache](#3-attention-and-why-the-kv-cache-works) · [VRAM](#4-where-the-vram-goes) · [Memory hierarchy](#5-why-the-weights-are-re-read-every-step) · [Two limits](#6-compute-bound-or-memory-bound) · [Batching](#7-what-batching-buys-and-where-it-stops) · [Latency](#8-what-the-user-feels) · [Cost](#9-what-a-token-costs) · [Applying the model](#10-applying-the-model) · [Calculator](#11-a-calculator)

---

## 1. The reference setup

One model and one GPU run through the whole document.

| Quantity | Value | Notes |
|---|---|---|
| Model | Llama 3.1 8B in BF16 | 32 layers, hidden size 4,096, 32 query heads, 8 KV heads, head size 128, MLP width 14,336 |
| Weights | 16 GB | $`8\times10^9`$ parameters × 2 bytes |
| GPU | 1 × H100 SXM | 80 GB VRAM, **3.35 TB/s** memory bandwidth, **989 TFLOPS** dense BF16 |
| One chat | 2,000 tokens in, 500 out | average length while answering: 2,000 + 500/2 = 2,250 tokens |

**BF16** is a 16-bit float that keeps float32's 8-bit exponent and cuts the mantissa to 7 bits: the same range, fewer significant digits, 2 bytes per number. GB means 10⁹ bytes, KiB means 1,024 bytes, and one FLOP is one multiply or one add.

---

## 2. The generation loop

A **forward pass** pushes token vectors through every layer once and ends with a score for each of the 128,256 vocabulary entries. One token is picked, appended, and the loop runs again.

```mermaid
flowchart LR
  A["Token IDs"] --> B["Embedding lookup<br/>8 KB per token"]
  B --> C["Layers 1 to 32<br/>attention then MLP<br/>436 MB of weights each"]
  C --> D["Last position only<br/>128,256 scores"]
  D --> E["Pick one token"]
  E -->|"append, run again"| A
  K[("KV cache in VRAM<br/>+128 KiB per token")] -->|"read all"| C
  C -->|"append 1 row"| K
```

The loop-back arrow is the root constraint. The next token needs the current one as input, so an ordinary decode loop can never have two steps of the same chat in flight. Speculative decoding exists to attack that arrow.

The loop has two phases that run the same code with opposite bottlenecks:

```mermaid
flowchart LR
  subgraph P["PREFILL · one pass"]
    p1["2,000 prompt tokens<br/>all known already"] --> p2["matrix × matrix<br/>each weight used 2,000 times"] --> p3["writes 262 MB of KV<br/>+ first token"]
  end
  subgraph D["DECODE · 499 passes"]
    d1["1 token per chat"] --> d2["matrix × vector per chat<br/>each weight used once per chat"] --> d3["+128 KiB of KV<br/>+1 token"]
    d3 -->|"must finish all 32 layers first"| d1
  end
  P ==> D
```

**Prefill** is parallel because every input token already exists. **Decode** is serial because its next input does not exist yet.

### What one pass costs

Each weight is multiplied by one input and added to a running sum, so a token costs about two FLOPs per parameter:

```math
\text{FLOPs per token} \approx 2 \times 8\times10^{9} = 16\ \text{GFLOP}
```

| Block | Matrices | Parameters | BF16 bytes | Share |
|---|---|---:|---:|---:|
| Attention | Q and output: 4096×4096 each; K and V: 4096×1024 each | 41.9 M | 84 MB | 19% |
| MLP | gate and up: 4096×14336 each; down: 14336×4096 | 176.2 M | 352 MB | 81% |
| **One layer** | | **218.1 M** | **436 MB** | 100% |

The 32 layers come to 13.96 GB. The embedding table and the output matrix add about 1.05 GB each. The embedding table is a row lookup rather than a full read, so a step really streams nearer 15 GB. We use 16 GB throughout because it is easy to carry in your head and slightly pessimistic.

---

## 3. Attention, and why the KV cache works

Each token vector is multiplied by three trained matrices to give a **query** (what this token looks for), a **key** (what it can be matched on) and a **value** (what it passes on). A token's output is a weighted average of the values at or before its position:

```math
\text{out}_i=\sum_{j\le i}\mathrm{softmax}_j\left(\frac{q_i\cdot k_j}{\sqrt{d_{head}}}\right)v_j
```

A small case with head size 2. The current token has query (1, 2), and the three keys it can see, its own included, are (1, 0), (0, 2) and (1, 1):

| | Token 1 | Token 2 | Token 3 (current) |
|---|---:|---:|---:|
| query · key | 1 | 4 | 3 |
| divided by √2 | 0.71 | 2.83 | 2.12 |
| after softmax | 0.07 | 0.62 | 0.31 |

The output is 7% of the first value, 62% of the second and 31% of the third.

**The causal mask is what makes caching legal.** A token only sees positions at or before its own, so an old token's key and value can never depend on something that arrives later. Once computed, they are final. Queries are different: each is used at its own step and never again, so there is nothing to gain from storing them.

```mermaid
flowchart LR
  X["New token<br/>1 row"] --> Q["query: used once"]
  X --> K1["new key"]
  X --> V1["new value"]
  K1 -->|append| KC[("K cache<br/>all past rows")]
  V1 -->|append| VC[("V cache<br/>all past rows")]
  Q --> S["query · every key<br/>scale, softmax"]
  KC -->|"read every step"| S
  S --> O["weighted sum<br/>of every value"]
  VC -->|"read every step"| O
  O --> M["MLP, next layer"]
  Q -.->|discard| T["freed"]
```

One row is computed; the whole history is read. A 32K-token chat reads 4.3 GB of cache per token, which is 1.28 ms of pure bandwidth on every token it writes.

### What caching saves

Take a prompt of $`P`$ tokens and an answer of $`N`$ tokens, and count how many tokens go through the full model:

```math
\text{without cache}=NP+\frac{N(N-1)}{2}\qquad\qquad \text{with cache}=P+(N-1)
```

For our chat that is 1,124,750 token passes against 2,499, or **450× less work**. The −1 is there because prefill already produces the first answer token.

The cache does not delete the cost so much as **convert** it. Quadratic arithmetic becomes a linear amount of VRAM that has to be re-read every step. A compute problem turns into a memory problem, and the rest of inference engineering deals with the consequences.

### How big the cache gets

Two tensors (K and V), for every layer, every KV head and every element of the head:

```math
\text{KV per token}=2\times32\ \text{layers}\times8\ \text{heads}\times128\times2\ \text{bytes}=131{,}072\ \text{B}=128\ \text{KiB}
```

Llama 3.1 uses **grouped-query attention (GQA)**: four query heads share one KV head. With one KV head per query head, the cache would be four times larger, 512 KiB per token.

| Context per chat | KV per chat | Chats that fit in 52 GB |
|---:|---:|---:|
| 2,048 | 268 MB | 193 |
| 2,250 (our average) | 295 MB | 176 |
| 2,500 (our peak) | 328 MB | 158 |
| 8,192 | 1.07 GB | 48 |
| 32,768 | 4.29 GB | 12 |
| 131,072 (model maximum) | 17.2 GB | 3 |

At full context, **one chat's cache is bigger than the model**. An easy mistake here is to multiply by the head count *and* by 4,096. The 4,096 is already split across the 32 query heads, so the per-head size is 128.

---

## 4. Where the VRAM goes

```math
\underbrace{80\times0.9}_{72\ \text{usable}}-\underbrace{16}_{\text{weights}}-\underbrace{2}_{\text{activations}}-\underbrace{2}_{\text{overhead}}=52\ \text{GB}\approx 397{,}000\ \text{cached tokens}
```

![VRAM budget of one H100 and how many chats fit](diagrams/00_vram_budget.svg)

- **Weights** are fixed.
- **Activations**, the intermediate tensors one GPU program writes for the next, are recycled at every layer.
- **Overhead** is driver state, recorded CUDA graphs and fragmentation. The 2 GB is an allowance.
- **KV cache** is the only part that grows. When it is full, new requests queue, even though the arithmetic units are mostly idle.

Activations are smaller than people expect. Following one layer through a 2,000-token prefill shows the peak:

```mermaid
sequenceDiagram
  participant V as VRAM
  participant S as GPU cores + on-chip memory
  V->>S: x 16 MB + Q, K, V weights
  S->>V: Q 16 MB (temporary)
  S->>V: K 4 MB + V 4 MB (KEPT)
  V->>S: Q, K, V
  Note over S: scores stay on chip (FlashAttention)
  S->>V: attention output 16 MB
  Note over V: Q can be freed
  V->>S: attention output + x (residual)
  S->>V: h 16 MB
  Note over V: x and attention output freed
  V->>S: h + gate, up weights
  S->>V: gate 57 MB + up 57 MB
  V->>S: gate, up
  S->>V: act = SiLU(gate) * up, 57 MB
  Note over V: PEAK 188 MB = gate + up + act + h
  V->>S: act + down weights, then + h (residual)
  S->>V: out 16 MB to the next layer
  Note over V: only K and V survive the layer
```

Only K and V outlive the layer. In decode the same flow carries one 8 KB row per chat instead of 16 MB, so nearly all the traffic is weights and KV.

---

## 5. Why the weights are re-read every step

| Level | Capacity | Role |
|---|---|---|
| Registers | 256 KB per SM | operands of the current instruction |
| L1 / shared memory | 256 KB per SM | the tile being worked on |
| L2 | 50 MB, shared by all SMs | buffer in front of VRAM |
| **VRAM (HBM3)** | **80 GB at 3.35 TB/s** | weights, KV cache, activations |

An **SM (streaming multiprocessor)** is one of the H100's 132 independent compute blocks. All the on-chip memory together is roughly 120 MB. A single layer is 436 MB, about 3.6 times larger, so matrices are cut into tiles: load a tile, multiply, write the result, load the next.

```mermaid
flowchart TB
  subgraph OFF["Beside the chip"]
    H[("VRAM 80 GB<br/>weights · KV · activations")]
  end
  subgraph ON["On the chip: roughly 120 MB"]
    L2["L2 · 50 MB · shared"]
    subgraph SM1["SM 1 of 132"]
      L1["L1 / shared 256 KB<br/>holds one tile"]
      R["Registers 256 KB"]
      TC["Tensor Cores"]
    end
    SMN["SMs 2 to 132<br/>same structure, other tiles"]
  end
  H ==>|"3.35 TB/s: the bottleneck"| L2
  L2 --> L1
  L2 --> SMN
  L1 --> R
  R --> TC
  TC -->|"results"| R
  L2 -->|"activations, new K/V"| H
```

The model cannot stay warm on the chip between steps, so every step streams all of it again. Speed therefore depends on **how often each tile is reused before it is evicted**: once in single-chat decode, 128 times with 128 chats, 2,000 times in our prefill.

---

## 6. Compute-bound or memory-bound?

A step cannot finish before its arithmetic is done or before its bytes have arrived:

```math
t_{step}\ \ge\ \max\left(\frac{\text{FLOPs}}{989\ \text{TFLOPS}},\ \frac{\text{bytes read}}{3.35\ \text{TB/s}}\right)
```

| Work | Arithmetic | Reading weights | Limited by |
|---|---:|---:|---|
| Decode, 1 chat | 16 G / 989 T = **0.016 ms** | 16 GB / 3.35 TB/s = **4.8 ms** | memory, by about 295× |
| Prefill, 2,000 tokens | 32 T / 989 T = **32 ms** | **4.8 ms** (one read) | compute, by about 6.8× |

**Arithmetic intensity** is the FLOPs done per byte read from VRAM. The GPU has its own ratio, the **ridge point**:

```math
I_{ridge}=\frac{989\times10^{12}}{3.35\times10^{12}}\approx 295\ \text{FLOPs per byte}
```

Below 295, the cores wait for bytes. Above it, the bytes wait for the cores.

![Roofline for one H100 with decode and prefill points](diagrams/00_roofline.svg)

Nobody gets peak arithmetic in practice. From here on **we assume prefill reaches a little under 60% of peak, which makes our 2,000-token prefill 55 ms** rather than 32. That is a planning assumption; measure your own.

---

## 7. What batching buys, and where it stops

An engine runs every chat through layer 1, then every chat through layer 2, and so on. The weights are streamed once for the whole batch:

```mermaid
flowchart TB
  subgraph BAD["One chat at a time: weights streamed once per chat"]
    direction LR
    a1["Chat 1<br/>all 32 layers"] --> a2["Chat 2<br/>all 32 layers"] --> a3["Chat 3<br/>all 32 layers"] --> a4["3 × 4.8 = 14.4 ms"]
  end
  subgraph GOOD["One layer at a time: weights streamed once in total"]
    direction LR
    b1["Load layer 1<br/>run chats 1 to 3"] --> b2["Load layer 2<br/>run chats 1 to 3"] --> b3["... layer 32<br/>run chats 1 to 3"] --> b4["4.8 ms + KV reads"]
  end
  BAD ~~~ GOOD
```

The weights are shared but the KV cache is private, so each extra chat still adds bytes. With $`B`$ chats of average context $`c`$:

```math
t_{step}=\frac{16\times10^9+B\,c\times131{,}072}{3.35\times10^{12}}
\qquad
I(B)=\frac{16\times10^9\,B}{16\times10^9+B\,c\times131{,}072}
```

At 2,250 tokens of context:

| Chats | Bytes per step | Step time | Arithmetic time | Tokens/s | Intensity |
|---:|---:|---:|---:|---:|---:|
| 1 | 16.3 GB | 4.9 ms | 0.02 ms | 206 | 1.0 |
| 8 | 18.4 GB | 5.5 ms | 0.13 ms | 1,460 | 7.0 |
| 32 | 25.4 GB | 7.6 ms | 0.52 ms | 4,214 | 20 |
| 64 | 34.9 GB | 10.4 ms | 1.04 ms | 6,148 | 29 |
| **128** | **53.7 GB** | **16.0 ms** | **2.07 ms** | **7,978** | **38** |
| 176 (pool full) | 67.9 GB | 20.3 ms | 2.85 ms | 8,683 | 41 |

Going from 1 to 128 chats multiplies throughput by 39 and step time by only 3.3.

![Weight and KV bytes read per decode step](diagrams/00_step_bytes.svg)

Three consequences shape how we think about serving:

1. **Decode has an intensity ceiling.** As the batch grows, intensity approaches $`16\times10^9/(131{,}072\,c)`$, which is 54 at our context length. Reaching 295 would need contexts under about 413 tokens. At normal lengths, adding chats never makes decode compute-bound.
2. **The cache overtakes the weights at about 122,000 cached tokens**, roughly 54 of our chats. Past that point throughput flattens, and shrinking the KV cache helps more than shrinking the weights.
3. **A full KV pool costs 20.3 ms per step whatever is in it**, because 16 + 52 GB is read either way. It might hold 176 short chats at 8,683 tokens/s or 12 chats of 32K at about 595. Same latency, about 15 times less output.

### Which limit am I hitting?

There is a third regime that specifications don't show: **overhead-bound**, where launching GPU programs and running Python takes longer than either the maths or the reads. Small models live here. GPT-2 in FP16 is about 0.25 GB, which a T4 can read in under 1 ms. If a step takes tens of milliseconds, memory is not the reason. Check for this first, because it hides the other two.

```mermaid
flowchart TD
  A["Slow step"] --> D{"Measured time close to<br/>the calculated bound?"}
  D -->|"no, far slower"| F["Overhead-bound<br/>kernel launch, Python"]
  D -->|"yes"| B{"FLOPs ÷ bytes read<br/>vs ridge 295"}
  B -->|"above"| C["Compute-bound<br/>(long prefill)"]
  B -->|"below"| E{"KV bytes more than<br/>weight bytes?"}
  E -->|"no"| G["Add chats,<br/>quantize weights"]
  E -->|"yes"| H["Shrink KV: GQA, FP8 KV,<br/>shorter context"]
  C --> I["Reuse prefixes, faster maths,<br/>separate prefill GPUs"]
  F --> J["CUDA graphs, fused kernels,<br/>bigger batch"]
```

---

## 8. What the user feels

| Metric | Meaning | Our example |
|---|---|---|
| **TTFT** | arrival to first token: queue wait + prefill | 55 ms + queue |
| **ITL** | one gap between consecutive tokens | about 16 ms, varies |
| **TPOT** | average gap over one request | about 16 ms, or 60 tokens/s per user |
| **Throughput** | tokens per second across all chats | about 8,000 for decode alone |
| **P99** | the value 99% of samples stay under | see below |

A whole answer takes 55 ms + 499 × 16 ms ≈ 8.0 s, so decode is more than 99% of the wait.

![Queue, prefill and decode timeline with an inter-token latency spike](diagrams/00_timeline.svg)

### The prefill tax

Suppose every new 2,000-token prompt is prefilled alone, between decode steps, with 128 chats running.

- Each request costs 55 ms of prefill plus 500 / 7,978 = 63 ms of decode, so the GPU completes about **8.5 requests/s**.
- In each second, 0.47 s goes to prefill, which leaves room for about 33 decode steps. About a quarter of the gaps contain a prefill and stretch to 16 + 55 = 71 ms.
- Average TPOT is about 30 ms, **P99 ITL is about 71 ms**, and output is about **4,250 tokens/s rather than 8,000**.

Two lessons. A quoted throughput is meaningless until you know whether it includes prefill. And averages hide stutter: a single 55 ms stall moves a 500-token answer's TPOT by only 0.1 ms, but the user sees the pause. This is why prefix caching, chunked prefill and prefill/decode disaggregation exist.

---

## 9. What a token costs

Assume an H100 rents for USD 2.50 an hour. Then the cost per million output tokens is the hourly price divided by the tokens produced in an hour:

| Situation | Tokens/s | USD per 1M output tokens |
|---|---:|---:|
| 1 chat | 206 | 3.38 |
| 32 chats, decode only | 4,214 | 0.16 |
| 128 chats, decode only | 7,978 | 0.087 |
| 128 chats, including uncached 2,000-token prompts | 4,250 | 0.16 |

Same hardware and same model, with a 39× spread between the first and third rows. The last row is the honest one for this workload: leaving prefill out of the estimate would halve the apparent cost. A long system prompt that is shared and cached is what pulls it back down.

These figures assume the GPU stays full. Real traffic has peaks and quiet hours, so divide by your utilisation.

---

## 10. Applying the model

### Does FP8 make decode twice as fast?

Only for a lone chat. With 128 chats, FP8 weights take the step from 53.7 to 45.7 GB, so 16.0 ms becomes 13.7 ms: **1.17×**. The other 37.7 GB is KV cache, which did not shrink. Store the KV cache in FP8 as well and the step drops to 26.9 GB and 8.0 ms, the full 2×. Capacity goes from 176 chats to 203 with FP8 weights and to 406 with both. Quality has to be checked separately for each change.

### How many chats fit on 4 × H100 with a 70B model?

- Llama 3.1 70B in BF16 is 141 GB. Four GPUs give 288 GB usable. Allow 4 GB of overhead and activations per GPU, and **131 GB is left for KV**.
- With 80 layers, KV is 320 KiB per token, or 2.68 GB for an 8K chat. That is **48 chats**.
- Reading weights plus a full pool at the combined 13.4 TB/s takes **20.3 ms**, before any communication between GPUs.

That matches the 8B figure on one GPU, and not by accident. A full pool always means reading about 68 GB per GPU per step.

The same arithmetic exposes a common trap. A 70B model in FP8 is 71 GB and appears to fit in one H100's 72 usable GB. It loads, and then has no room to serve anyone. **Budget for weights plus cache, never weights alone.**

```mermaid
flowchart TB
  A["70B in BF16 = 141 GB<br/>one H100 has 72 GB usable"] --> B["Fewer bytes<br/>FP8 71 GB · INT4 35 GB"]
  A --> C["Tensor parallel<br/>every GPU holds a slice<br/>of every matrix"]
  A --> D["Pipeline parallel<br/>each GPU holds<br/>a range of layers"]
  B --> B1["Cost: some answer quality"]
  C --> C1["Cost: GPUs exchange data<br/>at every layer"]
  D --> D1["Cost: GPUs idle unless<br/>several batches are in flight"]
```

### Should an idle chat's cache be offloaded?

For a 32K chat (4.29 GB), assuming NVMe at 7 GB/s and PCIe 5.0 ×16 at about 64 GB/s:

| Option | Time | Our read |
|---|---:|---|
| Read from VRAM | 1.3 ms | needed on every step |
| Restore from CPU memory | 67 ms | good |
| Restore from NVMe | 610 ms | only a little better than recomputing |
| Recompute with prefill | 900 ms or more | also takes GPU time from everyone else |

Never read KV from disk inside the decode loop. Between turns, one restore followed by normal decoding is a good trade.

### Where should the KV cache live?

The naive approach reserves a full context per chat and wastes most of it. The two engines we follow start from different ideas:

```mermaid
flowchart TB
  subgraph V["vLLM · PagedAttention"]
    t["Block table of one chat<br/>0→7, 1→2, 2→9"] --> p7["block 7<br/>full"]
    t --> p2["block 2<br/>full"]
    t --> p9["block 9<br/>part full"]
  end
  subgraph S["SGLang · RadixAttention"]
    r["system prompt<br/>KV stored once"] --> u1["chat A text"]
    r --> u2["chat B text"]
    u1 --> u3["chat C: shares<br/>chat A's prefix"]
  end
```

Paging allocates small fixed-size blocks on demand, so the waste is at most one part-filled block per chat. A radix tree organises the cache by shared prefix, so common text is stored once. Neither changes the attention maths. Two things to remember about prefix reuse:

- **It runs strictly from the first token.** What counts is the longest common prefix, not the overall overlap. A timestamp at the top of a system prompt drops reuse to almost nothing.
- **It saves capacity and prefill, not necessarily bandwidth.** A shared prefix is stored once, but in this model each chat's attention still reads it on every step.

---

## 11. A calculator

This reproduces the batching table and the FP8 result. Change the arguments to size your own model.

```python
def serve(params=8e9, layers=32, kv_heads=8, head=128, w_bytes=2, kv_bytes=2,
          vram=80e9, util=0.9, other=4e9, bw=3.35e12, flops=989e12,
          ctx=2250, chats=128):
    weights = params * w_bytes
    kv_tok = 2 * layers * kv_heads * head * kv_bytes    # K and V
    pool = vram * util - weights - other                # bytes left for KV
    read = weights + chats * ctx * kv_tok               # weights once, KV per chat
    t_mem, t_math = read / bw, 2 * params * chats / flops
    step = max(t_mem, t_math)
    return dict(kv_KiB=kv_tok / 1024, fit=int(pool // (ctx * kv_tok)),
                step_ms=step * 1e3, tok_s=chats / step,
                intensity=2 * params * chats / read,
                bound="memory" if t_mem > t_math else "compute")

print(serve())                         # 176 fit, 16.0 ms, 7978 tok/s, memory-bound
print(serve(w_bytes=1))                # FP8 weights: 203 fit, 13.7 ms
print(serve(w_bytes=1, kv_bytes=1))    # FP8 weights and KV: 406 fit, 8.0 ms
```

It leaves out attention's own arithmetic, communication between GPUs and launch overhead, so read its latencies as a floor.

### The numbers worth remembering

| Quantity | Value |
|---|---|
| Decode floor, one chat | weights ÷ bandwidth = 4.8 ms |
| H100 ridge point | 295 FLOPs per byte |
| KV per token, Llama 3.1 8B | 128 KiB |
| KV pool on one H100 | 52 GB, about 397,000 tokens |
| Step time with a full pool | 20.3 ms |
| Cache outweighs weights after | 122,000 cached tokens |

**Next:** 01 · Architecture, on how a serving engine turns these constraints into a scheduler, a KV-cache manager and workers.
