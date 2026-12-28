# Mixture of experts: many small MLPs across many GPUs

Qwen3-30B-A3B stores 30.5 billion parameters and uses 3.4 billion of them for one token. On one H100 its weights leave room for only 28 chats. Split the weights over four H100s and 858 chats fit, because each GPU then holds a quarter of them and gives the rest of its memory to KV.

Our view:

- **An MoE saves arithmetic at every batch size, but it saves memory reads only in small batches.** One chat reads 11% of the weights per step. With 32 chats, a step reads 88% of them.
- **The number of KV heads decides how to split the model.** This one has 4. On up to four GPUs we start with tensor parallelism, which cuts every matrix. With 128 chats its step takes 7.8 ms, against 8.4 ms when each GPU holds whole experts. On eight GPUs whole experts are faster above about 90 chats, and almost twice as many chats fit.
- **In decode, the number of message rounds costs more than the bytes.** Each step has 96 rounds, so the delay per round decides whether a second server is acceptable.
- **Every data-parallel GPU has a private KV cache.** Send a chat's next message to the GPU that already holds its history, unless the queue there costs more than the prefill it saves.

We calculated the numbers below from model shapes and hardware specifications and did not measure them. Times are lower bounds, as in [Foundations](00_foundations.md).

---

## 1. The reference setup

A **mixture of experts (MoE)** replaces the one large MLP in each layer with many small ones, the **experts**, and a router that picks a few of them for each token. A **dense** model, such as Llama 3.1 8B, runs its whole MLP for every token.

| Quantity | Value | Source or arithmetic |
|---|---|---|
| Model | Qwen3-30B-A3B in BF16 | 48 layers, hidden size 2,048, 32 query heads, 4 KV heads, head size 128 ([config.json](https://huggingface.co/Qwen/Qwen3-30B-A3B/blob/main/config.json)) |
| Experts | 128 per layer, 8 picked per token | MLP width 768 each |
| Weights | 61.1 GB | 58.0 GB of experts + 3.1 GB of everything else |
| KV per token | 96 KiB | 2 × 48 layers × 4 heads × 128 × 2 bytes |
| One chat | 2,250 tokens on average, 2,500 at peak | 221 MB on average, 246 MB at peak |
| Links between GPUs | 400 GB/s and 10 µs per round inside a server | our assumption. The [H100 page](https://www.nvidia.com/en-us/data-center/h100/) lists 900 GB/s of NVLink, both directions added |
| Links between servers | 50 GB/s and 50 µs per round | our assumption, one 400 Gb/s network card per GPU |

**NVLink** is the direct connection between the GPUs of one server. A **round** is one exchange in which all GPUs take part.

---

## 2. One layer: a router and 128 experts

The router is a matrix that turns the token's 2,048 numbers into 128 scores, one per expert. Softmax makes the scores positive with a sum of 1, and the layer keeps the best 8.

```mermaid
flowchart LR
  T["Token after attention<br/>2,048 numbers"] --> R["Router<br/>2,048 × 128<br/>0.26 M parameters"]
  R --> S["Softmax<br/>keep best 8 of 128<br/>rescale to sum 1"]
  S --> E1["Expert 17<br/>4.72 M parameters"]
  S --> E2["Expert 99<br/>4.72 M parameters"]
  S --> E3["6 more experts"]
  S -.->|"not run"| N["120 experts<br/>566 M parameters<br/>stored anyway"]
  E1 --> P["Weighted sum<br/>2,048 numbers"]
  E2 --> P
  E3 --> P
```

The dotted path shows the cost. Nobody knows which experts a token needs until the router has run, so all 128 must sit in memory.

One expert is a narrow version of the MLP in [A transformer by hand](08_transformer_by_hand.md), with three matrices of 2,048 × 768.

Over the whole model, the active and stored parameters are:

```math
\underbrace{1.54\ \text{B}}_{\text{not experts}}+48\times 8\times 4.72\ \text{M}=3.35\ \text{B active}\qquad\text{of}\qquad 30.53\ \text{B stored}
```

That ratio, **9.1**, is the most an MoE can save. The arithmetic on weights always falls by that much. Reads fall by that much only when one chat is running.

---

## 3. What the batch does to the saving

A step reads each expert once, however many tokens use it. So we need the number of different experts that a batch touches. If every expert is equally likely, one token misses a given expert with probability 120/128, which is 15/16. All $`B`$ tokens miss it with probability $`(15/16)^B`$, so the expected number of experts read is:

```math
E(B)=128\left(1-\left(\tfrac{15}{16}\right)^{B}\right)
```

![Weights read per decode step as the batch grows](diagrams/12_experts_read.svg)

In the fourth row, 8 chats already read 43% of the weights. From 64 chats on, a step reads almost all of them. Real routers prefer some experts, so real batches touch fewer.

Reads and arithmetic behave differently:

| Chats | Read, MoE | Read, dense 30.5B | Arithmetic, MoE | Arithmetic, dense 30.5B |
|---:|---:|---:|---:|---:|
| 1 | 2.1 ms | 18.3 ms | 0.01 ms | 0.06 ms |
| 8 | 8.4 ms | 18.8 ms | 0.05 ms | 0.5 ms |
| 32 | 18.2 ms | 20.3 ms | 0.2 ms | 2.0 ms |
| 128 | 26.7 ms | 26.7 ms | 0.9 ms | 7.9 ms |

Each row includes KV reads. The dense model is imaginary, with the same size and KV shape. The last rows need more memory than one H100 has.

1. **In a large decode batch, an MoE reads as much as a dense model of the same size.** Decode is limited by reads, so the step takes as long.
2. **The saving in arithmetic shows up in prefill.** At peak speed, a 2,000-token prompt needs 13.6 ms of weight arithmetic here and 123 ms in the dense model. Attention scores add 1.6 ms to both.
3. **Each expert sees few tokens.** With 128 chats an expert gets 8 tokens on average, against 128 for a dense MLP.

A matrix of only 8 rows wastes most of a tile, as [Tiling](02_tiling.md) explains.

---

## 4. Four ways to use four GPUs

On one GPU, the memory budget from [Foundations](00_foundations.md#4-what-uses-the-vram) becomes:

```math
\underbrace{80\times0.9}_{72\ \text{usable}}-\underbrace{61.1}_{\text{weights}}-\underbrace{2}_{\text{activations}}-\underbrace{2}_{\text{overhead}}=6.9\ \text{GB of KV pool}
```

At 246 MB per peak chat that is **28 chats**. A step with 28 chats takes 17.2 ms and produces about 1,600 tokens per second, while the 8B model reaches 8,000 on the same GPU.

![What each GPU holds under the four kinds of parallelism](diagrams/12_four_ways.svg)

Compare GPU 0 in the four rows.

- **Tensor parallelism (TP)** cuts every matrix. Every GPU works on every token, so each layer has to add up partial results twice, after attention and after the experts.
- **Pipeline parallelism (PP)** cuts the list of layers. GPUs sit idle unless several batches are in flight.
- **Data parallelism (DP)** copies the whole model and splits the chats.
- **Expert parallelism (EP)** gives each GPU whole experts. Attention usually runs data-parallel beside it, so each GPU has all of attention and only its own chats. We call that pair **DP + EP**.

| 4 GPUs | Chats that fit | Sent per GPU and step, 128 chats | Step, 1 chat | Step, 128 chats |
|---|---:|---:|---:|---:|
| Tensor | 858 | 75.5 MB | 1.48 ms | 7.8 ms |
| Pipeline, 4 batches in flight | 858 | 0.5 MB | 2.1 ms | 18.2 ms |
| Data | 112 | 0 | 2.07 ms | does not fit |
| Expert + data | 820 | 37.7 MB | 2.42 ms | 8.4 ms |

Tensor parallelism leads on chats and on time here, although it sends twice the bytes. DP + EP has to store and read a full copy of attention on every GPU.

At eight GPUs the order changes. This model has only 4 KV heads, and an engine that splits them over 8 GPUs has to store each head twice, as [vLLM's Qwen3 MoE code](https://github.com/vllm-project/vllm/blob/main/vllm/model_executor/models/qwen3_moe.py) does. Tensor parallelism then fits 982 chats, and DP + EP fits 1,872.

### Why the chats grow faster than the GPUs

Any split of the weights gives memory back. Under DP + EP with $`N`$ GPUs, each holds the 3.1 GB that is not experts and $`58/N`$ GB of experts:

![Memory of one GPU as the experts are split over more GPUs](diagrams/12_memory.svg)

The orange part goes from 6.9 to 35.9 GB when you add one GPU, so **twice the GPUs hold 10 times the chats**. The first GPU was nearly full of weights. Tensor parallelism jumps to 304 chats. From 4 to 8 GPUs, DP + EP gains 2.3 times.

---

## 5. One layer under DP + EP, step by step

Every chat has a **home GPU**. The engine picks it when the request arrives, and it keeps the chat's KV cache. Here are four GPUs with 32 experts each. For one token of a chat whose home is GPU 0, the router picked experts 3, 17, 35, 40, 61, 99, 101 and 127.

```mermaid
sequenceDiagram
  participant G0 as GPU 0 (home)<br/>experts 0-31
  participant G1 as GPU 1<br/>experts 32-63
  participant G2 as GPU 2<br/>experts 64-95
  participant G3 as GPU 3<br/>experts 96-127
  Note over G0: attention with the chat's own KV<br/>router picks 8 of 128
  Note over G0,G3: DISPATCH, round 1 of 2
  G0->>G1: token, 4 KiB
  G0->>G2: token, 4 KiB (not needed)
  G0->>G3: token, 4 KiB
  Note over G0: runs 3 and 17
  Note over G1: runs 35, 40, 61
  Note over G2: nothing for this token
  Note over G3: runs 99, 101, 127
  Note over G0,G3: COMBINE, round 2 of 2
  G1->>G0: weighted sum of its 3, 4 KiB
  G2->>G0: zeros, 4 KiB (not needed)
  G3->>G0: weighted sum of its 3, 4 KiB
  Note over G0: add the parts, start the next layer
```

The other GPUs do the same for their own chats at the same moment.

- **Only the hidden state travels.** It has 2,048 numbers of 2 bytes, or 4 KiB. The KV cache never moves.
- **Each GPU sends back one vector per token**, the sum of its own experts' results.
- **All GPUs must finish before the next layer starts.** The slowest GPU sets the time of every layer.

A GPU without chats still has to take part, because its experts may be needed. vLLM runs [empty forward passes](https://docs.vllm.ai/en/latest/serving/data_parallel_deployment/) on such ranks. A **rank** is one data-parallel member, with its own scheduler and its own KV cache.

---

## 6. How many bytes, and how long

Take 128 chats on 8 GPUs. Each GPU is home to 16 of them and makes 16 tokens per step. If it copies each token to all 7 other GPUs:

```math
16\ \text{tokens}\times 7\ \text{copies}\times 4\ \text{KiB}\times 2\ \text{directions}\times 48\ \text{layers}=44\ \text{MB per GPU and step}
```

The time is the bytes divided by the bandwidth, plus one startup delay for each of the $`2\times48=96`$ rounds:

| 8 GPUs, 128 chats | Moving 44 MB | 96 startup delays | Total |
|---|---:|---:|---:|
| One server, NVLink | 0.11 ms | 0.96 ms | **1.1 ms** |
| Network, 400 Gb/s per GPU | 0.88 ms | 4.8 ms | **5.7 ms** |

Reading weights and KV takes 4.1 ms on each GPU, so the messages add a quarter on NVLink and more than double the step on a network. Most of the cost is the delay, so a faster cable would save little.

As a check on our network delay, [DeepEP's published table](https://github.com/deepseek-ai/DeepEP/blob/v1.2.1/README.md) reports 173 µs for a dispatch and 314 µs for a combine across 64 GPUs with 400 Gb/s cards. The messages are 7.3 and 14.7 MB per GPU, which take 147 and 294 µs at 50 GB/s. The rest is 20 to 26 µs, and the same sum for 256 GPUs gives 47 to 66 µs. So 50 µs per round is plausible.

### In prefill, the bytes cost more than the delays

Now let every one of the 8 GPUs prefill a 2,000-token prompt in the same step. Each sends 5.5 GB, which takes **13.8 ms** on NVLink and **110 ms** on the network. The arithmetic takes about 26 ms at 58% of peak, the prefill speed that [Foundations](00_foundations.md#6-compute-bound-or-memory-bound) assumes. So **delay limits decode messages, and bandwidth limits prefill messages**.

Both engines can split the batch in two and run one half while the other half's messages travel. In vLLM this is dual batch overlap, which [needs a DeepEP backend](https://docs.vllm.ai/en/latest/design/dbo/). In SGLang it is [two-batch overlap](https://docs.sglang.io/docs/advanced_features/expert_parallelism).

---

## 7. Send to every GPU, or only where needed

Some of those copies are not needed. The alternative is to send a token only to the GPUs that hold one of its 8 experts. With 4 GPUs, each holds 32 experts. A GPU is not needed when all 8 picks come from the other 96:

```math
P(\text{not needed})=\frac{\binom{96}{8}}{\binom{128}{8}}=0.093\qquad\Rightarrow\qquad 3\times(1-0.093)=2.72\ \text{copies}
```

A third way sends one copy per picked expert, even if two share a GPU. On average $`8(N-1)/N`$ of the 8 are elsewhere.

| GPUs | To every GPU | One per needed GPU | One per picked expert |
|---:|---:|---:|---:|
| 4 | 3 copies, 38 MB | 2.72, 34 MB | 6.0, 75 MB |
| 8 | 7 copies, 44 MB | 4.67, 29 MB | 7.0, 44 MB |
| 16 | 15 copies, 47 MB | 6.18, 19 MB | 7.5, 24 MB |

The megabytes are per GPU and step, with 128 chats in total. On 4 GPUs, targeted sending saves 9%. At 16 it saves 59%, because a token can never need more than 8 GPUs.

In decode on NVLink this saves little time, because the 96 delays remain. In the 8-GPU prefill above it cuts the messages from 110 to 73 ms on the network. **Targeted sending is worth setting up for wide groups and for prefill.** The setting is called the all-to-all backend.

- **vLLM.** The default `--all2all-backend` is `auto` in the [current docs](https://docs.vllm.ai/en/latest/serving/expert_parallel_deployment/). On H100 servers it picks `allgather_reducescatter`, which sends to every GPU.
- **SGLang.** `--moe-a2a-backend` is `none` by default, which [the docs](https://docs.sglang.io/docs/advanced_features/expert_parallelism) describe as all-reduce or all-gather.
- **DeepEP** has two modes. In version 1.2.1, the [high-throughput kernel](https://github.com/deepseek-ai/DeepEP/blob/v1.2.1/csrc/kernels/intranode.cu) sends one copy per needed GPU, and the [low-latency kernel](https://github.com/deepseek-ai/DeepEP/blob/v1.2.1/csrc/kernels/internode_ll.cu) sends one per picked expert. The second sends more bytes to save delay, which suits decode.

---

## 8. When some experts are popular

Routers do not spread tokens evenly. As a small example, take 8 experts, 4 GPUs and 256 visits. A **visit** is one token going to one expert.

![Expert visits per GPU under three placements](diagrams/12_load.svg)

The router makes the same choices in all three panels.

1. **In number order**, GPU 0 gets both hot experts and 1.75 times the average work.
2. **Pairing hot with cold** brings the busiest GPU down to 1.19 times. With two experts per GPU it cannot go lower, because the smallest partner for E0 has 16 visits.
3. **Extra copies** of the four hottest experts split their visits, and every GPU gets 64. One extra expert per GPU in every layer takes 453 MB, less than two peak chats.

An **expert parallel load balancer (EPLB)** makes these changes. It counts visits per layer, computes a new placement and moves expert weights between GPUs. It repeats this as traffic changes. Tensor parallelism needs none, because every GPU holds a slice of every expert.

### When the imbalance costs time

A GPU reads an expert once, whether it gets 5 visits or 50. Each visit does 2 FLOPs per parameter, and each parameter is 2 bytes to read. So arithmetic takes over from reading only above about **295 visits per expert**, the H100 ridge point. At the 58% of peak we assume for prefill, that falls to about 170.

| 4 GPUs | Visits per expert | Expert work per GPU | Cost of 1.75 × imbalance |
|---|---:|---|---:|
| Decode, 128 chats | 8 | reading 4.3 ms, arithmetic 0.12 ms | about none |
| Prefill, 2,000 tokens on each GPU | 500 | reading 4.3 ms, arithmetic 12.5 ms | **9.4 ms per step, on all GPUs** |

So balance prefill and very large decode batches first. Real kernels can lose time earlier. In SGLang's published [decode test with DeepSeek](https://www.lmsys.org/blog/2025-05-05-large-scale-ep/), throughput followed the balance between experts closely.

---

## 9. Tensor parallelism or DP + EP

Both layouts exchange messages twice per layer. We charge one startup delay for each exchange, so both pay for 96 rounds. This favours tensor parallelism, because its all-reduce first adds up the shares and then hands out the sums. If an all-reduce takes 15 µs to start and the other exchanges take 10, the two layouts are equal at about 280 chats on four GPUs and 35 on eight. At 20 µs, DP + EP is always faster. Measure both delays on your server. The layouts differ in three amounts, here for one GPU out of $`N`$:

| Per GPU and step | Tensor parallel | DP + EP | Favours |
|---|---|---|---|
| Weights that are not experts, 3.1 GB | $`1/N`$ of them | all of them | tensor parallel, by a fixed time |
| KV of all chats | $`1/N`$, but never less than 1/4 | $`1/N`$ | DP + EP above 4 GPUs, more with every chat |
| Bytes sent | 2 × | 1 × | DP + EP, more with every chat |

The fixed gain and the costs per chat balance at some number of chats:

- **Four GPUs.** Tensor parallelism reads 2.3 GB less per GPU, which saves 0.69 ms. Its extra traffic costs 0.74 µs per chat. The two are equal at about 940 chats, and only 858 fit, so with equal delays decode never flips.
- **Eight GPUs.** The saving is 0.81 ms. Every chat now costs 8.3 µs of repeated KV reads and 0.9 µs of extra traffic. The two are equal at about **88 chats**.

![Decode step time against chats for both layouts on four and eight GPUs](diagrams/12_flip.svg)

On the left the lines meet only when the pool is full. On the right they cross early and move apart.

Prefill also counts. On four GPUs, tensor parallelism spends 1.5 ms more on messages for each 2,000-token prompt. With 500 tokens of output per chat, the layouts are then equal at about 190 chats, or at about 490 if the store's 1,536 shared tokens are cached. The difference stays small. With 820 chats and nothing cached, tensor parallelism takes about 7% more GPU time per chat.

**So we start with tensor parallelism on up to four GPUs, and with DP + EP on more.** On four GPUs the times are close, so other properties decide. Tensor parallelism has one KV cache, needs no expert balancing and divides a long prompt over all GPUs. It also cuts each expert, already only 768 wide, into slices of 192, which may use the GPU poorly. Our model leaves that out, so test both layouts if you run several hundred chats.

An eight-GPU server can also run two tensor-parallel groups of four. DP + EP is faster than that from about 26 chats. With 256 chats the step takes 7.8 ms in two groups and 6.4 ms under DP + EP.

### One chat alone

![One decode step for a single chat on one and four GPUs](diagrams/12_one_chat.svg)

- **Blue does not shrink under DP + EP.** Only the home GPU runs attention and reads the KV. Even with free messages, one chat could not run more than 2.1 times faster.
- **Green shrinks by less than four.** The busiest GPU holds 3.5 of the 8 picks on average.
- **Orange is new.** It costs 0.96 ms and saves 0.61 ms, so the chat is **17% slower under DP + EP than on one GPU**.

DP + EP would break even at 6 µs per round. Tensor parallelism also divides the blue part, so it breaks even at 16 µs. Above that, one GPU is faster. Our 10 µs is an assumption, so first measure an all-reduce, the exchange that adds up partial results, on your server.

---

## 10. Every rank has its own cache

A tensor-parallel group has one KV cache. DP + EP has one per rank, and so do separate copies or groups, which we also call ranks here. Take the store assistant on 4 ranks. A customer has a 2,500-token history and sends 100 new tokens. The first 1,536 tokens of the history are the shop's policies, which every chat shares.

```mermaid
flowchart LR
  M["2,600-token<br/>message<br/>home: rank 2"] --> Q{"Is home's extra<br/>queue longer than<br/>the prefill saved?"}
  Q -->|"no"| H["Rank 2, home<br/>2,496 tokens cached<br/>104 to prefill"]
  Q -->|"yes"| A["Another rank<br/>1,536 shared tokens cached<br/>1,064 to prefill"]
  M -.-> L["Balancer that<br/>ignores the cache"]
  L -.->|"1 time in 4"| H2["Rank 2<br/>104 to prefill"]
  L -.->|"3 times in 4"| A2["Rank 0, 1 or 3<br/>1,064 to prefill"]
```

Compare the tokens to prefill at the end of each path. Rank 2 reuses whole 16-token blocks, so 2,496 of the 2,500 tokens count. [vLLM architecture](01_vllm_architecture.md) and [SGLang architecture](03_sglang_architecture.md) explain how each engine finds them.

- **The shared prefix does not need routing.** Each rank keeps its own copy for 151 MB.
- **The private history does.** A balancer that ignores the cache finds it 1 time in $`N`$, so adding ranks lowers the hit rate without any error.
- **The saving grows faster than the history.** The weights take about 11.6 µs per token at 58% of peak. Attention scores add about 1.4 µs for every 1,000 tokens already in the context, as [Foundations](00_foundations.md#6-compute-bound-or-memory-bound) explains. Going home saves about 14 ms here. For an agent with a 30,000-token history it saves about 0.9 s, two thirds of it in attention scores. That is also the longest extra queue to accept.

What the engines do today:

| | vLLM | SGLang |
|---|---|---|
| Built-in choice of rank | by [running and waiting requests](https://docs.vllm.ai/en/latest/serving/data_parallel_deployment/), without looking for the prefix | [round robin, or fewest requests or tokens](https://docs.sglang.io/docs/advanced_features/server_arguments), without looking for the prefix |
| Name the rank yourself | header [`X-data-parallel-rank`](https://github.com/vllm-project/vllm/blob/main/vllm/entrypoints/serve/engine/serving.py) | [the same header](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/entrypoints/openai/serving_base.py) |
| Let a router choose | give each rank its own port with `--data-parallel-rank` | [`sgl-router`](https://docs.sglang.io/docs/advanced_features/dp_dpa_router_guide) with `--policy cache_aware` |

Set the header in your own gateway, not in the client. [Serving with SGLang](05_serving_with_sglang.md) covers what else breaks a prefix.

---

## 11. Choosing, and the flags

```mermaid
flowchart TD
  A{"Does a dense model<br/>pass your quality tests?"} -->|"yes, and few chats"| D["Dense, one GPU<br/>add copies for more chats"]
  A -->|"no, or many chats"| B{"More GPUs in one group<br/>than KV heads?<br/>(4 in this model)"}
  B -->|"no"| T["Tensor parallel<br/>on 4 GPUs: 858 chats<br/>7.8 ms with 128 chats"]
  B -->|"yes"| C{"More than about<br/>90 chats at once?"}
  C -->|"no"| T2["Tensor parallel<br/>on all 8: 4.4 ms with 64 chats<br/>on 4 only: 6.6 ms, half the cost"]
  C -->|"yes"| S{"Does the group fit<br/>in one server?"}
  S -->|"yes"| E["DP + EP<br/>on 8 GPUs: 1,872 chats<br/>5.2 ms with 128 chats"]
  S -->|"no"| W["DP + EP across servers<br/>DeepEP, overlap, EPLB"]
```

The number of KV heads is in the model's config file.

| Situation | We would choose | Reason |
|---|---|---|
| One user, lowest latency | MoE, tensor parallel on 4 GPUs | 1.48 ms per step, if a round takes less than 16 µs |
| Up to 858 chats | MoE, tensor parallel on 4 GPUs | decode is as fast or faster if an all-reduce starts as quickly as the other exchanges, with one cache and no balancing |
| Hundreds of chats, prompts not cached | test both layouts on 4 GPUs | DP + EP sends half the bytes in prefill |
| More than 858 chats | MoE, DP + EP on 8 GPUs | tensor parallelism stores and reads the KV heads twice |

The two layouts in both engines:

```bash
# 4 H100s, tensor parallel
vllm serve Qwen/Qwen3-30B-A3B --tensor-parallel-size 4
sglang serve --model-path Qwen/Qwen3-30B-A3B --tp-size 4

# 8 H100s in one server, DP + EP: 8 ranks, attention copied, experts split
vllm serve Qwen/Qwen3-30B-A3B --data-parallel-size 8 --enable-expert-parallel \
  --enable-eplb --eplb-config '{"num_redundant_experts":8}'
sglang serve --model-path Qwen/Qwen3-30B-A3B --tp-size 8 --attn-dp-size 8 --ep-size 8 \
  --enable-eplb --ep-num-redundant-experts 8
```

From the current docs:

- **vLLM needs both flags.** With `--data-parallel-size 8` alone, an MoE's experts are [split by tensor parallelism](https://docs.vllm.ai/en/latest/serving/expert_parallel_deployment/) across the ranks.
- **`--dp-size` means something else in SGLang.** It makes [full copies of the model](https://docs.sglang.io/docs/advanced_features/dp_dpa_router_guide). `--attn-dp-size` splits only attention's chats.
- **EPLB is off by default in both.** When it is on, vLLM looks at the last 1,000 steps and rebalances every 3,000. SGLang rebalances every 1,000 iterations.

---

## 12. Using these numbers

### Is a 30B MoE more expensive per token than a dense 8B?

It depends on the load. For decode only, with tensor parallelism, at USD 2.50 per GPU hour:

| Load | MoE | Dense 8B on one GPU |
|---|---:|---:|
| 30 chats | 2 GPUs, 3,050 tokens/s, USD 0.46 per million | 4,040 tokens/s, USD 0.17 per million |
| Full pool | 4 GPUs with 858 chats, 41,000 tokens/s, USD 0.068 per million | 176 chats, 8,683 tokens/s, USD 0.080 per million |

With 30 chats the MoE costs 2.7 times as much. At full load it is cheaper, because its KV is smaller per token and a big batch shares the weights. Measure your load before you choose, as in [Benchmarking](06_benchmarking.md).

### FP8 on one GPU, or BF16 on two?

They hold the same number of chats per GPU. FP8 halves the weights to 30.5 GB and leaves a 37.5 GB pool, which is **152 chats** on one GPU. Two GPUs in BF16 with tensor parallelism hold 304, or 152 each. FP8 also avoids the messages, so try it first and check answer quality, as [Quantization](11_quantization.md) describes.

### We have two servers with four GPUs each. One group of eight, or two of four?

Two groups of four, for this model. With 128 chats:

- **One DP + EP group of eight** sends 4 of its 7 copies over the network. That adds 0.5 ms of data and 4.8 ms of delay to 4.1 ms of reading. A step takes 9.4 ms, which is about 13,600 tokens per second.
- **Two tensor-parallel groups of four** run 64 chats each. A step takes 6.6 ms, which is about 19,400 tokens per second together.

The single group fits 1,872 chats against 1,716, which rarely makes up for it. A model that does not fit in one server needs the large group and the DeepEP kernels.

### One customer pasted a 30,000-token document. Why did everybody's P99 ITL rise?

Under DP + EP, all ranks run in lockstep. With 8 ranks and 2,048 prompt tokens per step, the prefill takes 15 steps. In each one, the home GPU spends about 6.4 ms on attention's matrices, and each GPU spends 1.6 ms on experts.

Attention scores take longer. Each new token is compared with every earlier one, so this work grows from 3 ms in the first step to 77 ms in the last full one. The decode step grows from 5.2 ms to about 16 ms at the start and about 90 ms at the end. The home GPU's messages can add up to 14 ms. Seven GPUs wait for the home GPU. Tensor parallelism on four GPUs would divide the attention work by four.

A smaller token budget shortens each pause, as in [vLLM performance](07_vllm_performance.md).

---

## 13. A calculator

This reproduces the memory, traffic and step times above for both layouts. Change `experts`, `width`, `kv_heads` and `rest` for another model.

```python
def moe(split, gpus, chats, experts=128, pick=8, hidden=2048, width=768, layers=48,
        kv_heads=4, rest=3.082e9, bw=3.35e12, link=400e9, delay=10e-6):
    all_experts = 3 * hidden * width * 2 * experts * layers   # bytes, BF16
    kv_tok = 2 * layers * kv_heads * 128 * 2
    used = 1 - (1 - pick / experts) ** chats                  # share of experts read
    sent = chats / gpus * (gpus - 1) * hidden * 2 * 2 * layers
    if split == "tp":                                         # cut every matrix
        rest, sent = rest / gpus, 2 * sent
        kv_share = max(1 / gpus, 1 / kv_heads)                # a KV head is never cut
        fit = int((68e9 - rest - all_experts / gpus) / (2500 * kv_tok * kv_share))
    else:                                                     # DP + EP
        kv_share = 1 / gpus
        fit = int((68e9 - rest - all_experts / gpus) / (2500 * kv_tok)) * gpus
    read = rest + used * all_experts / gpus + chats * kv_share * 2250 * kv_tok
    msg = sent / link + 2 * layers * delay if gpus > 1 else 0
    step = read / bw + msg
    return (f"{split} {gpus} GPUs {chats} chats: fit {fit}, sent {sent / 1e6:.1f} MB, "
            f"messages {msg * 1e3:.2f} ms, step {step * 1e3:.1f} ms, {chats / step:.0f} tok/s")

for b in (1, 8, 32, 128):
    print(b, "chats read", round(128 * (1 - (15 / 16) ** b), 1), "of 128 experts")
print(moe("ep", 1, 28))
print(moe("tp", 2, 30))
for gpus, chats in ((4, 128), (4, 820), (8, 64), (8, 128), (8, 256)):
    print(moe("tp", gpus, chats))
    print(moe("ep", gpus, chats))
print("network:", moe("ep", 8, 128, link=50e9, delay=50e-6))
```

The step time leaves out arithmetic and uneven expert load. For a single chat under DP + EP it is too low, because that step waits for the GPU with the most picks.

### Numbers to remember

| Quantity | Value |
|---|---|
| Stored against active parameters, Qwen3-30B-A3B | 30.5 B and 3.35 B, 9.1 times |
| Chats that fit | 28 on 1 GPU, 858 on 4 (tensor parallel), 1,872 on 8 (DP + EP) |
| Step with 128 chats, tensor parallel against DP + EP | 7.8 and 8.4 ms on 4 GPUs, 5.6 and 5.2 ms on 8 (equal at about 88 chats) |
| Message rounds per step | 2 per layer, 96 in total |
| Messages per step, 8 GPUs | 1.1 ms on NVLink, 5.7 ms on a 400 Gb/s network |
| Visits per expert before imbalance costs time | about 170 to 295 |

### Where this connects

| Document | What it adds |
|---|---|
| [Foundations](00_foundations.md) | the read and arithmetic bounds, and the 72 GB budget |
| [vLLM architecture](01_vllm_architecture.md) | the scheduler that every rank runs a copy of |
| [Quantization](11_quantization.md) | the other way to shrink 61 GB of weights |

**Next:** this is the last document in the series. Go back to [Foundations](00_foundations.md) and recalculate its tables for your own model.
