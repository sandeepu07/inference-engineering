# vLLM architecture: a scheduler that refills every GPU step

Take one H100 and an 8B model. A server that reserves the maximum context for every chat and waits for the slowest chat in each batch writes about 2,700 tokens per second while decoding. vLLM can write about 8,000 on the same GPU, with the same weights and the same attention formula. The difference comes from bookkeeping on the CPU. Processing prompts lowers both figures, and section 7 shows by how much.

Our view:

- **The scheduler explains most of the speed.** About 60 times a second it decides which chats run, how many tokens each one gets and which memory blocks they use.
- **Paging increases the number of chats that fit.** Memory is handed out 16 tokens at a time instead of 8,192, so 157 chats fit where 48 did.
- **Continuous batching keeps those chats busy.** A finished chat is replaced at the next step, so the GPU does not read 16 GB of weights for empty slots.
- **Three limits control admission.** They are free blocks, tokens per step and chats per step. Raising one does nothing while another is full.

[Foundations](00_foundations.md) explains why decode is limited by memory bandwidth and why batching helps. This page explains the software that builds the batch. We calculated the numbers from published specifications and did not measure them. Facts about vLLM come from its documentation and from the source of version 0.36, checked in December 2026.

---

## 1. The reference setup

We use the model, GPU and assumptions from [Foundations](00_foundations.md#1-the-reference-setup).

| Quantity | Value |
|---|---|
| Model | Llama 3.1 8B in BF16, 16 GB of weights |
| GPU | 1 × H100, 3.35 TB/s, 989 TFLOPS |
| KV per token | 128 KiB |
| KV pool | 52 GB, about 397,000 tokens |
| One chat | 2,000 tokens in, 500 out, so 2,250 on average while answering and 2,500 at the end |
| Prefill speed | 55 ms per 2,000 tokens, or 27.5 µs per token. This is an assumption, a little under 60% of peak. |

The running example is a support assistant for an online store. Every prompt starts with the same 1,536 tokens of instructions and return policy. The remaining 464 tokens are the shopper's order details and question.

---

## 2. The parts of the engine

vLLM splits the work into three roles, and each role owns its own data.

```mermaid
flowchart LR
  U["Shopper's app"] <-->|"HTTP, JSON"| T
  T["<b>API server</b> · CPU<br/>HTTP connections<br/>chat template<br/>tokenize, detokenize"]
  S["<b>Engine core</b> · CPU<br/>waiting and running queues<br/>block pool, block tables<br/>prefix table"]
  R["<b>GPU worker</b> · one per GPU<br/>weights and KV tensors<br/>model runner, sampler"]
  T -->|"token IDs<br/>about 8 KB per prompt"| S
  S -->|"prompt token IDs once,<br/>then token counts<br/>and new block IDs"| R
  R -->|"one token ID<br/>per chat"| S
  S -->|"new token IDs"| T
```

- **The API server** turns text into token IDs and token IDs back into text. It talks to the engine core over ZeroMQ, a library for passing messages between processes. A long prompt that takes a while to tokenize does not hold up the scheduler, because the scheduler runs in another process.
- **The engine core** runs the scheduler and the KV-cache manager. The scheduler never touches a weight or a K or V value.
- **The GPU worker** holds the tensors and runs the forward pass. The model runner is Python code that uses PyTorch to launch **kernels**, which are programs that run on the GPU. The sampler picks each token on the GPU, so 128,256 scores per chat stay there and one ID comes back.

The messages between these parts are kilobytes of integers. The weights and the KV cache stay in VRAM.

The API server and the engine core are separate processes. With several GPUs, each worker is a separate process too. With one GPU, as in our setup, vLLM by default runs the worker inside the engine core process, so you will see two processes and not three. The roles are the same.

A script that uses vLLM's `LLM` class skips the HTTP server and uses the same scheduler. The [architecture overview](https://docs.vllm.ai/en/stable/design/arch_overview/) lists the processes for larger deployments. With four GPUs, for example, there is one API server, one engine core and four workers.

### The four structures the scheduler edits

| Structure | What it holds | Size in our example |
|---|---|---|
| **Request** | the chat's token IDs, and how many of them already have K and V | 128 running, plus the queue |
| **Block table**, one per chat | entry $`i`$ is the GPU block that holds tokens $`16i+1`$ to $`16i+16`$ | 157 entries for 2,500 tokens |
| **Block pool** | for each block, how many chats use it, its hash and its place in the free queue | 24,795 blocks |
| **Prefix table** | a map from a hash to the block that holds that exact text after that exact prefix | at most one entry per full block |

One process owns all four, so the scheduler needs no locks. The GPU works concurrently, and it may still be writing into a block when the scheduler frees it. vLLM can give that block to another chat at once, because the GPU runs steps in order and the old step's writes finish before the new step's begin. It delays the reuse only when something outside that order may write to the block, such as a KV transfer from another machine.

---

## 3. One request from start to finish

The assistant has 127 chats answering when a new prompt of 2,000 tokens arrives. Nothing is cached yet, and each step may process at most 2,048 tokens.

```mermaid
sequenceDiagram
  participant U as Shopper
  participant A as API server (CPU)
  participant S as Scheduler and KV manager (CPU)
  participant G as GPU worker
  U->>A: POST /v1/chat/completions
  Note over A: apply chat template, tokenize to 2,000 IDs
  A->>S: token IDs, join the waiting queue
  Note over S: hash the prompt blocks, look for matches (none)
  S->>G: step N: 127 decodes + prompt tokens 1 to 1,921
  Note over G: about 56 ms, fills 120 blocks and part of another
  G-->>S: 127 tokens (the new chat has none yet)
  S->>G: step N+1: 127 decodes + prompt tokens 1,922 to 2,000
  G-->>S: 128 tokens, including the new chat's first
  S->>A: token ID
  A-->>U: first word appears
  loop 499 more steps, about 16 ms each
    S->>G: plan of one token per chat, any new block IDs
    G-->>S: next tokens
    S->>A: token ID
    A-->>U: more text
  end
  Note over S: 157 blocks return to the free queue
```

TTFT is 56 + 16 = 72 ms plus any wait in the queue. The other 499 tokens take about 8 seconds. The prompt was split because 127 of the 2,048 tokens were already promised to running chats. Section 7 explains that split.

---

## 4. The step loop

The engine repeats four stages for as long as it has work:

```mermaid
flowchart LR
  A["<b>1 Schedule</b> · CPU<br/>running chats first,<br/>then waiting prompts"] --> B["<b>2 Allocate</b> · CPU<br/>look up prefixes,<br/>take free blocks"]
  B --> C["<b>3 Run</b> · GPU<br/>one forward pass,<br/>about 16 ms in decode"]
  C --> D["<b>4 Update</b> · CPU<br/>append tokens,<br/>free finished chats"]
  D -->|"about 60 times a second"| A
```

The scheduler has no separate prefill and decode modes. For each chat it compares two numbers, the tokens the chat has and the tokens that already have K and V. The difference is the work left:

| Chat | Tokens | With K and V | Work left | We call it |
|---|---:|---:|---:|---|
| New prompt | 2,000 | 0 | 2,000 | prefill |
| Same prompt one step later | 2,000 | 1,921 | 79 | prefill, second chunk |
| Answering | 2,241 | 2,240 | 1 | decode |
| Returning after losing its cache | 2,003 | 0 | 2,003 | recompute |

The [scheduler documentation](https://docs.vllm.ai/en/stable/design/arch_overview/#scheduler) describes the same rule, "assigns it tokens to close the gap". One rule covers chunked prefill, prefix caching and recovery after preemption.

### The order of decisions

Running chats are served first. Waiting chats get what is left.

```mermaid
flowchart TB
  A["Start of step<br/>budget 2,048 tokens"] --> B["Next running chat"]
  B --> C{"Does it need a block,<br/>and is none free?"}
  C -->|"yes"| P["Preempt the newest<br/>running chat"]
  P --> C
  C -->|"no"| D["Give it 1 token,<br/>or its next prompt chunk"]
  D -->|"more running chats"| B
  D -->|"all served"| F{"Budget left, fewer than<br/>max chats, and nobody<br/>preempted this step?"}
  F -->|"yes"| H{"Do enough free blocks exist<br/>for the whole prompt?"}
  H -->|"yes: admit"| F
  H -->|"no"| Z["Launch the step"]
  F -->|"no, or queue empty"| Z
```

The two lower diamonds contain the three limits on admission:

| Limit | vLLM setting | What it protects |
|---|---|---|
| Tokens per step | `max_num_batched_tokens` | the gap between tokens for chats that are answering |
| Chats per step | `max_num_seqs` | the step time, because every chat adds KV to read |
| Free blocks | set by VRAM and `gpu_memory_utilization` | memory. The whole prompt must fit before a chat is admitted. |

### One flat batch

The GPU receives the step as one row of 2,048 tokens from 128 different chats. The MLP layers treat every token independently, so all the tokens can share one matrix multiply. Only attention looks at other tokens, and the block tables tell it which ones belong to the same chat.

```mermaid
flowchart LR
  subgraph I["Tokens in the step"]
    p0["position 0<br/>chat 1"]
    p1["positions 1 to 126<br/>chats 2 to 127"]
    p2["positions 127 to 2,047<br/>new prompt"]
  end
  subgraph M["What the worker keeps per chat"]
    m0["2,240 saved<br/>blocks 7, 12, 3 ..."]
    m1["126 more rows"]
    m2["0 saved<br/>blocks 4, 11, 20 ..."]
  end
  subgraph K["What attention may read"]
    k0[("chat 1's K and V")]
    k1[("each chat's own<br/>K and V")]
    k2[("earlier tokens of<br/>the new prompt")]
  end
  p0 --> m0 --> k0
  p1 --> m1 --> k1
  p2 --> m2 --> k2
```

Prompts of different lengths need no padding, because each row carries its own length.

---

## 5. Continuous batching

A decode step reads the 16 GB of weights once, however many chats share the read. An empty slot in the batch wastes its share of that read. Many static servers also keep padding the finished chat, so they still read its KV.

**Static batching** picks a set of chats and runs them until the last one finishes. If the longest answer is twice the average, half of the slots are empty over the life of the batch. **Continuous batching** picks the set again at every step.

![Static and continuous batching over time](diagrams/01_batching.svg)

Here is what each change is worth on our GPU. The static row assumes that half of the slots are finished chats that the server still pads. Every row counts decode only.

| Server | Bytes per step | Step time | Tokens/s | Compared with row 1 |
|---|---:|---:|---:|---:|
| 48 chats reserved, static | 30.2 GB | 9.0 ms | 2,670 | 1× |
| 48 chats reserved, continuous | 30.2 GB | 9.0 ms | 5,330 | 2.0× |
| 128 chats paged, continuous | 53.7 GB | 16.0 ms | 7,980 | 3.0× |
| 157 chats paged, continuous | 62.3 GB | 18.6 ms | 8,440 | 3.2× |

Continuous batching gives the first 2×. A static server that skips the KV of finished chats would write about 3,480 tokens/s, and the gain would then be 1.5×. Paging gives the rest, because it lets more chats into the batch.

The PagedAttention paper reports [2 to 4 times the throughput](https://arxiv.org/pdf/2309.06180) of earlier systems at similar latency. One of those systems, Orca, already used continuous batching. The fair comparison is our step from row 2 to row 4, which is 1.6×. The gain depends on how much of each reservation goes unused.

Going from 128 to 157 chats adds 6% to throughput and 16% to every shopper's wait between tokens. Beyond 128 chats the KV cache is already most of the bytes read, so each extra chat has less of the weight read to share.

**Continuous batching shortens the queue as well.** In the first row the longest answer takes about 1,000 steps, or 9 seconds. A shopper who arrives at a random moment waits 4.5 seconds on average for the batch to end. With continuous batching and 48 chats, one chat finishes about every 10 steps and its slot is refilled at the next step. The next shopper in line usually waits about 0.1 seconds or less.

---

## 6. Paged KV memory

A server does not know how long an answer will be. If each chat's KV cache must be one contiguous range, the server has to reserve the maximum length when the chat starts:

```math
8{,}192\ \text{tokens}\times128\ \text{KiB}=1.07\ \text{GB per chat}
\qquad
\frac{52\ \text{GB}}{1.07\ \text{GB}}=48\ \text{chats}
```

Our chat ends at 2,500 tokens and uses 31% of its reservation. **PagedAttention** cuts the pool into equal blocks of 16 tokens and gives a chat its next block when the last one is full:

```math
16\times128\ \text{KiB}=2\ \text{MiB per block}
\qquad
\frac{52\times10^{9}}{2{,}097{,}152}=24{,}795\ \text{blocks}
\qquad
\left\lfloor\frac{24{,}795}{157}\right\rfloor=157\ \text{chats}
```

A chat of 2,500 tokens needs 157 blocks, and by coincidence 157 such chats fit. Foundations gives 158 because it divides bytes and does not round up to whole blocks.

![Reserved and paged KV memory](diagrams/01_reserve_vs_paged.svg)

Paging changes three kinds of waste:

- **Reserved memory that is never used** is gone, because nothing is reserved.
- **Gaps between chats that are too small to reuse** are gone, because every block is the same size and any free block will do.
- **The unfilled end of each chat's last block** remains. It averages 7.5 tokens, or 0.98 MB per chat. That is 0.33% of the chat.

The authors measured three configurations of Orca. They used 20% to 38% of their KV memory for real tokens, and vLLM used [96%](https://arxiv.org/pdf/2309.06180).

### Where a block lives in VRAM

"Block 11" is a row number. Each layer has its own KV table, and block 11 is the same row in all 32 of them. A row holds the K and V of 16 tokens side by side.

![One block as the same row in 32 layer tables](diagrams/01_block_layout.svg)

The attention kernel looks up each block number, finds the 64 KiB row and reads it. Blocks of one chat can be anywhere in the table. The reads inside a row stay sequential, so we expect scattered blocks to cost little bandwidth.

### Why 16 tokens

| Tokens per block | Average waste per chat | Share of the chat | Blocks in the pool | Table entries for 2,500 tokens |
|---:|---:|---:|---:|---:|
| 1 | 0 | 0% | 396,728 | 2,500 |
| **16** | **0.98 MB** | **0.33%** | **24,795** | **157** |
| 32 | 2.0 MB | 0.69% | 12,397 | 79 |
| 128 | 8.3 MB | 2.8% | 3,099 | 20 |
| 512 | 33.5 MB | 11.4% | 774 | 5 |

Small blocks make the tables long, and the CPU has to update them at every step. Large blocks waste memory. They also make prefix caching coarser, because only full blocks can be shared.

### How the pool gets its size

At startup vLLM loads the weights, runs warm-up passes, measures the memory that is still free, keeps a safety margin and turns the rest into blocks. The startup log prints the pool size in tokens and the number of maximum-length chats it holds. For our numbers that would be about 397,000 tokens and 48 chats, if the server starts with `--max-model-len 8192`. With the model's full 131,072 tokens it would report about 3.

We budget 90% of VRAM, as in Foundations. In current vLLM on CUDA, `gpu_memory_utilization` defaults to 1.0. Where vLLM falls back to an estimate instead of a measurement, the default is 0.92. The [tuning guide](https://docs.vllm.ai/en/stable/configuration/optimization/) has the rules. Read the startup log instead of assuming a figure.

---

## 7. Chunked prefill and the token budget

A decode step is limited by memory and leaves the arithmetic units mostly idle. A prefill is limited by arithmetic. vLLM runs both in the same step, so the prompt can use the idle arithmetic.

The **token budget**, `max_num_batched_tokens`, caps the tokens in one step. Running chats take one each. Waiting prompts share the rest, and a prompt that does not fit is split. That split is **chunked prefill**.

| Step | Running chats | New prompt | Total | What the new chat gets |
|---|---:|---:|---:|---|
| N | 127 | 1,921 | 2,048 | nothing yet, the prompt is unfinished |
| N+1 | 127 | 79 | 206 | its first token |
| N+2 | 127 | 1 | 128 | its second token |

![What sets the length of steps N-1, N and N+1](diagrams/01_step_mix.svg)

Step N reads about the same bytes as any other step, but it has to process 2,048 tokens:

```math
2{,}048\times27.5\ \mu\text{s}=56\ \text{ms of arithmetic}
\qquad\text{against}\qquad
\frac{53.5\ \text{GB}}{3.35\ \text{TB/s}}=16\ \text{ms of reading}
```

All 127 answering chats see one gap of 56 ms. Without chunking, a longer prompt would cause a longer gap. Suppose a shopper pastes an 8,000-token contract. Run whole, it stalls everyone for 220 ms. With a budget of 2,048 it takes four steps of 56 ms and one of 16 ms. The shopper waits 241 ms for the first token, and nobody else waits more than 56 ms at a time. These times leave out attention's own arithmetic, which adds about 3% to a 2,000-token prompt and 13% to this one.

### Choosing a budget

In 16 ms the GPU can process about 583 tokens at our prefill speed. The 128 decodes use 128 of them, so **about 455 prompt tokens fit into a decode step without making it longer**. Keeping 128 chats running takes slightly more than that. A new 2,000-token prompt must start every 500 / 128 steps, which is 512 prompt tokens per step.

| Budget | Longest step | Average step | Output tokens/s | TTFT without queueing |
|---:|---:|---:|---:|---:|
| 512 | 14 ms | 14 ms | 7,270, with about 102 chats | 70 ms |
| **640** | **18 ms** | **17.6 ms** | **7,270** | **70 ms** |
| 1,024 | 28 ms | 22 ms | 5,800 | 72 ms |
| 2,048 | 56 ms | 26 ms | 4,900 | 72 ms |
| 8,192 | 59 ms | 27 ms | 4,800 | 59 ms |

With a budget of 512 the server cannot keep 128 chats answering. It settles at about 102, with shorter steps and the same throughput. The other rows hold 128. Every row has a highest arrival rate, which is its tokens/s divided by 500. Above that rate the queue grows.

A small budget spreads the prompt over many steps and uses arithmetic that would otherwise be idle. A large budget does the same arithmetic in a few steps that are limited by compute, and the memory bandwidth goes unused during them. Foundations gets 4,250 tokens/s for this workload because it runs each prompt alone, between decode steps.

The table is a model with three simplifications:

- Reading and arithmetic overlap perfectly, so the longer one sets the step time.
- Prompts arrive evenly and one at a time.
- Steps have no fixed cost. Real steps do, and that favours larger budgets.

vLLM's own [advice](https://docs.vllm.ai/en/stable/configuration/optimization/) is about 2,048 for short gaps between tokens and more than 8,192 for throughput with small models on large GPUs. That conflicts with our throughput column. We use the table to see the direction of each effect, and we would measure before choosing a value.

If you set neither limit on an H100, `vllm serve` 0.36 uses the last row's budget of 8,192 tokens and allows 1,024 chats per step, not 128.

---

## 8. Prefix caching

Every prompt in our store starts with the same 1,536 tokens. Their K and V are identical for every chat, so computing them once is enough. The scheduler needs a quick way to recognise them.

A block's K and V depend on its own 16 tokens **and on every token before them**. After the first layer, each token's representation already contains information from the earlier tokens. The same question after different instructions therefore has different K and V, and reusing the wrong block would give wrong answers without any error.

vLLM puts that rule into a **chained hash**. A hash turns its input into a short fixed-size value, and the same input always gives the same value. Each block's hash includes the hash of the block before it:

```math
h_1=H(\text{tokens of block 1})\qquad h_i=H(h_{i-1},\ \text{tokens of block }i)
```

If $`h_3`$ matches, blocks 1, 2 and 3 all match. The scheduler looks up one hash per block and stops at the first miss.

```mermaid
flowchart LR
  subgraph A["Shoppers 1 and 2: same instructions"]
    a1["return policy v1<br/>h1"] --> a2["where is my order?<br/>h2 = H(h1, tokens)"]
  end
  subgraph B["Shopper 3: policy v2, same question"]
    b1["return policy v2<br/>g1"] --> b2["where is my order?<br/>g2 = H(g1, tokens)"]
  end
  a2 --> G1[("GPU blocks 45, 79<br/>stored once")]
  b2 --> G2[("GPU blocks 13, 81<br/>computed again")]
```

The [prefix caching design page](https://docs.vllm.ai/en/stable/design/prefix_caching/) adds details that matter in production:

- **Only full blocks are cached.** Shared text shorter than 16 tokens is never reused, and a match always rounds down to a multiple of 16.
- **Anything else that changes K and V goes into the hash**, such as a LoRA adapter or an image.
- **A cached prompt answers faster, which leaks information.** One customer could learn from the timing that another sent the same text. A `cache_salt` in the request keeps separate customers' blocks separate.

A prompt that was seen in full still needs some work. The engine must compute at least one token to get scores, and it reuses whole blocks. A repeat of a 2,000-token prompt reuses 1,984 tokens and computes 16.

### A cached block is also a free block

When a chat ends, its blocks go back to the free queue with their contents intact. They can be matched until the engine needs the space for something else.

```mermaid
flowchart LR
  F["<b>Empty</b>"] -->|"given to<br/>a chat"| A["<b>Filling</b><br/>1 to 15 tokens"]
  A -->|"16th token scheduled,<br/>hash recorded"| U["<b>Full, in use</b><br/>counts the chats<br/>that use it"]
  U -->|"last chat ends"| C["<b>Free and cached</b><br/>in the free queue,<br/>can still be matched"]
  C -->|"prefix match"| U
  C -->|"reaches the front:<br/>hash erased, reused"| A
```

The engine takes blocks from the front of the queue and returns full blocks at the back, so the least recently used text goes first. A part-filled block cannot be matched, so it returns to the front and is reused first. A finished chat returns its last block first, which means the end of a chat is overwritten before its instructions are. A block that a running chat is using is not in the queue, so it cannot be overwritten.

vLLM records a block's hash when it schedules the tokens that fill the block. Two shoppers whose prompts are admitted in the same step therefore already share the policy blocks. Two chats that **generate** identical text each keep their own copy, because the block table is append-only and vLLM does not merge copies while the chats run.

### What sharing does for the store

The 1,536 shared tokens fill 96 blocks. Each chat then needs 157 - 96 = 61 blocks of its own.

| | Without sharing | With sharing |
|---|---:|---:|
| Tokens to prefill per shopper | 2,000 | 464 |
| Prefill arithmetic per shopper | 55 ms | 12.8 ms |
| Chats that fit | 157 | (24,795 - 96) / 61 = **404** |
| Decode step with that many chats | 18.6 ms | **40 ms** |

Memory for 404 chats does not mean you should run 404. Every chat still reads all of its 2,250 tokens on every step, shared or not. Section 11 finds the number of chats to run.

---

## 9. Preemption

The scheduler admits a chat when its prompt fits. It does not set blocks aside for the answer. At the average length of 2,250 tokens a chat holds 141 blocks, so 175 chats fit. If they all grow to 2,500 tokens, only 157 do.

When a running chat needs a block and none is free, vLLM **preempts** the chat that was admitted last. It frees that chat's blocks and puts the chat at the front of the waiting queue.

```mermaid
flowchart LR
  I(["Tokenized"]) --> W["<b>Waiting</b>"]
  W -->|"admitted,<br/>blocks assigned"| P["<b>Prefilling</b><br/>one chunk per step"]
  P -->|"last chunk gives<br/>the first token"| D["<b>Decoding</b><br/>one token per step"]
  D -->|"end token or<br/>length limit"| F(["Finished,<br/>blocks freed"])
  D -->|"preempted: blocks<br/>freed, tokens kept"| W
  P -->|"preempted"| W
```

The chat keeps its token IDs, including the answer so far, so the shopper never sees text disappear. The next time it runs, its prompt and partial answer are prefilled together as one longer prompt.

Suppose one chat has written 499 tokens and another has written 3, and one of them must go:

| Preempt | Blocks freed now | Tokens to recompute, at most | GPU time |
|---|---:|---:|---:|
| The older chat, one token from the end | 157 | 2,499 | 69 ms |
| **The newer chat** | **126** | **2,003** | **55 ms** |

Preempting the newer chat is cheaper here. It also lets the older chat finish on the next step and free 157 blocks by itself. vLLM does not calculate any of this. Its default policy is first come, first served, so it takes the newest. That rule also means the oldest chat always makes progress.

**Why not copy the blocks to CPU memory?** At about 64 GB/s, the newer chat's 126 blocks take 4 ms each way, which looks better than 55 ms of prefill. vLLM's [tuning guide](https://docs.vllm.ai/en/stable/configuration/optimization/) says recomputing has lower overhead in the current engine. We see two further reasons to prefer it. It needs no second copy of the memory manager. The recompute also goes through chunked prefill and may find some of its blocks still cached, so part of the 55 ms disappears.

An occasional preemption is harmless. If `vllm:num_preemptions` keeps rising, the server admits more chats than it can finish. Lower `max_num_seqs` or give the pool more memory.

---

## 10. Async scheduling

Stages 1, 2 and 4 of the loop run on the CPU. If the CPU and GPU take turns, the GPU waits during every one of them. We assume 3 ms of CPU work per step.

![CPU and GPU taking turns, and overlapped](diagrams/01_overlap.svg)

**Async scheduling**, which is on by default for text generation, plans step $`n+1`$ while the GPU runs step $`n`$. The planner does not yet know which tokens step $`n`$ will produce, but it knows that each chat will get one. It reserves a position with a [placeholder](https://docs.vllm.ai/en/stable/design/arch_overview/#async-scheduling), and the real ID is filled in when step $`n`$ ends.

The planner cannot predict an end token. A chat that finishes in step $`n`$ may already have a place in step $`n+1`$, and that place is wasted. For our 500-token answers this is about 0.2% of the work. The planner can predict the length limit, so chats that stop there waste nothing.

Overlap hides the CPU work only while that work is shorter than the GPU step. A single chat on our setup has a GPU step of 4.9 ms, and a small model may take 1 ms. If the CPU needs 3 ms per step, a GPU with 1 ms of work is idle two thirds of the time even with overlap. When a small model shows low GPU use, check the CPU first.

---

## 11. Using this

### How many chats should the store run?

Sharing the policy text lets 404 chats fit, but the step would take 40 ms. Suppose we want a mean gap of at most 25 ms between tokens, or 40 tokens per second for each shopper.

```math
B=\frac{25\ \text{ms}\times3.35\ \text{TB/s}-16\ \text{GB}}{2{,}250\times128\ \text{KiB}}\approx 230\ \text{chats}
```

Now check the arithmetic. With 230 chats, a new prompt starts often enough to add 230 / 500 × 464 = 213 prompt tokens per step. Together with 230 decodes that is 443 tokens, or 12 ms. It fits inside the 25 ms spent on reading.

| | No prefix caching, 157 chats | Prefix caching, 230 chats |
|---|---:|---:|
| Time per step | 21.6 ms, limited by arithmetic | 25 ms, limited by memory |
| Output tokens/s | 7,270 | 9,200 |
| Most shoppers served per second | 14.5 | 18.4 |
| GPU cost per 1,000 shoppers at USD 2.50 an hour | USD 0.048 | USD 0.038 |

The first column assumes a token budget of about 790, the best case for that server. At a budget of 1,024 it would write about 6,400 tokens per second. The second column assumes that every prompt matches the cached policy.

Prefix caching raised throughput by 1.3×, which is less than the 2.6× more chats that fit. It cuts prefill work per shopper by 4.3×, so the first token arrives sooner. Those 230 chats do not fit at all without sharing.

**Treat 230 as the ceiling.** It uses 100% of the peak bandwidth, which no real server reaches, and at 18.4 shoppers a second the queue has no slack. At 80% of peak bandwidth the same formula gives about 170 chats. We would start a load test there:

```bash
vllm serve meta-llama/Llama-3.1-8B-Instruct \
  --max-model-len 8192 --max-num-seqs 170 --max-num-batched-tokens 900
```

A full step of 900 tokens takes 25 ms if reading and arithmetic overlap perfectly, and about 40 ms if the 730 prompt tokens add their own time. A whole 464-token prompt fits beside 170 decodes. [vLLM performance](07_vllm_performance.md#the-best-case-and-the-cautious-case) adds the reading and prefill times instead of overlapping them, and gets 178 chats for the same mean gap. Raise `--max-num-seqs` while the mean gap stays under 25 ms. Check P99 separately, because a step that carries a prompt is longer. If P99 must also stay under 25 ms, lower the token budget first. With 100 chats and a budget of 500, a full step takes 24.6 ms even if the times add. If you leave both settings out on an H100, the defaults allow 1,024 chats. The pool is then the only limit on chats, and the store can drift to 404 chats or more, with gaps of at least 40 ms and some preemption. Prefix caching and chunked prefill are already on by default.

### Where should the timestamp go?

At the end. If the prompt starts with "Today is 14 March, 10:32", the first block changes every minute, and every later block's hash changes with it. The store goes back from 464 to 2,000 tokens of prefill per shopper. Put the instructions first, then tool definitions, then examples, and put the time, the user's name and the question last. The same order helps coding agents, which resend a long history on every call and append only a little.

### One engine, two kinds of traffic

| | Voice assistant | Nightly product summaries |
|---|---|---|
| What matters | no audible gap between tokens | cost per million tokens |
| `max_num_batched_tokens` | small, so prompt chunks stay short | large, so fixed costs per step are shared |
| `max_num_seqs` | set from the gap you can accept | as many as the pool holds with few preemptions |
| Watch | P99 inter-token latency | tokens per second, preemptions |

Do not mix the two on one server if you can avoid it. The setting that suits one harms the other.

### The queue is growing. Which limit is it?

vLLM publishes [metrics](https://docs.vllm.ai/en/stable/usage/metrics/) for each limit. Look at them before changing a setting.

```mermaid
flowchart TB
  A["vllm:num_requests_waiting<br/>keeps growing"] --> B{"vllm:kv_cache_usage_perc<br/>near 1, or too few free blocks<br/>for the next prompt?"}
  B -->|"yes"| B1["<b>Blocks are the limit</b><br/>share prefixes, shorten context,<br/>quantize KV, add GPUs"]
  B -->|"no"| C{"vllm:num_requests_running<br/>at max_num_seqs?"}
  C -->|"yes"| C1["<b>Chats are the limit</b><br/>raise max_num_seqs if the<br/>token gap allows it,<br/>otherwise add GPUs"]
  C -->|"no"| D["<b>Tokens are the limit</b><br/>raise the prefix hit rate first,<br/>then test another budget,<br/>otherwise add GPUs"]
```

A larger budget is not always the fix. In the section 7 table, going from 640 to 2,048 lowers throughput. If throughput is already at its best and the queue still grows, shoppers arrive faster than the GPU can finish them. No setting fixes that, so add GPUs or limit arrivals.

Two readings are easy to get wrong:

- **Flat throughput does not prove that the GPU has run out of arithmetic.** If the pool holds 157 chats, sending 500 at once gives the throughput of 157. The rest wait in the queue.
- **Low arithmetic use is normal in decode.** In our 16 ms step the arithmetic takes 2 ms at the peak rate, or 3.5 ms at our prefill speed. A GPU with more TFLOPS would not help, and one with more memory bandwidth would.

---

## 12. A scheduler you can run

This is the CPU side of the engine without a model. It has the block pool, the chained hash, the token budget and preemption. The comments number the four stages of the loop.

<details>
<summary>Show the code (Python, no dependencies)</summary>

```python
from collections import OrderedDict, deque
from itertools import count
from math import ceil

BLOCK, ids = 16, count()

class Chat:
    def __init__(self, tokens, want):
        self.tokens, self.want = list(tokens), want    # want = answer tokens still to write
        self.computed, self.table = 0, []              # tokens with K and V; GPU block IDs

def chain(tokens):                                     # one hash per full block
    h = None
    for i in range(0, len(tokens) - BLOCK + 1, BLOCK):
        h = hash((h, tuple(tokens[i:i + BLOCK])))
        yield h

class Engine:
    def __init__(self, blocks=24_795, budget=2_048, max_chats=256):
        self.free = OrderedDict.fromkeys(range(blocks))    # head = first to be overwritten
        self.users, self.hash_of, self.cached = [0] * blocks, {}, {}
        self.budget, self.max_chats, self.preempted = budget, max_chats, 0
        self.waiting, self.running = deque(), []

    def grow(self, c, n):                              # blocks for n more tokens, or False
        need = max(0, ceil((c.computed + n) / BLOCK) - len(c.table))
        if need > len(self.free):
            return False
        for _ in range(need):
            b, _ = self.free.popitem(last=False)
            h = self.hash_of.pop(b, None)
            if self.cached.get(h) == b:                # the old content is lost here
                del self.cached[h]
            self.users[b] = 1
            c.table.append(b)
        return True

    def release(self, c):                              # last block first, hashes stay valid
        for b in reversed(c.table):
            self.users[b] -= 1
            if self.users[b] == 0:
                self.free[b] = None
                if b not in self.hash_of:              # part-filled: reuse it first
                    self.free.move_to_end(b, last=False)
        c.table, c.computed = [], 0

    def step(self):
        plan, left, short = {}, self.budget, False
        for c in list(self.running):                   # 1. running chats first
            if c not in self.running:
                continue                               # preempted earlier in this step
            n = min(len(c.tokens) - c.computed, left)
            while n and not self.grow(c, n):
                victim = self.running.pop()            # newest chat: gives up blocks, keeps tokens
                left += plan.pop(victim, 0)
                self.release(victim)
                self.waiting.appendleft(victim)
                self.preempted, short = self.preempted + 1, True
                if victim is c:
                    n = 0
            if n:
                plan[c], left = n, left - n
        while self.waiting and left and not short and len(self.running) < self.max_chats:
            c = self.waiting[0]                        # 2. then waiting chats
            for h in chain(c.tokens[:-1]):             # leave at least 1 token to compute
                if h not in self.cached:
                    break
                b = self.cached[h]
                self.free.pop(b, None)                 # in use again, cannot be overwritten
                self.users[b] += 1
                c.table.append(b)
            c.computed = len(c.table) * BLOCK
            rest = len(c.tokens) - c.computed
            if ceil(rest / BLOCK) > len(self.free):    # the whole prompt must fit
                self.release(c)
                break
            n = min(rest, left)
            self.grow(c, n)
            self.running.append(self.waiting.popleft())
            plan[c], left = n, left - n
        for c, n in plan.items():                      # 3. the GPU pass would run here
            c.computed += n
            for b, h in zip(c.table, chain(c.tokens[:c.computed])):    # 4. update
                self.hash_of[b] = h
                self.cached.setdefault(h, b)
            if c.computed == len(c.tokens):            # prompt finished: this token is real
                c.tokens.append(next(ids))
                c.want -= 1
                if c.want == 0:
                    self.running.remove(c)
                    self.release(c)
        return plan

def fresh(n):
    return [next(ids) for _ in range(n)]

e = Engine()                                           # a prompt arrives behind 127 chats
e.waiting.extend(Chat(fresh(1), 9_999) for _ in range(127))
e.step()
new = Chat(fresh(2_000), 500)
e.waiting.append(new)
print([e.step()[new] for _ in range(3)])               # [1921, 79, 1]

policy = fresh(1_536)                                  # two shoppers, same instructions
e, a, b = Engine(), Chat(policy + fresh(464), 500), Chat(policy + fresh(464), 500)
e.waiting.append(a)
e.step()
e.waiting.append(b)
print(e.step()[b])                                     # 464

for shared in ([], policy):                            # how many 2,500-token chats fit?
    e = Engine(budget=10**9, max_chats=10**9)
    e.waiting.append(Chat(shared + fresh(2_500 - len(shared)), 9_999))
    e.step()
    e.waiting.extend(Chat(shared + fresh(2_500 - len(shared)), 9_999) for _ in range(500))
    e.step()
    print(len(e.running))                              # 157, then 404

e = Engine(blocks=20)                                  # a pool too small for both chats
pair = [Chat(fresh(150), 60), Chat(fresh(150), 60)]
e.waiting.extend(pair)
while e.running or e.waiting:
    e.step()
print(e.preempted, [len(c.tokens) - 150 for c in pair])    # 1 [60, 60]
```

</details>

It prints five results from this page:

| Output | What it shows |
|---|---|
| `[1921, 79, 1]` | the new prompt is split across two steps, then decodes |
| `464` | the second shopper computes only their own part of the prompt |
| `157` and `404` | chats of 2,500 tokens that fit without and with a shared prefix |
| `1 [60, 60]` | one chat was preempted, and both still wrote all 60 tokens |

This version records hashes after the pass, so it shares a prefix one step later than vLLM does. It also expects every prompt to fit in the pool. The real scheduler handles priorities, LoRA adapters, images, speculative decoding and steps that are still running on the GPU as well.

### Numbers to remember

| Quantity | Value |
|---|---|
| One block, Llama 3.1 8B | 16 tokens, 2 MiB |
| Blocks in a 52 GB pool | 24,795 |
| Chats that fit, reserved and paged | 48 and 157 |
| Chats that fit with 1,536 shared tokens | 404 |
| Prompt tokens that fit in a decode step for free | about 455 |
| 2,000-token prompt, budget 2,048, 127 chats running | 1,921 tokens, then 79 |
| Hash of block $`i`$ | $`H(h_{i-1},\ \text{16 token IDs})`$ |
| When no block is free | the newest chat gives up its blocks and keeps its tokens |

### Where this connects

| Document | What it adds |
|---|---|
| [Foundations](00_foundations.md) | why the bytes read per step set the step time |
| [Serving with vLLM](04_serving_with_vllm.md) | the API in front of the engine: templates, sampling, tools and adapters |
| [Benchmarking](06_benchmarking.md) | how to find the arrival rate where the queue starts to grow |
| [vLLM performance](07_vllm_performance.md) | how to choose the chat cap and the token budget |

**Next:** [Tiling](02_tiling.md) looks inside one step, at how the GPU cuts a matrix multiply into pieces that fit on the chip. [SGLang architecture](03_sglang_architecture.md) covers an engine that organises the same cache as a tree of prefixes.
