# SGLang performance: who runs next, and what shares a step

A customer pastes a 16,000-token document while 128 other chats are streaming. With SGLang's default settings on our H100, those 128 chats receive nothing for 571 ms. If each prompt chunk of about 2,000 tokens shares its step with the running chats, the longest gap falls to 93 ms, and the new customer waits 133 ms longer for a first token.

Our view:

- **Decide what shares a step before you choose the chunk size.** By default a step holds prompts or decode rows, never both. A smaller chunk alone does not shorten the stall.
- **The order of the queue decides whether a small cache works.** The same 20 requests need 40,000 prefilled tokens in arrival order and 16,960 with the cached prefixes first.
- **Set the running cap from the latency target.** For 40 tokens/s per user, that is 178 chats with a cached prefix and 102 without one.
- **Check the attention kernel before you compare engines.** A kernel that reads the KV cache at half speed can almost triple the number of chats in flight, and that has nothing to do with the scheduler.

We calculated every number here from the setup in [Foundations](00_foundations.md#1-the-reference-setup), unless a sentence links to another source. We checked flags and defaults against the current SGLang documentation and the v1.0.1 source code.

---

## 1. The scheduler's choice at every step

The example is the store assistant, a support chat for an online shop. A prompt is 2,000 tokens. The first 1,536 are the shop's policies and tool descriptions, and 464 belong to the customer. The answer is 500 tokens. SGLang keeps finished prompts in a tree of prefixes, as described in [SGLang architecture](03_sglang_architecture.md), so a cached shop prefix leaves 464 tokens to compute.

We use two times. Prefill costs 27.5 µs per token, and a decode step with $`B`$ chats of 2,250 tokens reads the weights once and every chat's KV:

```math
t_{prefill}=27.5\ \mathrm{\mu s}\times\text{tokens}\qquad\qquad t_{decode}(B)=4.78+0.088\,B\ \ \text{ms}
```

The 27.5 µs fits prompts of a few thousand tokens. Attention compares each token with all [earlier ones](00_foundations.md#6-compute-bound-or-memory-bound), so every 1,000 tokens of context before a token add 3.3% to its cost. We leave this out for store prompts. For a 16,000-token document the mean context is 8,000 tokens, so we use 440 × 1.26 = 555 ms.

SGLang's scheduler runs a loop. Each turn first tries to build a prefill batch, and it [runs decode only when no prefill batch was built](https://github.com/sgl-project/sglang/blob/v1.0.1/python/sglang/srt/managers/scheduler.py).

```mermaid
flowchart TD
  A["New turn of the loop"] --> B{"Unfinished chunk,<br/>or a waiting request<br/>that can be admitted?"}
  B -->|"no"| D["Decode step<br/>128 chats, 1 token each<br/>16 ms"]
  B -->|"yes"| C{"Mixed chunk on?"}
  C -->|"no, the default"| E["Prefill step<br/>prompt tokens only<br/>up to the chunk size"]
  C -->|"yes"| F["Mixed step<br/>128 decode rows first,<br/>prompt tokens fill the rest"]
  D --> A
  E -->|"running chats get nothing"| A
  F -->|"running chats get 1 token"| A
```

Follow the "no, the default" branch twice in a row. While prompt work remains, the loop never reaches the decode box, so prefill steps run one after another.

The **chunk size** (`--chunked-prefill-size`) is the largest number of prompt tokens in one step. If it is not set, SGLang [chooses it from the GPU's memory](https://github.com/sgl-project/sglang/blob/v1.0.1/python/sglang/srt/arg_groups/memory_hook.py): 2,048 below 20 GiB, 4,096 below 60 GiB, 8,192 for an H100, and 16,384 from 160 GiB. It limits the whole batch, so 17 store prompts with cached prefixes (17 × 464 = 7,888 tokens) can fill one step.

This default gives new customers a fast first token. The cost to the others depends on the uncached tokens:

| What arrives while 128 chats stream | Tokens to prefill | Longest gap for them |
|---|---:|---:|
| One store prompt, prefix cached | 464 | 12.8 + 16.0 = **29 ms** |
| One store prompt, prefix not cached | 2,000 | 55 + 16.0 = **71 ms** |
| 17 store prompts at once, prefix cached | 7,888 | 217 + 16.0 = **233 ms** |
| One 16,000-token document | 16,000 | 555 + 16.0 = **571 ms** |

A prefix hit therefore also helps the other users. The last two rows need a change in the schedule.

---

## 2. Chunk size and mixed chunk

![Four schedules for a 16,000-token prompt that arrives while 128 chats stream](diagrams/09_stall.svg)

Compare the longest gaps from top to bottom. The first two rows are equal, because the running chats wait for the whole prompt and not for one chunk. Splitting 555 ms of work into 8 parts leaves 555 ms of work. Each extra step also has a launch cost, which our formula leaves out.

Two settings let the running chats continue.

**Mixed chunk** (`--enable-mixed-chunk`, [off by default](https://docs.sglang.io/docs/advanced_features/server_arguments)) puts prompt tokens and decode rows in the same batch. The decode rows [count against the chunk size](https://github.com/sgl-project/sglang/blob/v1.0.1/python/sglang/srt/managers/scheduler_components/prefill_admission.py), so a chunk of 2,048 carries 128 rows and 1,920 prompt tokens. The weights are read once for both. The step also reads the KV of the 128 chats, which is 37.7 GB. We assume that the times add, so that is 11.3 ms more. With short prompts, a full step takes:

```math
t_{mixed}=27.5\ \mathrm{\mu s}\times 2{,}048+11.3\ \text{ms}=67.6\ \text{ms}
```

Near the end of the 16,000-token document, a prompt token costs 40.5 µs because of the context before it. The last full step then takes 93 ms.

**A decode interval** (`--prefill-decode-interval 1`) keeps the batches separate and runs one decode step after each prefill step. With a chunk of 2,048 the longest gap for this document is 81 + 16 = 97 ms. It is off by default, apart from some Qwen3-VL configurations.

With the interval or mixing, the chunk size starts to matter:

| Chunk size | Prefill first: longest gap | Mixed: longest gap | Mixed: steps | Mixed: long prompt's prefill |
|---:|---:|---:|---:|---:|
| 8,192 | 571 ms | 319 ms | 2 | 585 ms |
| **2,048** | 571 ms | **93 ms** | 9 | **688 ms** |
| 1,024 | 571 ms | 51 ms | 18 | 822 ms |
| 512 | 571 ms | 31 ms | 42 | 1,176 ms |

The last two columns are what the long prompt pays. Every extra step reads the running chats' KV again, and 128 places in each chunk go to decode rows. With a chunk of 512 that is a quarter of the chunk. A chunk no larger than the number of running chats would leave no room for prompt tokens at all.

Our choice for a chat service is mixed chunk on with 2,048. That accepts gaps of about 70 ms for store prompts and 93 ms for a long document. With the 50 ms limit used in [vLLM performance](07_vllm_performance.md#the-ceiling), choose 1,024, which gives 39 ms and 51 ms. For offline jobs we keep the default, because it finishes prompts with the fewest steps.

vLLM mixes by default. It gives running chats their tokens first and fills the rest of its token budget with prompt chunks, as [vLLM architecture](01_vllm_architecture.md) explains. Two servers with default settings therefore differ in this policy before anything else is compared. Not every model and feature supports mixing, and SGLang turns it off or refuses to start for some of them, so confirm the value in the startup log.

---

## 3. Overlap scheduling: the CPU works one step ahead

Between two GPU steps the CPU has work to do. It reads the sampled tokens, finishes some chats, matches prefixes, allocates slots and builds the next batch. In a simple loop, the GPU waits for this. **Overlap scheduling** plans and launches step N+1 while the GPU is still running step N. It is on by default, and `--disable-overlap-schedule` turns it off.

![CPU and GPU work with overlap scheduling off and on](diagrams/09_overlap.svg)

Look at the dashed boxes. The GPU waits before every step in the top half and only before the first one in the bottom half. The 3 ms of CPU work is our assumption, so replace it with your own profile.

| Model and load | GPU step | Overlap off | Overlap on | Gain |
|---|---:|---:|---:|---:|
| 8B, 128 chats | 16.0 ms | 19.0 ms | 16.0 ms | 1.19× |
| 8B, 1 chat | 4.9 ms | 7.9 ms | 4.9 ms | 1.62× |
| A small model | 1.0 ms | 4.0 ms | 3.0 ms | 1.33× |

The gain is largest when the CPU and GPU times are similar. In the last row the CPU takes longer than the GPU. Overlap hides CPU time only up to the length of the GPU step, so the step is then limited by the CPU. The SGLang team [reported 1.1× over its previous version](https://www.lmsys.org/blog/2024-12-04-sglang-v0-4/) when it introduced this scheduler, and said that the gain is largest for small models and for large tensor-parallel setups.

### The stop that arrives one step late

Step 4 is planned before step 3 has returned its tokens. The CPU handles this by using a placeholder for the token it has not seen, and the GPU fills it in. What it cannot know is whether that token ends the answer.

The lower right of the diagram shows the result. Chat 7 produces its end token in step 3, but step 4 already contains a row for chat 7. The GPU computes that row, and the scheduler drops the output. The cost is one row in 128 for one step, and chat 7 keeps its KV slots for 16 ms longer.

An answer that stops at its token limit has no such cost. The scheduler knows the limit in advance and [leaves the chat out of the next step](https://github.com/sgl-project/sglang/blob/v1.0.1/python/sglang/srt/managers/scheduler.py).

---

## 4. Which waiting request goes next

When more requests wait than can run, `--schedule-policy` sorts the queue. The [default is `fcfs`](https://docs.sglang.io/docs/advanced_features/server_arguments), first come, first served. **`lpm`**, longest prefix match, puts the request with the most cached prompt tokens first.

Suppose one server hosts the assistants of several shops, and each shop has its own 1,536-token prefix. Take 5 shops, A to E, and 20 requests that arrive together in the order A, B, C, D, E, A and so on. Running chats hold most of the pool, so the cache has room for only 3 shop prefixes. When it is full, it evicts the one that was used least recently.

![Prefill work for 20 queued requests from 5 shops under two queue policies](diagrams/09_queue_order.svg)

In the top row, compare each request with the letters below it. When D arrives, A is evicted. When E arrives, B is evicted. When A returns, its prefix is gone, and loading it evicts C, which is needed two requests later. The cache is always full and never has the prefix that is needed. This is **thrashing**. With `lpm` the four A requests run together, then the four B requests, and each prefix is computed once.

| Policy | Tokens prefilled | Prefill time | Cached share of prompt tokens |
|---|---:|---:|---:|
| `fcfs` | 40,000 | 1,100 ms | 0% |
| `lpm` | 16,960 | 466 ms | 58% |

The same happens in the full pool. With 300 shops, the prefixes alone need 460,800 slots, and the pool has 396,728. If 100 running chats from 100 different shops use up to 2,500 slots each, 146,728 slots are left, which is room for 95 idle prefixes. A shop's prefix survives under `fcfs` only if its next request arrives before enough other shops push it out.

Requests that are already waiting get some protection. On every 32nd scheduling pass, SGLang [marks the prefixes of the first 128 waiting requests as recently used](https://github.com/sgl-project/sglang/blob/v1.0.1/python/sglang/srt/managers/schedule_policies/planner.py). Our burst of 20 is over too soon for that to help, but it reduces thrashing for longer prompts, as the [four-manual example](03_sglang_architecture.md#6-cache-aware-ordering) shows.

When several waiting requests share a prefix that is not cached yet, `lpm` moves all but the first to the end of the queue. This saves work only if the step fills up before it reaches them. Four cold store prompts are 8,000 tokens and fit in one chunk of 8,192, so the prefix is computed four times. One warm-up request, sent first, avoids that.

```mermaid
flowchart TD
  A["Waiting queue"] --> B{"More than<br/>128 requests?"}
  B -->|"yes"| C["Arrival order, unless<br/>a sample shows repeated<br/>prefixes that would<br/>push each other out"]
  B -->|"no"| D["Match every prompt<br/>against the tree"]
  D --> E["Same uncached prefix:<br/>move all but the first<br/>to the end"]
  E --> F["Sort by cached tokens,<br/>most first"]
  C --> G["Admit from the front"]
  F --> G
  G --> H{"Which limit is<br/>reached first?"}
  H --> I["Chunk size<br/>8,192 tokens"]
  H --> J["Running cap"]
  H --> K["Free KV slots,<br/>with a reserve for<br/>future tokens"]
```

The first decision limits the CPU cost, because matching every waiting prompt takes time. Above 128 waiting requests, the current version [checks part of the queue and may reorder batches of 64](https://docs.sglang.io/docs/advanced_features/hyperparameter_tuning), and otherwise uses arrival order. So do not count on `lpm` during a severe overload.

### Longest prefix match can starve a request

`lpm` ignores waiting time. Suppose shop A sends a request every 12 ms, and each needs 12.8 ms of prefill, so the queue never empties. After 100 ms, one customer of shop B arrives with an uncached prompt. A new A request always has more cached tokens than B, so B waits until A's traffic stops.

The [SGLang paper](https://arxiv.org/abs/2312.07104) proves that longest-prefix order gives the best possible hit rate for a batch known in advance, and it warns that the policy can starve requests. Current versions offer policies that count waiting time. `hrrn` divides the time waited by the prefill work left, and also returns to arrival order above 128 waiting requests. This simulation runs all three on both workloads:

```python
SHARED, OWN, PER_TOKEN = 1536, 464, 27.5e-6      # tokens, tokens, seconds of prefill

def run(jobs, policy, room=3):
    """jobs = (arrival, shop). Prefill one prompt at a time; the cache keeps `room` shop prefixes, LRU."""
    jobs, cache, order, now, work, waits = sorted(jobs), [], "", 0.0, 0, {}
    todo = lambda j: OWN + (0 if j[1] in cache else SHARED)          # tokens left to prefill
    rank = {"fcfs": lambda j: j[0],
            "lpm": lambda j: (todo(j), j[0]),                        # most cached first
            "hrrn": lambda j: (-(now - j[0]) / todo(j), j[0])}[policy]  # waited / work left
    while jobs:
        now = max(now, jobs[0][0])
        job = min((j for j in jobs if j[0] <= now), key=rank)
        jobs.remove(job)
        waits.setdefault(job[1], []).append(now - job[0])
        work += todo(job)
        now += todo(job) * PER_TOKEN
        cache = [s for s in cache if s != job[1]][-(room - 1):] + [job[1]]
        order += job[1]
    return order, work, now, {s: max(w) for s, w in waits.items()}

burst = [(i * 1e-6, "ABCDE"[i % 5]) for i in range(20)]              # 5 shops, room for 3 prefixes
busy = [(i * 0.012, "A") for i in range(200)] + [(0.1, "B")]         # shop A never lets the queue empty
for policy in ("fcfs", "lpm", "hrrn"):
    order, work, end, _ = run(burst, policy)
    waits = run(busy, policy)[3]
    print(f"{policy}: {order} {work:,} tokens, {end * 1e3:.0f} ms, hit {1 - work / 40000:.0%}; "
          f"shop B waits {waits['B'] * 1e3:.0f} ms, shop A at most {waits['A'] * 1e3:.0f} ms")
```

The B customer waits 57 ms with `fcfs`, **2,494 ms with `lpm`** and 274 ms with `hrrn`. On the 20-request burst, `hrrn` matches the `lpm` order. The simulation admits one request at a time. A real server admits several, so B gets in earlier whenever there is a free place in the batch.

We would use `lpm` when many requests share a few long prefixes, the hit rate is low and a queue exists. We would watch P99 TTFT per shop after the change. Before it, check that the prompts [can match at all](05_serving_with_sglang.md#4-what-breaks-a-prefix).

---

## 5. How many chats run, and how much memory is promised to them

### The running cap

`--max-running-requests` limits the chats in the batch. If you leave it unset, SGLang derives a value from the pool and the context length that is usually in the thousands. On our H100, 158 full-length chats fit without sharing, or (396,728 - 1,536) / 964 = 409 if they share one prefix. Memory therefore runs out before the default cap applies, and a step with a full pool takes about 41 ms.

Choose the cap from the latency target instead. A user's TPOT contains the decode step and also the prefill of the requests that replace finished ones. Each chat produces 500 tokens, so in each step $`B/500`$ chats finish and the same number of new prompts must be prefilled. For a prompt that needs $`p`$ ms:

```math
\text{TPOT}(B)=4.78+0.088\,B+\frac{B}{500}\,p\ \ \text{ms}
```

With 128 uncached chats this gives 30 ms, the average TPOT in Foundations. The formula adds prefill time to decode time, which is right for SGLang's default because they run in separate steps. [vLLM performance](07_vllm_performance.md) compares this cautious model with the best case, in which the two overlap completely and 230 chats fit a 25 ms limit.

![Time per token and tokens per second per user against number of running chats](diagrams/09_step_curve.svg)

Read the left panel along the dashed line at 25 ms, which is 40 tokens/s for each user. The marks are the largest batches that meet it. The grey line is the decode step alone. It allows 229 chats, but that ignores arriving prompts. The usable caps are 178 with a cached prefix and 102 without. With mixed chunk on, the first limit lies between 178 and 230. The orange line stops at 158 chats, where memory runs out.

| Chats | Decode step | TPOT, prefix cached | Tokens/s per user | Tokens/s in total | Total, no cached prefix |
|---:|---:|---:|---:|---:|---:|
| 64 | 10.4 ms | 12.0 ms | 83 | 5,314 | 3,668 |
| 128 | 16.0 ms | 19.3 ms | 52 | 6,628 | 4,249 |
| 176 | 20.3 ms | 24.8 ms | 40 | 7,108 | does not fit |
| 256 | 27.3 ms | 33.8 ms | 30 | 7,564 | does not fit |
| 409 | 40.8 ms | 51.2 ms | 20 | 7,985 | does not fit |

From 176 to 409 chats, total output rises by 12% and every user gets half the speed. A chat over the cap waits in the queue, so the cap moves the delay from every token to the first token. [Benchmarking](06_benchmarking.md) shows how to find the request rate at which that queue starts to grow.

A cap also protects the cache. With 178 chats, the running batch needs at most 1,536 + 178 × 964 = 173,128 slots, which is 44% of the pool. The other 223,600 slots can hold the prefixes of 145 more shops.

`--max-running-requests-cap` sets a lower limit that can be [changed while the server runs](https://docs.sglang.io/docs/advanced_features/server_arguments), so you can try several values without a restart.

### Schedule conservativeness

A new chat needs slots for its prompt now and for its answer later. SGLang does not know the answer length, so for each running chat it reserves a fraction of the tokens the client still allows. That fraction starts at 0.7. It [falls in a straight line to 0.098 over 600 decode steps](https://docs.sglang.io/docs/advanced_features/hyperparameter_tuning) and rises again when memory runs out. `--schedule-conservativeness` multiplies the starting value.

Suppose the clients send `max_tokens=2000` but answers stop at 500. Each chat has 464 tokens of its own, plus the reserve:

| Fraction reserved | Average slots counted per chat | Chats admitted | What happens |
|---:|---:|---:|---|
| 0.7, new chats | 464 + 1,400 = 1,864 | 212 | half of the possible batch stays in the queue |
| 0.098, after 600 steps, chats halfway | 464 + 250 + 0.098 × 1,750 = 886 | 446 | they fit at 714 slots each, but if many reach full length together (446 × 964 = 429,944) the pool overflows |

When the pool overflows, SGLang **retracts** chats. It removes them from the batch, frees their slots and puts them back in the queue, which vLLM calls preemption. A retracted chat must compute again whatever the cache has dropped, and its user sees a long gap.

Correct the client first. With `max_tokens=600` the starting reserve is 420 tokens, and 447 chats are admitted without changing the flag. Then adjust the flag from the log. The documentation suggests about 0.3 if requests wait while token usage stays below 0.9, and about 1.3 if retractions are frequent. A running cap of 178 makes the question unnecessary for this workload, because 178 chats at full length fit.

---

## 6. The attention kernel, a hidden variable in engine comparisons

A **kernel** is a program that runs on the GPU. The attention kernel reads the cached keys and values and computes the weighted sums. Both engines contain several, and each chooses one at startup from the GPU type. If the two choose differently, a benchmark compares kernels as well as engines.

The kernels differ in how they cut the work into [tiles](02_tiling.md) and move data to the arithmetic units:

- **FlashAttention** is hand-written for each GPU generation. [Version 2 needs Ampere or newer, and version 3 is for Hopper](https://github.com/Dao-AILab/flash-attention).
- **FlashInfer** is a library of inference kernels that work on paged KV caches. The library [supports Turing GPUs such as the T4 and later](https://github.com/flashinfer-ai/flashinfer).
- **Triton** is a language for writing kernels in Python-like code that is compiled for the GPU. It runs on the widest range of hardware. Each engine wrote its own Triton attention, so the same name does not mean the same code.

A GPU generation is identified by its [compute capability](https://developer.nvidia.com/cuda/gpus). The defaults for a Llama-type model come from the [SGLang selection rules](https://docs.sglang.io/docs/advanced_features/attention_backend) and the [vLLM priority list](https://docs.vllm.ai/en/latest/design/attention_backends/):

| GPU | Compute capability | SGLang chooses | vLLM tries first | Comparable pair |
|---|---:|---|---|---|
| T4 | 7.5 | FlashInfer | Triton, because its FlashAttention and FlashInfer need 8.0 | Triton and Triton |
| A100, A10G, L4 | 8.0, 8.6, 8.9 | FlashInfer | FlashAttention 2 | FlashInfer and FlashInfer |
| H100 | 9.0 | FlashAttention 3, with CUDA 12.3 or newer | FlashAttention 3 | leave both, but pin them |
| B200 | 10.0 | TensorRT-LLM kernels (`trtllm_mha`) | FlashInfer, which calls TensorRT-LLM kernels | leave both, but pin them |

On a T4, SGLang uses a specialised kernel and vLLM falls back to Triton, so a default comparison on a free notebook GPU says little about how the engines schedule on an H100.

### Why a slow kernel looks like a slow engine

Suppose a kernel reads the KV cache at half of the memory bandwidth, and nothing else changes. With one chat, a step takes 5.0 ms instead of 4.9, which is easy to miss. With 128 chats it takes 27.3 ms instead of 16.0, because 11.3 ms of KV reading becomes 22.5.

Under live traffic the difference grows. Send 8 store requests per second to both servers:

```mermaid
flowchart LR
  A["Kernel reads KV<br/>at half speed"] --> B["Each step<br/>takes longer"]
  B --> C["Each chat stays<br/>in the batch longer"]
  C --> D["More chats<br/>run at once"]
  D --> E["More KV to read<br/>per step"]
  E --> B
  C --> R["Fast: 35 chats, 8.8 ms<br/>Slow: 99 chats, 24.7 ms"]
```

Follow the loop from the second box back to itself. The last box gives running chats and TPOT. The kernel is 1.7× slower at an equal batch of 128, but the server ends up with 2.8× the chats and 2.8× the TPOT. At a higher rate its queue would grow without limit. The numbers come from setting the running chats equal to arrival rate × answer length × TPOT, which is Little's law.

### How to pin a comparable pair

```bash
# SGLang: name the kernel, the number formats, the pool and the schedule
sglang serve --model-path meta-llama/Llama-3.1-8B-Instruct --dtype bfloat16 \
  --attention-backend fa3 --mem-fraction-static 0.85 --max-total-tokens 396728 \
  --max-running-requests 178 --chunked-prefill-size 2048 --enable-mixed-chunk

# vLLM: the same choices under its own names
vllm serve meta-llama/Llama-3.1-8B-Instruct --dtype bfloat16 \
  --attention-backend FLASH_ATTN --kv-cache-memory-bytes 52000000000 \
  --max-num-seqs 178 --max-num-batched-tokens 2048 --enable-prefix-caching
```

Set the pool size directly, as above, and check it in the startup log, because the two memory fractions [cover different things](05_serving_with_sglang.md#8-memory-fraction-and-the-request-cap).

Then read the kernel name in each startup log, because a flag can be overridden for a model or a KV format. Run a second comparison with each engine's own defaults, which shows what a new user gets. Publish both with the kernel names.

---

## 7. From a symptom to a setting

```mermaid
flowchart TD
  S{"What do users<br/>report?"}
  S -->|"text freezes,<br/>then continues"| A["Longest ITL while<br/>a prompt is prefilled"]
  S -->|"every token<br/>is slow"| B["Step time against<br/>running chats"]
  S -->|"first token<br/>is slow"| C{"Requests<br/>waiting?"}
  A --> A1["Mixed chunk on,<br/>chunk 2,048"]
  B --> B1{"Close to<br/>4.8 + 0.088 × chats?"}
  B1 -->|"yes"| B2["Lower the running cap:<br/>178 for 40 tokens/s"]
  B1 -->|"far slower"| B3["Check the attention kernel,<br/>then CPU time per step"]
  C -->|"no"| C1["Prefill itself:<br/>fix the prefix, or raise<br/>a small mixed chunk"]
  C -->|"yes"| D{"Hit rate low although<br/>prompts repeat?"}
  D -->|"yes"| D1["lpm, or a cap that<br/>leaves room for prefixes"]
  D -->|"no"| E{"Token usage<br/>below 0.9?"}
  E -->|"yes"| E1["Realistic max_tokens, then<br/>conservativeness 0.3,<br/>or raise the cap"]
  E -->|"no"| E2["The GPU is full:<br/>less KV or more GPUs"]
```

Each path asks for a measurement before it names a setting. The server log prints the running and waiting requests, token usage and generation speed. The [metrics endpoint](https://docs.sglang.io/docs/references/production_metrics) reports `sglang:cache_hit_rate`, `sglang:num_queue_reqs`, `sglang:token_usage` and `sglang:inter_token_latency_seconds`. Turn it on with `--enable-metrics`.

Change one setting per run, with the same traffic. The effects interact. A lower cap lengthens the queue, a longer queue gives `lpm` more to sort, and a higher hit rate shortens the stalls that mixed chunk was meant to fix.

---

## 8. Using these numbers

### Users see half-second freezes a few times an hour, but average TPOT looks normal. What do you change?

A 571 ms gap adds about 1 ms to the average TPOT of a 500-token answer, so the average hides it. Look at the longest ITL and at the prompt lengths. If long prompts match the freezes, turn on mixed chunk. For a target gap of 100 ms, take the token cost near the end of your longest prompt. For 16,000 tokens that is about 40.5 µs, which allows a chunk of about 2,200, so 2,048 just fits. Lowering the chunk size without mixing would make the freezes slightly longer.

### A shop needs 40 tokens per second for each user. Can one H100 take 12 requests per second?

Yes, if the shop prefix is cached. Twelve requests produce 6,000 tokens per second. At 178 chats the server delivers 178 / 25 ms = 7,120, so it saturates at about 14 requests per second. Twelve is 84% of that, which leaves some room for bursts. Do not plan for 14, because the queue [grows without limit near the saturation rate](06_benchmarking.md#6-the-knee-and-why-throughput-hides-it). Without a cached prefix, the cap is 102 chats and the server delivers 102 / 25 ms = 4,080 tokens per second, so it saturates at 8 requests per second.

### Does overlap scheduling make CPU work free?

Only while the CPU finishes before the GPU does. Llama 3.2 1B has 1.24 billion parameters, or 2.5 GB in BF16, and an H100 can read that in 0.74 ms. If the CPU needs 3 ms per step, the server makes at most 333 steps per second and the GPU is idle about 75% of the time with one chat. A larger batch gives each step more GPU work. A faster CPU core shortens the step.

### Engine X streams three times faster than engine Y on a T4. Should we move our H100 fleet?

Not from this result. On a T4 the two engines choose different attention kernels by default, and on an H100 both choose FlashAttention 3. Repeat the test on the H100 with the kernels pinned and the same pool, cap and prefix state. Compare the step time at 8 and at 128 running chats. If they agree at 8 and differ at 128, the KV read is the likely cause.

### Numbers to remember

| Quantity | Value |
|---|---|
| Decode step with $`B`$ chats at 2,250 tokens | 4.78 + 0.088 × B ms |
| Prefill of a store prompt, cached prefix and not | 12.8 ms and 55 ms |
| 16,000-token prompt, longest gap: default and mixed 2,048 | 571 ms and 93 ms |
| Default chunk size on an H100 | 8,192 tokens, shared by the whole prefill batch |
| Cap for 40 tokens/s per user, cached prefix and not | 178 and 102 chats |
| 20 requests from 5 shops, `fcfs` and `lpm` | 40,000 and 16,960 tokens |
| `lpm` sorts the full queue up to | 128 waiting requests |
| KV read at half speed, 128 chats | 27.3 ms instead of 16.0 ms |

### Where this connects

| Document | What it adds |
|---|---|
| [Foundations](00_foundations.md#8-latency-for-the-user) | where the step time, prefill time and ITL definitions come from |
| [vLLM architecture](01_vllm_architecture.md) | a scheduler that mixes prefill and decode by default |
| [SGLang architecture](03_sglang_architecture.md) | how the prefix tree matches, locks and evicts |
| [Benchmarking](06_benchmarking.md) | load generation, percentiles and fair comparisons |
| [vLLM performance](07_vllm_performance.md) | the same tuning questions with vLLM's settings |

**Next:** [Number formats](10_number_formats.md) shows how to make the weights and the KV cache smaller, which shortens every step in this document.
