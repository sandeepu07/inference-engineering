# vLLM performance: five settings and the number each one moves

vLLM starts an H100 server with a cap of 1,024 chats and 8,192 tokens per step. For our workload that cap admits up to twice the chats the memory can finish, and one full step can hold every answer back for 238 ms. A cap of 192 chats and a budget of 1,024 tokens limit that pause to about 45 ms, at no cost in throughput until the server is nearly full.

Our view:

- **Fix the prompt before any setting.** One changing line at the top of the prompt cuts the chats that fit from 404 to 157, and no flag repairs it.
- **Set the chat cap from the latency target, then check that it fits in memory.** With a shared prefix, latency runs out first.
- **Set the token budget between a floor and a ceiling.** Below the floor, prompts arrive faster than the server can compute them. Above the ceiling, one step breaks the target for every answering chat.
- **Leave memory share and CUDA graphs at their defaults** unless a startup log or a metric gives a reason.

We calculated or simulated every latency here from the [reference setup](00_foundations.md#1-the-reference-setup). None is a measurement. Engine defaults come from the vLLM 0.36 docs and source, and several changed in the last few releases, so check your own version.

---

## 1. The workload and the five settings

Our example is **the store assistant**, a support chat for an online shop on one H100 with Llama 3.1 8B. Each prompt has 2,000 tokens and each answer 500. The first 1,536 tokens (policies, tone and tool descriptions) are the same for everyone. The other 464 are the customer's order and messages.

We tune for three targets: first token within 500 ms at P99, a mean gap between tokens of at most 30 ms, and a P99 gap of at most 50 ms. [Foundations](00_foundations.md#8-latency-for-the-user) defines TTFT, ITL and TPOT.

```mermaid
flowchart TB
  A["gpu_memory_utilization<br/>default 1.0 on CUDA"] --> P["Pool size<br/>0.01 = 381 blocks"]
  B["enable_prefix_caching<br/>default on"] --> R["Blocks per chat<br/>61 or 157"]
  B --> Q["Tokens to prefill<br/>464 or 2,000"]
  P --> F["Chats that fit<br/>404 or 157"]
  R --> F
  F --> N["Chats in one step"]
  C["max_num_seqs<br/>default 1,024"] --> N
  D["max_num_batched_tokens<br/>default 8,192"] --> T["Longest step<br/>238 ms at the default"]
  Q --> T
  N --> T
  E["CUDA graphs, compile<br/>default on"] --> T
  N --> G["TTFT, ITL, tokens/s"]
  T --> G
```

Follow the arrows into "Chats in one step" and "Longest step". Every latency number a user sees comes from those two. [vLLM architecture](01_vllm_architecture.md) explains the scheduler, blocks and hashing.

vLLM reads all five settings when the engine starts, so each change costs a restart. Prompt layout is the exception, because it belongs to the application.

---

## 2. Memory share: the pool gets what is left

`gpu_memory_utilization` is the share of GPU memory that one vLLM instance may use. Weights and working memory have fixed sizes, so every byte this setting adds goes to the KV pool.

Our reference plan uses 0.90:

```math
80\times0.90-16-2-2=52\ \text{GB}\qquad\qquad \frac{52\times10^9}{2{,}097{,}152}=24{,}795\ \text{blocks}
```

One more point of share is 0.8 GB. That is 381 blocks, enough for 6 store chats, or for 2 chats that share nothing.

### How vLLM finds the working memory

The peak of the temporary tensors is hard to predict, so vLLM runs the model on dummy tokens and records it. The dummy step holds as many tokens as the token budget allows, because that is the largest step the server will ever run. A bigger budget therefore also takes memory from the pool.

The [current docs](https://docs.vllm.ai/en/stable/configuration/optimization/#gpu-memory-utilization) describe the order on NVIDIA and AMD GPUs, called the extensible KV cache:

```mermaid
sequenceDiagram
  participant E as Engine
  participant W as Worker
  participant V as VRAM, 80 GB
  E->>W: start with share, cap and budget
  W->>V: load weights, 16 GB
  W->>V: dummy step of 8,192 tokens
  V-->>W: peak of temporary tensors
  W->>V: reserve addresses for the pool, back only block 0
  W->>V: warm up full steps, record the peak again
  W->>V: capture CUDA graphs
  V-->>W: memory still free
  W->>V: back the pool with the free memory, minus peak and margin
  W-->>E: number of blocks
```

The pool gets its addresses early, so the graphs can record them. It gets its physical memory last, when the real free amount is known.

Because the size is measured, the default share is now **1.0** in this mode. vLLM still keeps the measured peak free plus a margin of [at least 1 GiB](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/v1/worker/extensible_kv_cache.py). Where vLLM falls back to an estimate, for example when you pass `--kv-cache-memory`, the default is 0.92. Older versions use the estimate everywhere.

With our 2 GB peak, the margin would be 1.5 GB. The pool would grow from 52 to about 58.5 GB, and 404 store chats would become 455. We keep 52 GB below, as in the rest of this series.

**How it fails.** If the share is too low, the server preempts chats it could have kept. If it is too high while something else uses the GPU, the server runs out of memory. Lower it only for memory that vLLM cannot see, such as a second process on the same card.

### What to read in the startup log

vLLM prints the pool in tokens and a "maximum concurrency" for the longest request it allows. For our pool and a `max_model_len` of 4,096, it would be 396,720 / 4,096 = 96.9. The store fits 404, because its chats are shorter and share a prefix.

---

## 3. Chats at once: a cap from latency, checked against memory

`max_num_seqs` is the most chats the scheduler may put in one step. In the [current source](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/engine/arg_utils.py), the default is 1,024 on GPUs with 70 GiB or more, such as an H100, and 256 on smaller ones. An A100 gets 256 at any memory size. The default depends on the GPU and not on your chats.

### What memory allows

vLLM keeps [block 0](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/v1/core/block_pool.py) for itself (section 6 explains why), so chats can use 24,794 blocks. A peak chat of 2,500 tokens takes 157 blocks:

```math
\text{nothing shared: }\left\lfloor\frac{24{,}794}{157}\right\rfloor=157\ \text{chats}\qquad \text{prefix shared: }\left\lfloor\frac{24{,}794-96}{61}\right\rfloor=404\ \text{chats}
```

### What latency allows

Each step reads the weights once and the KV of every chat. In a steady state each chat also brings 464 / 500 = 0.93 new prompt tokens per step, because it replaces a chat that finished. At 27.5 us per prompt token, the mean step with $`B`$ chats is:

```math
t(B)=4.78+B\,(0.088+0.0255)\ \text{ms}
```

The 0.088 ms is the time to read 2,250 tokens of KV. A mean gap of 30 ms allows 222 chats. We choose **192** to leave room for overhead that this formula omits. The mean gap is then 26.6 ms, and the server completes 14.4 requests per second.

The cap of 404 that memory allows would give a mean gap of 50.7 ms and 16.0 requests per second. That is 10% more work for gaps that are 1.9 times as long.

### The best case and the cautious case

The formula adds prefill time to decode time, as if the GPU did one after the other. [vLLM architecture](01_vllm_architecture.md#how-many-chats-should-the-store-run) assumes that they overlap completely, so a step takes only the longer of the two. For the same store the results differ:

| | Complete overlap | Added, used here |
|---|---:|---:|
| Chats at a 25 ms mean gap | 230 | 178 |
| Chats at a 30 ms mean gap | 286 | 222 |
| Full step, 128 chats, budget 2,048 | 56 ms | 68.8 ms |
| Requests per second, 157 chats, nothing cached | 14.5 | 8.8 |

A real step falls between the two before launch overhead. Choose the first cap from the sum, and raise it only if a load test allows. For a 25 ms gap, start at 170 as that document does, because 192 chats need 26.6 ms.

### What the default cap allows

![Blocks needed at five caps compared with the pool](diagrams/07_caps.svg)

Look at the orange parts. Before vLLM admits a request, it checks that [the whole prompt fits](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/config/scheduler.py), but it does not reserve blocks for the answer. At the default cap, 851 store chats pass that check, and at full length they need 2.1 times the pool.

### Too high, too low

```mermaid
stateDiagram-v2
  direction LR
  [*] --> Waiting
  Waiting --> Running: below the cap and<br/>the whole prompt fits
  Running --> Running: +1 block<br/>every 16 tokens
  Running --> Finished: 500 tokens,<br/>blocks freed
  Running --> Waiting: PREEMPTED, pool full<br/>recompute 2,000 to 2,499<br/>or, prefix shared, 464 to 963
  Finished --> [*]
```

The arrow from Running back to Waiting is the cost of a cap that is too high. A preempted chat loses every block, as the [vLLM docs](https://docs.vllm.ai/en/stable/configuration/optimization/#preemption) describe, and the GPU computes its prompt and partial answer again. For a chat with 2,250 tokens and no shared prefix, that is 62 ms of prefill, unless some of its old blocks are still cached. The user sees a longer pause, because the chat also waits to be admitted. While the pool stays full, this repeats. Section 7 shows a case where a user waits 7.3 seconds in the middle of an answer.

A cap that is too low fails without any warning. With 64 chats the store completes about 10.6 requests per second while 84% of the pool stays free. At 12 requests per second the queue then grows for as long as the traffic lasts.

**A cap adds almost no capacity.** It decides whether excess load becomes longer gaps for everyone or a queue for the newest arrivals. Under steady overload you need another GPU, or a limit on the queue. `--max-num-queued-reqs` makes vLLM reject requests with HTTP 503 above a set number. Despite the name, it [counts running requests as well as waiting ones](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/config/scheduler.py). For a cap of 192 and at most 50 waiting, set it to 242.

---

## 4. Tokens in one step: a budget with a floor and a ceiling

`max_num_batched_tokens` is the **token budget**, the most tokens one step may process. Answering chats take one token each, and prompts get the rest. On an H100 the default is 8,192 for the API server and 16,384 for offline use. On smaller GPUs and on every A100 the two defaults are 2,048 and 8,192.

Every answering chat gets its next token when the step ends. So without preemption the longest gap is the longest step:

```math
t_{full}\approx t_{decode}(B)+27.5\ \mu\text{s}\times(\text{budget}-B)
```

![Longest step at four token budgets](diagrams/07_step_time.svg)

Compare the blue parts with the orange ones. Decode work is the same in each row, and the budget controls only the orange part.

| Budget | Full step | Steps for one uncached 2,000-token prompt | Its prefill time | Eight such prompts at once, last first token |
|---:|---:|---:|---:|---:|
| 512 | 26.6 ms | 6 | 151 ms | 1,112 ms |
| 1,024 | 40.6 ms | 3 | 103 ms | 728 ms |
| 2,048 | 68.8 ms | 2 | 87 ms | 584 ms |
| 8,192 | 237.8 ms | 1 | 71 ms | 472 ms |

These rows assume 128 answering chats and an empty queue. The prefill work is the same in each row, 55 ms for one prompt and 440 ms for eight. A small budget adds delay only because each extra step carries another 16 ms of decode. Going from 8,192 to 1,024 adds 32 ms to one prompt's first token and removes up to 197 ms from every other chat's gap.

### The floor

The budget must also keep up with arrivals. In a steady state, $`B`$ running chats finish at $`B/500`$ per step, and each is replaced by a new prompt:

```math
\text{floor}=B\left(1+\frac{\text{uncached prompt tokens}}{\text{answer tokens}}\right)
```

| Chats | Uncached tokens per prompt | Floor |
|---:|---:|---:|
| 128 | 2,000 | 640 |
| 128 | 464 | 247 |
| 192 | 464 | 370 |
| 404 | 464 | 779 |

A budget of 512 therefore cannot keep 128 chats running if nothing is cached. Chats finish faster than new prompts complete, the batch shrinks and the queue grows. The gap between tokens stays short, which hides the problem.

### The ceiling

The ceiling comes from the longest gap you accept. With 192 chats a decode step takes 21.7 ms, so a 50 ms limit leaves 28.3 ms for prompts. That is 1,030 tokens, and the ceiling is 1,222. We choose **1,024**, which gives a full step of 44.6 ms.

The [vLLM tuning guide](https://docs.vllm.ai/en/stable/configuration/optimization/#performance-tuning-with-chunked-prefill) recommends small values such as 2,048 for ITL and more than 8,192 for throughput. Our formulas support only the first half. Above the floor, the mean step does not depend on the budget. In the simulation of section 7 at full load, going from 1,024 to 8,192 adds less than 1% to throughput. A large budget saves the fixed cost of each extra step, which our model leaves out. For an overnight batch job, where nobody waits for each token, start with a large budget and measure the gain.

---

## 5. Prefix caching: the setting is on, the prompt decides

`enable_prefix_caching` is on by default. vLLM looks up each full block of a new prompt by [a hash that covers the block and everything before it](01_vllm_architecture.md#8-prefix-caching), and stops at the first miss. What matters for tuning is where that miss falls.

![Reused and computed blocks for three prompt layouts](diagrams/07_prefix.svg)

Compare the last row with the first. One changed line at the top leaves 1,536 identical tokens unused, and it changes seven numbers:

| | Policies first | Ticket number on line 1 |
|---|---:|---:|
| Prompt tokens to compute | 464 | 2,000 |
| Prefill per request | 12.8 ms | 55.0 ms |
| Own blocks at peak | 61 | 157 |
| Chats that fit | 404 | 157 |
| Budget floor at 128 chats | 247 | 640 |
| Requests per second at 128 chats | 13.3 | 8.5 |
| Cost per million output tokens | USD 0.10 | USD 0.16 |

Common causes are a timestamp, a request ID, the customer's name in the greeting, and tool definitions that a library serialises in a different order each time. Put stable text first and changing text last. A date that changes once a day is harmless, because it causes one miss per day.

Two details of the arithmetic:

- **Reuse stops at whole blocks.** A shared prefix of 1,550 tokens still gives 96 blocks, and the last 14 tokens are computed.
- **The last prompt token is always computed**, because its output gives the scores for the first answer token. If a customer resends the same 2,000-token prompt, vLLM may reuse at most 1,999 tokens. That is 124 whole blocks, so it computes the last 16 tokens.

**How it fails.** Unused cached blocks count as free and are evicted when chats need them. Caching therefore costs no capacity. The failure is a low hit rate that nobody monitors. [SGLang architecture](03_sglang_architecture.md) shows the same reuse with a tree and one-token matching.

Sharing a prefix saves prefill and memory. It does not shorten the decode step, because each chat's attention still reads the shared blocks. That is why latency limits the store before memory does.

---

## 6. CUDA graphs and compile: removing the CPU's share

A decode step is a few hundred small GPU programs, or **kernels**, run in a fixed order. Without a graph, Python and the driver launch them one at a time. A **CUDA graph** is a recording of those launches. The CPU replays the whole list with one call.

The recording saves CPU time only. The kernels read the same bytes.

![CPU launches and GPU work for a small and a larger step](diagrams/07_graphs.svg)

Launches run ahead of the GPU, so a step takes roughly the longer of the two lanes. We assume 10 launches per layer at 10 us each, including Python.

- A 0.6B model with [1.5 GB of weights](https://huggingface.co/Qwen/Qwen3-0.6B) needs 0.45 ms of GPU time for one chat. The launches take 2.8 ms, so the graph makes the step about six times faster.
- Llama 3.1 8B with 128 chats needs 16.0 ms of GPU time. The 3.2 ms of launches fit inside it, and this simple model shows no gain.

Some launch delay always remains. In an [NVIDIA example](https://developer.nvidia.com/blog/cuda-graphs/) with 2.9 us kernels on a V100, the time per kernel fell from 3.8 us with overlapped launches to 3.4 us with a graph. Expect graphs to matter most for small models, small batches and quantized weights.

### What the recording freezes

[PyTorch's rules](https://docs.pytorch.org/docs/2.9/notes/cuda.html#cuda-graphs) for a captured graph explain the design:

- **Sizes.** Each kernel was launched for tensors of one shape. A graph for 16 chats cannot process 24.
- **Addresses.** Each kernel reads and writes the same VRAM addresses on every replay. vLLM copies new token IDs and block tables into fixed buffers before each replay.
- **The list of kernels.** The recorded Python does not run during a replay, so no branch can choose a different kernel.

That is why vLLM captures one graph per batch size and rounds each step up. In [vLLM 0.36](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/config/vllm.py) an H100 server with default settings captures 51 sizes: 1, 2, 4, then every 8 up to 256, then every 16 up to 512. The largest size is also limited to twice the chat cap, so our cap of 192 stops at 384, with 43 sizes. The chart shows the default.

```mermaid
flowchart TD
  A["Scheduled step"] --> B{"Every chat adds<br/>exactly 1 token?"}
  B -->|"yes: decode only"| C{"512 chats<br/>or fewer?"}
  B -->|"no: carries prompt tokens"| D{"512 tokens<br/>or fewer?"}
  C -->|"yes"| E["Full graph, 1 replay<br/>192 chats run as 192<br/>404 chats run as 416"]
  C -->|"no"| G["No graph"]
  D -->|"yes"| F["Piecewise graph<br/>replays around attention"]
  D -->|"no"| G
```

Check which branch your common step takes. A store step with 192 answering chats and one new prompt has 192 + 464 = 656 tokens, so it runs without a graph. That costs little here, because the GPU works for about 34 ms, longer than the launches. The [CUDA graphs design page](https://docs.vllm.ai/en/stable/design/cuda_graphs/) explains the modes, and `--cudagraph-metrics` logs the share of steps on each path.

### Why block 0 belongs to nobody

A step of 404 chats replays the graph for 416, so 12 rows are padding. Those rows still need valid memory addresses. vLLM fills the block table of a padded row, and the unused places in a real row, with 0. Block 0 is real memory that never holds a chat's KV. Padded rows cannot crash the step or overwrite a customer's cache.

Padding costs little, because the arithmetic units are mostly idle in decode. A cap that is a multiple of 8, up to 256, avoids padding at full load.

### What graphs and compile cost

Capture takes startup time and some VRAM. The graphs share one memory pool and vLLM captures the largest first, so the total stays small. `torch.compile` is a separate step that rewrites the model's code and fuses small operations into fewer kernels. vLLM [caches its output on disk](https://docs.vllm.ai/en/stable/design/torch_compile/), so later starts are faster if that directory survives.

`--enforce-eager` turns off both. **It fails in production when someone leaves the flag in.** The server still works, so nobody notices. If startup time is the problem, keep the compile cache in the container image and reduce the capture sizes first.

---

## 7. The settings together

The formulas above describe a steady state. Real arrivals are random, so we simulate the scheduler. Running chats come first, then prompts within the budget. Admission checks the prompt size, and preemption takes the newest chat. Each step takes the time from section 4. All prompts have 2,000 tokens and all answers 500. The arguments are the cap, the budget, the requests per second and the shared tokens. The output is P99 TTFT, then the mean, P99 and longest gap, all in ms, then tokens per second and preemptions.

```python
import random
def serve(cap, budget, rate, shared=1536, n=1500, pool=24_794, prompt=2000, out=500):
    rng, t, at = random.Random(7), 0.0, 0.0
    due = [at := at + rng.expovariate(rate) for _ in range(n)]          # random arrivals
    free, queue, run, gaps, ttft, lost = pool - shared // 16, [], [], [], [], 0
    blocks = lambda c: -(-(prompt + c["gen"]) // 16) - shared // 16     # this chat's own
    while due or queue or run:
        while due and (due[0] <= t or not queue + run):
            t = max(t, due[0])
            queue.append(dict(at=due.pop(0), gen=0, left=prompt - shared, held=0))
        i, dry = 0, False
        while i < len(run):                                  # answers grow first
            need = blocks(run[i]) - run[i]["held"]
            if need <= free:
                run[i]["held"], free, i = run[i]["held"] + need, free - need, i + 1
            else:                                            # preempt the newest chat
                c, dry, lost = run.pop(), True, lost + 1
                free, c["held"], c["left"] = free + c["held"], 0, prompt + c["gen"] - shared
                queue.insert(0, c)
        room = start = budget - sum(not c["left"] for c in run)
        for c in run + queue * (not dry):                    # then prompts, oldest first
            if c["held"] == 0:                               # waiting: admit if all of it fits
                if len(run) >= cap or room <= 0 or blocks(c) > free: break
                c["held"], free = blocks(c), free - blocks(c)
                run.append(queue.pop(0))
            k = min(c["left"], room)
            c["left"], room = c["left"] - k, room - k
        kv = sum(prompt + c["gen"] - c["left"] for c in run)
        t += (16e9 + kv * 131_072) / 3.35e12 + (start - room) * 27.5e-6
        for c in [c for c in run if not c["left"]]:
            gaps.append(t - c["last"]) if c["gen"] else ttft.append(t - c["at"])
            c["last"], c["gen"] = t, c["gen"] + 1
        free += sum(c["held"] for c in run if c["gen"] == out)
        run = [c for c in run if c["gen"] < out]
    p99, mean = lambda v: sorted(v)[int(0.99 * len(v))] * 1e3, sum(gaps) / len(gaps) * 1e3
    return [round(x, 1) for x in (p99(ttft), mean, p99(gaps), max(gaps) * 1e3, n * out / t, lost)]
for args in [(1024, 8192, 12), (192, 1024, 12), (64, 1024, 12), (1024, 8192, 16), (192, 1024, 16),
             (1024, 8192, 8, 0), (157, 1024, 8, 0), (1024, 8192, 12, 0), (157, 8192, 12, 0)]:
    print(args, serve(*args))
```

| Prompt | Cap / budget | Requests/s | TTFT P99 | Mean gap | P99 gap | Longest gap | Preemptions |
|---|---|---:|---:|---:|---:|---:|---:|
| Shared prefix | 1,024 / 8,192 | 12 | 72 ms | 15.3 ms | 39 ms | 63 ms | 0 |
| Shared prefix | **192 / 1,024** | 12 | 84 ms | 15.3 ms | 39 ms | 40 ms | 0 |
| Shared prefix | 64 / 1,024 | 12 | **18.4 s** | 11.9 ms | 23 ms | 36 ms | 0 |
| Shared prefix | 1,024 / 8,192 | 16 | 128 ms | **34.0 ms** | **74 ms** | 91 ms | 0 |
| Shared prefix | 192 / 1,024 | 16 | **10.2 s** | 24.8 ms | 45 ms | 45 ms | 0 |
| Changed line 1 | 1,024 / 8,192 | 8 | 401 ms | 24.4 ms | **126 ms** | 238 ms | 0 |
| Changed line 1 | 157 / 1,024 | 8 | **717 ms** | 24.5 ms | 41 ms | 42 ms | 0 |
| Changed line 1 | 1,024 / 8,192 | 12 | **61.1 s** | **41.4 ms** | **241 ms** | 7.3 s | 283 |
| Changed line 1 | 157 / 8,192 | 12 | **46.0 s** | **34.3 ms** | **239 ms** | 239 ms | 0 |

Bold values miss a target, except in the settings column, where bold marks our choice. The longest gap has no target. The simulated run has 1,500 requests, so the first-token times under overload would keep growing in a longer run. Our choice at 12 requests per second changes little with other random arrivals. Six longer runs give a P99 TTFT of 79 to 88 ms. Real lengths vary, which makes the slowest cases slower, so test with your own.

We read four things from it:

1. **The defaults are fine at moderate load.** At 12 requests per second both settings meet every target. The caps start to matter when the server is nearly full.
2. **At 16 per second no setting meets all three targets.** A mean gap of 30 ms means 222 chats, and 222 chats complete 14.8 requests per second. With the default cap the overload makes the gaps longer, and with 192 it makes the queue longer. The store needs a second GPU here.
3. **The changed line costs more than any setting.** At 8 requests per second it breaks the gap target, and a smaller budget only moves the miss to the first token. At 12 per second nothing helps, because one GPU without the shared prefix completes fewer than 9 requests per second.
4. **Preemption hurts one user far more than the average.** The oversized cap loses 7% of throughput and produces a 7.3 second pause.

---

## 8. A tuning procedure

Change one setting per run, against a fixed load and a fixed target. [Benchmarking](06_benchmarking.md) covers how to build that load. Start from the symptom:

```mermaid
flowchart TD
  S["A target is missed"] --> H{"Hit rate near<br/>1,536 / 2,000<br/>= 77%?"}
  H -->|"no"| H1["Fix the prompt order"]
  H -->|"yes"| P{"Preemptions<br/>rising?"}
  P -->|"yes"| P1["Lower max_num_seqs:<br/>404 fit, 192 meets<br/>the gap target"]
  P -->|"no"| W{"Which target?"}
  W -->|"TTFT"| Q{"What holds<br/>the prompt?"}
  Q -->|"queue, at the cap"| C1["Raise max_num_seqs<br/>to 222 at most,<br/>then add a GPU"]
  Q -->|"queue, pool full"| C3["Shrink KV<br/>or add a GPU"]
  Q -->|"many small steps"| B1["Raise the budget<br/>floor 370"]
  W -->|"P99 gap"| B3["Lower the budget<br/>ceiling 1,222"]
  W -->|"mean gap"| G{"Step time near<br/>the formula?"}
  G -->|"yes"| G1["Lower<br/>max_num_seqs"]
  G -->|"far slower"| G2["Check for<br/>--enforce-eager"]
```

The first two checks find problems that make every later measurement misleading. The numbers in the boxes are for the store.

These [vLLM metrics](https://docs.vllm.ai/en/stable/usage/metrics/) answer each question:

| Question | Metric |
|---|---|
| Hit rate | `vllm:prefix_cache_hits` / `vllm:prefix_cache_queries`, both in tokens |
| Preemptions | `vllm:num_preemptions` |
| Chats running and waiting | `vllm:num_requests_running`, `vllm:num_requests_waiting` |
| Pool in use | `vllm:kv_cache_usage_perc` |
| Queue wait and prefill time | `vllm:request_queue_time_seconds`, `vllm:request_prefill_time_seconds` |
| Gaps between tokens | `vllm:inter_token_latency_seconds` |

Prometheus adds `_total` to the counter names. For the store, the procedure ends with this command:

```bash
vllm serve meta-llama/Llama-3.1-8B-Instruct \
  --max-model-len 4096 \
  --max-num-seqs 192 \
  --max-num-batched-tokens 1024
```

Memory share, prefix caching and graphs stay at their defaults. `--max-model-len` rejects requests longer than the shop needs, so one pasted document cannot take thousands of blocks.

---

## 9. Using these numbers

### Preemptions started after a release. Should we raise the memory share?

Check the hit rate first. Going from our 52 GB to the 58.5 GB of measured sizing adds 3,100 blocks. Without a shared prefix, that is about 20 more chats. If the release put a changing line on top, moving it down brings the limit from 157 back to 404. That is 247 more chats, with no restart.

### Do FP8 weights let us raise the cap?

Yes, by 4% to 23%. FP8 frees 8 GB, which adds 3,814 blocks and moves the memory limit from 404 to 467 chats. But memory was not our limit. The weight read drops from 4.78 to 2.39 ms. Above 148 chats the BF16 arithmetic on those weights takes longer than that, so the 30 ms gap allows 231 chats where it allowed 222, a rise of 4%. If the checkpoint also computes in 8 bits (W8A8), a prompt token takes as little as half the time, and the limit is up to 274, a rise of 23%. [Quantization](11_quantization.md) explains the difference.

### Mean gap is 24 ms, but P99 is 126 ms. Which setting?

The budget. A high P99 with a good mean says that a few steps are long, and only prompt tokens cause that. Reducing the budget from 8,192 to 1,024 brings P99 to 41 ms in the simulation and leaves the mean at 24.5 ms. First-token P99 rises from 401 to 717 ms, so check both targets.

### Can we reuse these settings for document summaries?

No. Take 16,000 tokens in, 200 out, and nothing shared, on the same GPU:

- Memory allows 24,794 / 1,013 = **24 chats**.
- Each running chat brings 16,000 / 200 = 80 prompt tokens per step, and reads 16,100 tokens of KV. The mean step is $`4.78+B\,(0.63+2.20)`$ ms, so a 30 ms gap allows 8 chats.
- The 27.5 us per token [holds for prompts of a few thousand tokens](00_foundations.md#6-compute-bound-or-memory-bound). Attention adds about a quarter to the prefill of a 16,000-token prompt, so plan for **7 chats**.
- The budget floor is $`7\times(1+80)=567`$. The last tokens of each prompt cost about 50% more than the first, which puts the ceiling for a 50 ms gap near 1,000. A budget of 900 works.

The cap falls from 192 to 7 because each chat brings 86 times more prompt tokens per step. The method still applies, but the numbers change.

---

## 10. Numbers to remember

| Quantity | Value |
|---|---|
| One point of memory share, 80 GB card | 0.8 GB, 381 blocks |
| Store chats that fit | 404 with the prefix shared, 157 without |
| Mean step, store assistant | 4.78 + 0.1135 ms per chat |
| Longest step | decode step + 27.5 us × (budget minus chats) |
| Budget floor | chats × (1 + uncached prompt / answer tokens) |
| Our cap and budget | 192 chats, 1,024 tokens |
| Default cap and budget, H100 API server | 1,024 chats, 8,192 tokens |
| CUDA graph sizes on an H100, default cap | 51, up to 512 |

### Where this connects

| Document | What it adds |
|---|---|
| [Foundations](00_foundations.md#7-how-batching-raises-throughput-and-its-limit) | why each chat adds to the step time |
| [vLLM architecture](01_vllm_architecture.md) | how blocks, hashes, chunked prefill and preemption work |
| [Benchmarking](06_benchmarking.md) | how to measure whether a change helped |
| [SGLang performance](09_sglang_performance.md) | the same trades with SGLang's settings |
| [Quantization](11_quantization.md) | fewer bytes per weight and per KV token, which moves both caps |

**Next:** [SGLang performance](09_sglang_performance.md) asks the same questions of an engine that can order its queue by cached prefix.
