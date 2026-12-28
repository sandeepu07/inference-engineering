# Benchmarking: measure the workload you will serve

In our simulation, one H100 serves 13.3 good requests per second when 128 users take turns, and 0 per second when requests arrive at 14 per second on their own schedule. The server is the same in both tests. The first test can never offer more than the server finishes, so it cannot show the overload.

Our view:

- **Report the highest arrival rate that meets the latency targets.** Tokens per second at full load says nothing about how long users waited.
- **Send requests on a fixed schedule.** A client that waits for answers slows down with the server and hides the queue.
- **Predict the result first.** A measurement without a calculated floor cannot tell you whether it is good or broken.
- **Change one thing between two runs.** If the engine, the client and the settings all change, the result has no single cause.

The numbers below are calculated from the [reference setup](00_foundations.md#1-the-reference-setup), or simulated with the 38-line program in section 12. We label the simulated ones. None is a measurement of a real server. We add prefill time to decode time within a step, the cautious choice that [vLLM performance](07_vllm_performance.md#the-best-case-and-the-cautious-case) compares with full overlap.

---

## 1. Write down the workload and the target

A benchmark asks how much of *this* traffic *this* server can take within *these* limits. Fix all three before the first request. Our example is **the store assistant**, an online shop's support chat, on Llama 3.1 8B and one H100.

| Item | Value | Why it matters |
|---|---|---|
| Prompt | 2,000 tokens, the first 1,536 identical for everyone | with a prefix cache, only 464 tokens need prefill |
| Answer | 500 tokens | sets how long each chat holds memory and a place in the batch |
| Prefill per request | 464 × 27.5 us = **12.8 ms** | 55 ms if the prefix is not cached |
| Most chats in one step | 128 | a decode step then takes 16.0 ms |
| Target for TTFT | at most 500 ms | the answer seems to start at once |
| Target for TPOT | at most 30 ms | 33 tokens per second, faster than people read |
| Target for ITL | P99 gap at most 50 ms | catches repeated stalls that TPOT hides |
| Pass rule | no errors, at least 99% of requests meet the TTFT and TPOT targets, and P99 ITL is within its target | decided before the run |

**TTFT**, **ITL** and **TPOT** are defined in [Foundations](00_foundations.md#8-latency-for-the-user). A latency target such as "TTFT at most 500 ms for 99% of requests" is a **service level objective (SLO)**.

For a model that writes hidden reasoning before its answer, choose which token TTFT refers to. The user waits for the first answer token, which can come many seconds after the first reasoning token.

---

## 2. The architecture of a load generator

A **load generator** is the client program that creates requests, sends them on a schedule and records timestamps. Give it its own CPU cores, because a busy client reads its clock late and blames the server.

```mermaid
flowchart TB
  A["Arrival process<br/>11 per s, random gaps<br/>gives planned times"] --> D["Sender<br/>wakes at each planned time<br/>never waits for an answer"]
  B["Workload sampler<br/>1,536 shared tokens<br/>+ 464 new tokens<br/>500 out, seed 7"] --> D
  D --> E["One async client<br/>per request<br/>70 open on average"]
  E <-->|"HTTP, streamed"| S["Server under test"]
  E --> F[("Raw records<br/>planned, sent, every chunk,<br/>token count, error")]
  F --> G["Drop warm-up and drain"]
  G --> H["Report<br/>P50, P99, goodput,<br/>pass or fail"]
```

The planned times exist before the first request is sent.

- **Arrival process.** Independent users produce random gaps. A **Poisson process** models this by drawing each gap from an exponential distribution with mean 1 / rate. Evenly spaced requests are easier to serve.
- **Workload sampler.** It picks prompts and answer lengths. Replaying real traffic is best. Synthetic prompts are acceptable when their lengths and shared prefix match the real ones. Fix the answer length by ignoring the end-of-text token, so that every run does the same work.
- **Async clients.** Each request needs its own open stream.
- **Raw records.** Keep every timestamp and every error. Percentiles from two runs cannot be averaged, but raw records can be merged.

### Where each timestamp is taken

```mermaid
sequenceDiagram
  participant L as Load generator
  participant A as API server (CPU)
  participant E as Engine (GPU)
  Note over L: t0 planned send time
  L->>A: t1 request sent
  A->>E: tokenized prompt
  Note over E: waits in the queue
  Note over E: prefill 464 tokens, 12.8 ms
  E->>A: token 1
  A->>L: t2 first chunk with text
  loop 499 more tokens
    E->>A: one token per step
    A->>L: chunk, clock read on arrival
  end
  A->>L: t3 last chunk with text
  A->>L: usage: completion_tokens = 500
  Note over L: TTFT = t2 - t0, TPOT = (t3 - t2) / 499
```

The clock starts at the *planned* time t0. If the generator itself runs late, or holds a request back because too many are open, the user has still been waiting since t0. Many clients start at t1 instead.

The client cannot see queue time and prefill time separately. The server can. vLLM exports [`vllm:request_queue_time_seconds` and `vllm:num_requests_running`](https://docs.vllm.ai/en/latest/design/metrics/). Record them too.

### Which part of the run counts

```mermaid
stateDiagram-v2
  direction LR
  [*] --> WarmUp
  WarmUp --> Fill: not counted
  Fill --> Window: after 100 s
  Window --> Drain: last send, 600 s
  Drain --> [*]: all finished
```

**Warm-up** requests pay costs that happen once, such as the first use of a kernel and the first copy of the shared prefix. During **fill**, the batch is still growing, so latency looks better than it will later. During **drain** no new requests arrive, so the last chats get faster steps than normal.

Dividing by the whole run also gives a wrong rate. At 10 requests per second with 5.5 s per request, a 60 s run lasts 65.5 s and appears to finish 9.2 per second. We count finished requests inside the window only, and we count latency for every request *sent* in the window, even if it finishes later. Dropping the unfinished ones would remove the slowest.

---

## 3. TPOT and ITL differ when one chunk holds several tokens

The server streams **chunks**, and a chunk is not always one token. Two settings change that:

- vLLM and SGLang both have `--stream-interval`, the number of tokens to collect before sending. The default is 1 in the current docs of [vLLM](https://docs.vllm.ai/en/latest/cli/serve/) and [SGLang](https://docs.sglang.io/advanced_features/server_arguments.html). A larger value saves CPU work.
- Speculative decoding can produce several tokens in one step, and they arrive together.

ITL is the gap between chunks. TPOT divides by tokens:

```math
\text{TPOT}=\frac{t_{\text{last chunk}}-t_{\text{first chunk}}}{\text{tokens}-1}
```

![Chunks arriving at the client with one token per chunk, eight per chunk, and one stall](diagrams/06_chunks.svg)

Compare the first two rows. The engine works at the same speed, but the ITL is 8 times larger. In the third row one stall is obvious in the ITL and almost invisible in the TPOT.

| What you want to know | Read | Common mistake |
|---|---|---|
| How fast one user receives text | TPOT | counting chunks as tokens, which makes this 128 ms and not 16 ms |
| Whether the stream freezes | P99 and maximum ITL | comparing two servers with different stream intervals |

**P99 ITL describes something every user sees.** ITL percentiles pool the gaps of all requests, and one answer has 499 gaps. The slowest 1% of gaps is about five per answer, so a P99 ITL of 71 ms means that a typical user sees five such pauses. A P99 TTFT of 71 ms means that one user in a hundred waits that long or longer. The usual cause of the long gaps is another chat's prefill in the same step, which [chunked prefill](01_vllm_architecture.md) splits up.

---

## 4. Percentiles, and how many requests P99 needs

Sort the latencies. **P50** is the middle one, and **P99** is the value that 99% of them stay under. The mean is a poor summary, because a few long waits move it.

P99 depends only on the slowest 1% of the sample, so small runs say little about it. If 1% of requests are truly slow, the chance that a run of $`n`$ requests contains none of them is $`0.99^n`$.

| Requests in the window | Requests beyond P99 | Chance of seeing no slow one | The true P99 lies between these points of your sample |
|---:|---:|---:|---|
| 60 | 0.6 | 55% | too few to say |
| 300 | 3 | 5% | P97.7 and the maximum |
| 1,000 | 10 | under 0.01% | P98.3 and P99.7 |
| 10,000 | 100 | none | P98.8 and P99.2 |

The last column is a range of about 95% from the binomial distribution. We use at least 1,000 requests per arrival rate. To claim with 95% confidence that 99% of requests meet a target, you need 299 requests and no miss.

These counts assume independent requests. Requests in one run share a queue, so one burst of arrivals makes dozens of them slow together. **Repeat the run with several seeds** and report the spread. In the simulation, 12 requests per second gives a P99 TTFT of 71, 93, 94 and 207 ms with four seeds, and 742 and 754 ms with two others. A rate that passes in only four runs out of six is not a safe rate. At 11 per second all six seeds stay between 60 and 62 ms.

---

## 5. Little's law: how many chats are in flight

**In flight** means sent and not yet finished. **Little's law** says that the average number in flight equals the arrival rate times the average time each request stays:

```math
N=\lambda\times W
```

It holds for any stable system, whatever the scheduler does. The difficulty is that $`W`$ depends on $`N`$, because every extra chat makes the decode step longer:

```mermaid
flowchart LR
  L["Arrival rate<br/>10 per s"] --> N["Chats in flight<br/>N = rate × W<br/>= 55"]
  N --> S["Decode step<br/>4.8 + 0.088 × N<br/>= 9.6 ms"]
  S --> T["TPOT<br/>step / (1 - 0.13)<br/>= 11.0 ms"]
  T --> W["Time per request<br/>W = 500 × TPOT<br/>= 5.5 s"]
  W -->|"longer stay, more chats"| N
  P["Prefill<br/>10 × 12.8 ms per s<br/>= 13% of the GPU"] --> T
```

Follow the arrow from W back to N. The loop settles at one value of $`N`$. A step reads the weights in 4.8 ms, and each chat adds 0.088 ms to read its own 2,250-token cache. Solving the loop, with TTFT small enough to ignore, gives:

```math
N=\frac{\lambda\times 500\times 4.8\ \text{ms}}{1-\lambda\,(12.8\ \text{ms}+500\times0.088\ \text{ms})}
```

The bracket is **56.8 ms**, the GPU time that belongs to one request alone. It covers the prefill and all the reads of its own cache, which batching cannot share. When $`\lambda\times56.8`$ ms reaches 1, at 17.6 requests per second, $`N`$ goes to infinity. In this model, no batch size gets past that rate.

| Arrival rate | In flight, calculated | In flight, simulated | Time per request | TPOT |
|---:|---:|---:|---:|---:|
| 4 per s | 12 | 13 | 3.1 s | 6.2 ms |
| 8 per s | 35 | 35 | 4.4 s | 8.8 ms |
| 10 per s | 55 | 56 | 5.5 s | 11.0 ms |
| 12 per s | 90 | 88 | 7.5 s | 15.0 ms |
| 13 per s | 119 | 114 | 9.1 s | 18.2 ms |

From 12 to 13 requests per second, an 8% rise adds 29 chats.

Connected users are not chats in flight. Suppose a shopper reads and types for 60 s between messages. At 10 requests per second, $`10\times(60+5.5)=655`$ shoppers are connected, but only 55 chats are on the GPU.

---

## 6. The knee, and why throughput hides it

With at most 128 chats in a step, the server's maximum rate follows from the GPU time each request uses:

```math
12.8\ \text{ms prefill}+\frac{500\times16.0\ \text{ms}}{128}=75.3\ \text{ms}
\quad\Rightarrow\quad \frac{1}{75.3\ \text{ms}}=13.3\ \text{requests per second}
```

If prefill and reads overlapped completely, 128 chats would finish 16.0 per second. A real server falls between the two before launch overhead.

Below the maximum rate, the batch grows until it keeps up. Above it, 128 chats are running, everyone else waits, and the queue grows until the traffic stops. The **knee** is the arrival rate where this changes.

![Simulated finished rate, goodput and P99 TTFT against the offered rate](diagrams/06_knee.svg)

Look at the grey band. The finished rate still rises smoothly through the knee, and P99 TTFT goes from 94 ms to 2 s.

**Goodput** is the number of requests per second that met both request targets, TTFT and TPOT. ITL is checked for the whole run. The [DistServe paper](https://arxiv.org/abs/2401.09670) uses it to compare serving systems, defined there as the highest rate per GPU that keeps a chosen share of requests within the targets.

| Offered rate, simulated | Finished | Goodput | P50 TTFT | P99 TTFT | TPOT |
|---:|---:|---:|---:|---:|---:|
| 8 per s | 8.0 | 8.0 | 25 ms | 52 ms | 8.8 ms |
| 11 per s | 11.0 | 11.0 | 31 ms | 62 ms | 12.9 ms |
| 12 per s | 11.9 | 11.9 | 34 ms | 94 ms | 14.9 ms |
| 13 per s | 13.0 | 8.8 | 54 ms | 2.0 s | 18.5 ms |
| 14 per s | 13.3 | **0.0** | 15.9 s | 30.4 s | 19.3 ms |

1. **Throughput is highest where the service is worst.** At 14 per second the GPU is full, the finished rate is at its maximum, and no request in the window met its TTFT target.
2. **TPOT stops rising at 19 ms, and the excess goes into TTFT.** The limit of 128 protects the chats that are already running. With a limit far above 222 chats, TPOT would break first. [vLLM performance](07_vllm_performance.md) covers that choice.
3. **Past the knee, latency depends on how long you test.** At 14 per second the wait grows by about 53 ms each second. The simulation gives a P99 TTFT of 73 ms after a 15 s run and 30 s after a 10 minute run. A short run can pass at a rate the server cannot hold.

### Finding the knee

```mermaid
flowchart TD
  A["Calculate the maximum<br/>1 / 75.3 ms = 13.3 per s"] --> B["Test 25%, 50%, 75%, 90%,<br/>100% and 110% of it"]
  B --> C{"No errors, 99% met<br/>TTFT and TPOT, and<br/>P99 ITL within 50 ms?"}
  C -->|"yes"| D["Next higher rate"]
  D --> C
  C -->|"no"| E["Stop. Add rates between<br/>the last pass and this one"]
  E --> F{"Does the last pass hold<br/>with 5 or more seeds?"}
  F -->|"no"| G["Step down one rate"]
  G --> F
  F -->|"yes"| H["Report the range:<br/>holds at 11, breaks by 12.5"]
```

Stop at the first failure. In our simulation all six seeds fail at 12.5 per second. If a higher rate then passes, that is noise. If the knee is far below the calculated maximum, go to section 9.

---

## 7. Open and closed loops

An **open loop** sends requests at planned times and ignores the server. A **closed loop** keeps a fixed number of users, and each sends the next request only when the last answer is complete.

```mermaid
flowchart TB
  subgraph O["Open loop: rate is the input"]
    direction LR
    o1["Schedule<br/>14 per s"] --> o2["Queue<br/>grows without limit"] --> o3["Server<br/>13.3 per s"]
  end
  subgraph C["Closed loop: users are the input"]
    direction LR
    c1["128 users"] --> c2["Queue<br/>at most 128"] --> c3["Server<br/>13.3 per s"]
    c3 -->|"answer done,<br/>send the next"| c1
  end
  O ~~~ C
```

Follow the return arrow. When the server slows down, the closed loop sends less, so the offered rate can never exceed what the server finishes. In the simulation, 128 closed-loop users get 13.3 requests per second with a P99 TTFT of 68 ms. By the two request targets the test succeeds, at a rate where an open loop fails.

This effect is known as **coordinated omission**: the client omits the samples that would have been slow. The [wrk2 documentation](https://github.com/giltene/wrk2) describes it for web servers.

![A ten second freeze seen by an open loop and by a closed loop](diagrams/06_open_closed.svg)

Suppose the server freezes for 10 s in a 10 minute test at 10 requests per second. The open loop sends 6,000 requests, and 100 of them arrive during the freeze. The 60 slowest are 1% of the test and waited at least 4 s, so **P99 TTFT is at least 4 s**. A closed loop with 56 users has the same average load. It sends nothing during the freeze, so its P99 TTFT does not change. Each of its 56 running chats records one 10 s gap, which only the maximum ITL shows.

Each loop has a use:

| Question | Loop | Read |
|---|---|---|
| Will public traffic meet its targets? | open, Poisson | goodput, P99 TTFT |
| What is the maximum rate at a fixed batch size? | closed | finished rate, not latency |
| A nightly batch job with 128 workers | closed, because the real client is | time to finish the job |
| Chats with several turns | sessions arrive open, turns inside a session are closed | goodput per turn |

The last row is a *partly open* system, and [this study](https://www.usenix.org/legacy/event/nsdi06/tech/schroeder.html) shows that its behaviour lies between the other two. [Serving with SGLang](05_serving_with_sglang.md) covers how several turns reuse the cache.

---

## 8. Seeds and a contaminated prefix cache

A **seed** fixes the random generator, so the same seed gives the same prompts and the same arrival times. Use this to send identical work to two engines. Do not use it to repeat a run on *one* engine, because the prefix cache still holds the KV of the first run.

We simulate 121 random prompts of 2,000 tokens at 20 per second:

| Run on the same server | Prompt tokens computed | P50 TTFT | P99 TTFT |
|---|---:|---:|---:|
| First, seed 1 | 2,000 | 1,245 ms | 1,963 ms |
| Again, seed 1 | 16 | 14 ms | 27 ms |

The second run looks almost 90 times faster at the median, and it measured the cache. Over 20 seeds the ratio lies between 19 and 131, because the first run asks for slightly more prefill than the server can do and builds a queue. vLLM reuses the first 124 of 125 blocks and [always recomputes at least the last token](https://github.com/vllm-project/vllm/blob/main/vllm/v1/core/kv_cache_manager.py), so 16 tokens are left to compute.

A full chat takes 157 blocks and the pool has 24,795, so about 157 recent chats stay cached. A run of 121 requests fits. A run of 6,000 evicts its own early prompts.

- **Use a new seed for each run**, or reset the cache between runs. The current [vLLM docs](https://docs.vllm.ai/en/latest/benchmarking/cli/) warn that `--seed` defaults to 0, so running the same command twice repeats the same prompts.
- **Do not switch the cache off to be safe.** The store assistant shares 1,536 tokens in production. Fully random prompts would raise its prefill from 12.8 to 55 ms and lower the maximum rate from 13.3 to **8.5 per second**. Give the test the same shared prefix as production and a new tail for every request.
- **Record the hit rate.** Here it should be 1,536 / 2,000 = 77%. Close to 100% means repeated prompts. Close to 0% means that something [breaks the prefix](05_serving_with_sglang.md).

---

## 9. Compare the measurement with the floor

A **floor** is a time that the hardware cannot beat, calculated from bytes and FLOPs. The **overhead ratio** is the measured time divided by the floor.

| Quantity | Floor | How | Value we plan with |
|---|---:|---|---:|
| Decode step, 1 chat | 4.8 ms | 16 GB / 3.35 TB/s | 4.9 ms with its KV |
| Decode step, 128 chats | 16.0 ms | 53.7 GB / 3.35 TB/s | 16.0 ms |
| Prefill, 464 tokens | 7.5 ms | 7.4 TFLOP / 989 TFLOPS | 12.8 ms |
| Prefill, 2,000 tokens | 32 ms | 32 TFLOP / 989 TFLOPS | 55 ms |

Start every benchmark with one request on an idle server:

```mermaid
flowchart TD
  A["Measured / floor<br/>one request, idle server"] --> B{"Below 1?"}
  B -->|"yes"| C["The work did not happen.<br/>Cached prompt,<br/>quantized weights,<br/>chunks counted as tokens,<br/>or a wrong floor"]
  B -->|"no"| D{"Above about 2?"}
  D -->|"no"| E["Plausible.<br/>Start the sweep"]
  D -->|"yes"| F{"Does the step time stay flat<br/>from 1 to 16 chats?"}
  F -->|"yes"| G["Fixed overhead per step:<br/>launches, scheduling,<br/>Python"]
  F -->|"no"| H["Per-token cost:<br/>attention kernel,<br/>clock speed,<br/>missing CUDA graph"]
```

The limit of 2 is our own rule. A TTFT of 20 ms for an uncached 2,000-token prompt is wrong, because the arithmetic alone takes 32 ms. Now suppose a decode step with 1 chat takes 14 ms, a ratio of 2.9, and stays near 14 ms with 16 chats. Most of that is a fixed cost, so adding chats is nearly free and faster memory would not help.

---

## 10. Comparing two engines fairly

Each row below can produce a difference that looks like an engine difference.

| Keep equal | Why it moves the result | vLLM and SGLang flags |
|---|---|---|
| Client | each tool samples arrivals and ITL in its own way | use one tool for both |
| Weights and precision | FP8 against BF16 changes the bytes per step | same checkpoint, same dtype |
| KV pool in tokens | the memory fractions cover different things, so compare the logged token count | `--gpu-memory-utilization`, `--mem-fraction-static` |
| Most chats in a step | trades TTFT against TPOT | `--max-num-seqs`, `--max-running-requests` |
| Prefill tokens per step | sets the length of the ITL spikes | `--max-num-batched-tokens`, `--chunked-prefill-size` |
| Largest recorded CUDA graph | larger batches run with more launch overhead | `--max-cudagraph-capture-size`, `--cuda-graph-max-bs-decode` |
| Attention kernel | different GPU code for the same maths | `--attention-backend` on both |
| Prefix cache | on for both, in the same state | reset it, or use a new seed |
| Tokens per chunk | changes ITL, not TPOT | `--stream-interval` on both |
| Requests | same seed, so same prompts and arrival times | `--seed` in the client |

Flag names are from the current [vLLM](https://docs.vllm.ai/en/latest/cli/serve/) and [SGLang](https://docs.sglang.io/advanced_features/server_arguments.html) references. Defaults differ and change between versions, so write every value out. [SGLang performance](09_sglang_performance.md) shows how much the attention kernel can matter.

**Matched settings show what the engine's code contributes. They do not show which engine to buy.** To choose an engine, give each engine the same tuning effort and compare goodput at the same targets.

### The official tools

Both projects ship a load generator for OpenAI-compatible servers. This command sends the store assistant's traffic with [`vllm bench serve`](https://docs.vllm.ai/en/latest/cli/bench/serve/):

```bash
vllm bench serve --backend openai --base-url http://localhost:8000 \
  --model meta-llama/Llama-3.1-8B-Instruct --dataset-name random \
  --random-prefix-len 1536 --random-input-len 464 --random-output-len 500 \
  --ignore-eos --request-rate 11 --num-prompts 6600 --num-warmups 32 --seed 7 \
  --percentile-metrics ttft,tpot,itl,e2el --metric-percentiles 50,99 \
  --goodput ttft:500 tpot:30 --save-result --save-detailed
```

The printed metrics cover the whole run, fill and drain included. Compute the window yourself from the file that `--save-detailed` writes, and check P99 ITL separately. The [warm-up requests carry their own cache salt](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/benchmarks/serve.py), so the first measured request still computes the shared prefix.

The default request rate is `inf`, which sends all requests at once. Its TTFT percentiles then describe a backlog and not your users.

To test SGLang with the same client, change the base URL. SGLang's own tool is [`python -m sglang.benchmark.server_traffic`](https://docs.sglang.io/developer_guide/bench_serving.html) in the current docs. Older releases call it `sglang.bench_serving`. Its `generated-shared-prefix` dataset produces the same traffic shape, and it also accepts `--request-rate`, `--flush-cache` and `--goodput`.

Their current source code shows three differences that matter:

- **Offered load.** [vLLM's client](https://github.com/vllm-project/vllm/blob/main/vllm/benchmarks/serve.py) rescales the random arrival times so that the run offers the requested rate. [SGLang's client](https://github.com/sgl-project/sglang/blob/main/python/sglang/benchmark/server_traffic.py) does not. With 60 requests, the real rate of an unscaled run varies by about 13% from seed to seed.
- **ITL.** vLLM's client records the gap between chunks. SGLang's divides the gap by the tokens in the chunk when the server reports speculative decoding.
- **Concurrency limit.** With `--max-concurrency`, both hold requests back in the client, so an open loop becomes a closed one at the limit. vLLM's client starts the TTFT clock after that wait. Add `client_queue_time` to `--percentile-metrics` to see it.

---

## 11. Using these numbers

### How many GPUs for 60 requests per second?

A closed-loop test reports 13.3 per GPU, and 60 / 13.3 = 4.5 suggests 5 GPUs. Each would then receive 12 per second, the rate at which two of six simulated seeds missed the TTFT target. Use the rate that held for every seed, 11, and keep 20% free for bursts: 60 / 8.8 = 6.8, so **7 GPUs**. At USD 2.50 per hour that is USD 17.50 per hour for 216,000 requests, or USD 0.081 per 1,000.

### A vendor quotes 6,600 output tokens per second. Is that good?

For our workload, 13.3 × 500 = 6,650 tokens per second is the maximum at 128 chats, so the figure is plausible and was taken at saturation. At the rate that passes, the output is 11 × 500 = 5,500. Ask for the prompt and answer lengths, the arrival process, the P99 TTFT and the cache hit rate.

### Engine B is 8% faster in one run of 60 requests. Should we switch?

No. The number of random arrivals in such a run already varies by about 13%, and there is a 55% chance that it contains no request beyond the true P99. Run both engines with the same five seeds and at least 1,000 requests each, and compare the pairs. Switch only if B wins in every pair and by more than the spread between seeds.

### What should the server do past the knee?

Reject the excess early. At 14 per second without a limit, the queue grows and goodput falls to 0. If a gateway admits 12 per second and answers the other 2 with "busy, retry", 86% of requests are served, nearly all within target. Count the rejected ones as misses. A quick refusal for 14% of users is better than a long wait for all of them.

### Would a higher limit on running chats help?

A little. TPOT reaches 30 ms at about 222 chats. With that limit, all six simulated seeds pass at 13 per second, against 11 with a limit of 128. The stream is slower, with a TPOT of about 18 ms at 13 per second against 13 ms at 11. [vLLM performance](07_vllm_performance.md) chooses 192, to leave room for overhead.

---

## 12. A simulation

This program models one engine with a queue, a limit of 128 chats, up to 2,048 prefill tokens per step, and a step time equal to bytes / bandwidth plus prefill. 

```python
import heapq, random

def run(rate=0, users=0, prefill=464, seconds=600, cap=128, seed=1):
    rng, clock, t, step, ctx, i = random.Random(seed), 0.0, 0.0, 0, 0, 0
    arrivals = [0.0] * users                      # closed loop: one per user
    while rate and (clock := clock + rng.expovariate(rate)) < seconds:
        arrivals.append(clock)                    # open loop: fixed in advance
    running, done = [], []
    while i < len(arrivals) or running:
        if not running:
            t = max(t, arrivals[i])               # idle until the next arrival
        n = 0                                     # prompts admitted in this step
        while (i + n < len(arrivals) and arrivals[i + n] <= t
               and len(running) + n < cap and (n + 1) * prefill <= 2048):
            n += 1
        read = (16e9 + ctx * 131072) / 3.35e12 if running else 0
        t += read + n * prefill * 27.5e-6         # one decode step + new prompts
        step, ctx = step + 1, ctx + len(running) + n * 2001
        while running and running[0][0] == step:  # this chat has its 500 tokens
            _, sent, first = heapq.heappop(running)
            ctx -= 2500
            done.append((sent, first - sent, (t - first) / 499, t))
            if users and t < seconds:
                arrivals.append(t)                # closed loop: user sends again
        for sent in arrivals[i:i + n]:
            heapq.heappush(running, (step + 499, sent, t))
        i += n
    a, span = seconds / 6, seconds * 5 / 6        # drop warm-up and drain
    win = [d for d in done if a <= d[0] < seconds]
    good = sum(d[1] <= 0.5 and d[2] <= 0.03 for d in win)
    ttft = sorted(d[1] * 1e3 for d in win)
    return (sum(a <= d[3] < seconds for d in done) / span, good / span,
            ttft[len(ttft) // 2], ttft[int(len(ttft) * 0.99)])

print("load               finished  good  P50 TTFT  P99 TTFT ms")
for name, load in [(f"open {r} req/s", dict(rate=r)) for r in (8, 11, 12, 13, 14)] + [
        ("closed 128 users", dict(users=128))]:
    print(f"{name:18}" + "{:9.1f}{:6.1f}{:10.0f}{:10.0f}".format(*run(**load)))
```

It prints:

```text
load               finished  good  P50 TTFT  P99 TTFT ms
open 8 req/s            8.0   8.0        25        52
open 11 req/s          11.0  11.0        31        62
open 12 req/s          11.9  11.9        34        94
open 13 req/s          13.0   8.8        54      1988
open 14 req/s          13.3   0.0     15888     30393
closed 128 users       13.3  13.3        67        68
```

It leaves out launch overhead, the network, variable lengths and evictions, which lower the knee of a real server. Replace the two time constants with your own one-request measurements. Set `prefill=2000` to see the knee move to about 8 requests per second.

The program does not print ITL. The same model gives a P99 ITL of at most 35 ms at 11 per second over six seeds. In the closed loop it is 68 ms, because all users start together and all answers have the same length, so four prompts often share a step.

### Numbers to remember

| Quantity | Value |
|---|---|
| GPU time per store assistant request, 128 chats | 12.8 + 62.5 = 75.3 ms |
| Maximum rate with 128 chats | 13.3 requests per second |
| Rate that passes with all six seeds, simulated | 11 requests per second |
| Chats in flight at 10 per second | 55 |
| Requests per arrival rate for a usable P99 | 1,000 or more, with several seeds |

### Where this connects

| Document | What it adds |
|---|---|
| [Foundations](00_foundations.md) | the step-time and prefill formulas behind every floor here |
| [vLLM architecture](01_vllm_architecture.md) | the queue, the token budget and the scheduler that produce these latencies |
| [Serving with vLLM](04_serving_with_vllm.md) | how a streamed response is built on the server |
| [Serving with SGLang](05_serving_with_sglang.md) | traffic with several turns and what breaks a shared prefix |
| [vLLM performance](07_vllm_performance.md) | which setting moves TTFT, TPOT and the knee |
| [SGLang performance](09_sglang_performance.md) | queue order, and the attention kernel as a hidden difference |

**Next:** [vLLM performance](07_vllm_performance.md) uses this method to tune one server, one setting at a time.
