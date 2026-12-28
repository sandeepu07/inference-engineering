# Serving with SGLang: programs that reuse their own prefixes

An agent that calls the model ten times in one conversation sends 33,500 prompt tokens. With SGLang's prefix cache the GPU computes 2,633 of them, which is 92% less work. One changed token near the top of the prompt removes almost all of that saving.

Our view:

- **Count computed tokens, not sent tokens.** Computed = prompt − cached. That difference sets TTFT and most of the prefill cost of an agent.
- **Prompt layout is a serving decision.** Put stable text first, append new text, and never edit what is already there.
- **Size the pool for conversations that are waiting, not only for those that are running.** History that is evicted before the customer replies has to be computed again.
- **The API you use matters less than the order of your requests.** A plain Python loop gets the same reuse as an SGLang program if it sends the shared part first.

Latencies, token counts and capacities below are calculated from the [reference setup](00_foundations.md#1-the-reference-setup): Llama 3.1 8B in BF16 on one H100, a 52 GB KV pool, and prefill at 27.5 µs per token. We checked flags and behaviour against the SGLang documentation and source in December 2026.

---

## 1. Two endpoints, one engine

SGLang keeps the KV of finished and running requests in a radix tree, a tree whose edges are runs of token IDs. A new request walks the tree from the root and reuses the KV of every token that matches. [SGLang architecture](03_sglang_architecture.md) explains how the tree splits, locks and evicts. This document is about what you send to it.

Requests can enter in two ways:

```mermaid
flowchart LR
  A["Web app<br/>list of messages"] --> C["/v1/chat/completions<br/>applies the chat template"]
  B["Program or script<br/>exact text or token IDs"] --> G["/generate<br/>applies no template"]
  C --> T["Token IDs<br/>2,000 per request"]
  G --> T
  T --> S["Scheduler<br/>match in the tree"]
  S --> R[("One radix tree<br/>396,728 slots")]
  S --> P["GPU computes<br/>prompt − cached"]
```

Look at where the two paths meet. The tree stores token IDs and does not know which endpoint produced them. A prefix that enters through one endpoint is a hit for the other, provided the token IDs are identical.

| | [OpenAI-compatible](https://docs.sglang.io/docs/basic_usage/openai_api_completions) | [Native `/generate`](https://docs.sglang.io/docs/basic_usage/native_api) |
|---|---|---|
| You send | messages, tools, a response format | `text` or `input_ids`, plus `sampling_params` |
| Who adds the role markers | the server, from the model's template | you |
| Tool calls parsed into fields | yes | no, you get text |
| Cached-token count | in `usage`, if the server runs with `--enable-cache-report` | always in `meta_info.cached_tokens` |
| Choose it for | chat products, agents, anything that may move to another engine | evaluation, scoring, warming the cache, exact control of tokens |

We use the OpenAI-compatible endpoint for products. The native endpoint moves the chat template into your code, and small mistakes there raise no error. For example, Llama 3.1's tokenizer adds a begin-of-text token by itself. If you send `text` that already starts with `<|begin_of_text|>`, the prompt starts with two of them. It then matches only the first token of what the other endpoint stored, and the GPU computes the other 2,000. Send `input_ids` when you need certainty.

[Serving with vLLM](04_serving_with_vllm.md) covers templates, streaming, sampling, constrained output and tool parsing. SGLang does the same jobs with different flag names.

---

## 2. A conversation resends everything

The model keeps no state between requests, so each turn sends the whole conversation again. The cache decides how much of it is computed again.

Take the store assistant, a support chat for an online shop. Its first 1,536 tokens (policies, tone, tool descriptions) are the same for every customer. The first request has 2,000 tokens, each answer has 500, and we assume that each follow-up message adds 100 tokens including its role markers.

![Tokens sent and computed on five turns of one chat](diagrams/05_turns.svg)

The blue and green parts grow on every turn, but the orange part does not.

| Turn | Prompt tokens | Cached | Computed | Prefill with no reuse | Prefill with reuse |
|---:|---:|---:|---:|---:|---:|
| 1 | 2,000 | 1,536 | 464 | 55 ms | 12.8 ms |
| 2 | 2,600 | 2,499 | 101 | 72 ms | 4.8 ms |
| 3 | 3,200 | 3,099 | 101 | 88 ms | 4.8 ms |
| 4 | 3,800 | 3,699 | 101 | 105 ms | 4.8 ms |
| 5 | 4,400 | 4,299 | 101 | 121 ms | 4.8 ms |
| **Total** | **16,000** | **15,132** | **868** | **440 ms** | **32 ms** |

Two details explain the numbers.

**The computed count is 101, not 100.** Turn 1 leaves 2,000 + 499 tokens in the tree. The last token the model writes, usually the end-of-turn marker, is sampled but [not kept](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/mem_cache/common.py), so the next turn computes it. An identical prompt also computes one token, because the engine needs the output at the last position to choose the first answer token.

**Reuse stops reducing latency below about 175 tokens.** A prefill step still reads all 16 GB of weights, which takes 4.8 ms. At 27.5 µs per token, 175 tokens take the same time. Going from 2,600 computed tokens to 101 saves 67 ms, and going from 101 to 1 saves nothing on an idle GPU.

```math
t_{prefill}\ \approx\ \max\left(27.5\,\mu\mathrm{s}\times\text{computed tokens},\ \ \frac{16\ \text{GB}}{3.35\ \text{TB/s}}=4.8\ \text{ms}\right)
```

Prefix reuse does not make decode cheaper. The step still [reads every cached token of every chat](00_foundations.md#7-how-batching-raises-throughput-and-its-limit), so a long conversation decodes more slowly however well it is cached.

---

## 3. Agent loops multiply the prompt

An **agent loop** calls the model, runs the tool the model asked for, appends the result and calls the model again. Each step resends everything before it.

Assume that each step adds 300 tokens: a 60-token tool call written by the model and a 240-token tool result.

```mermaid
sequenceDiagram
  participant A as Your agent code
  participant S as SGLang
  participant D as Order database
  A->>S: Step 1: 2,000 tokens
  Note over S: 1,536 cached, 464 computed, 12.8 ms
  S->>A: tool call: look up the order (60 tokens)
  A->>D: run the tool
  Note over S: branch is idle, KV stays in the tree
  D->>A: result (240 tokens)
  A->>S: Step 2: 2,300 tokens
  Note over S: 2,059 cached, 241 computed, 6.6 ms
  S->>A: next tool call
  Note over A,S: ... steps 3 to 9 ...
  A->>S: Step 10: 4,700 tokens
  Note over S: 4,459 cached, 241 computed, 6.6 ms
  S->>A: answer to the customer
```

Your code runs the tool, not the server. Meanwhile no request holds the branch, so its KV can be evicted (section 5).

With $`n`$ steps, a first prompt of $`P`$ tokens and $`a`$ new tokens per step, sent tokens grow with the square of $`n`$ and computed tokens grow in proportion to it:

```math
\text{sent}=nP+a\,\frac{n(n-1)}{2}\qquad\qquad \text{computed}\approx (P-1536)+(n-1)(a_{tool}+1)
```

Here $`a_{tool}`$ is the 240-token tool result. The model's own 60 tokens are already in the tree.

| Steps | Sent | Computed | Saved | Prefill, no reuse | Prefill, with reuse |
|---:|---:|---:|---:|---:|---:|
| 3 | 6,900 | 946 | 86% | 190 ms | 26 ms |
| 10 | 33,500 | 2,633 | 92% | 921 ms | 72 ms |
| 40 | 314,000 | 9,863 | 97% | 9,960 ms | 339 ms |

The last row includes the extra attention work of [long prompts](00_foundations.md#6-compute-bound-or-memory-bound), because the context reaches 13,700 tokens. In the other rows that adds less than 11%, and we leave it out.

At step 10, reuse cuts the prefill part of TTFT from 129 ms to 6.6 ms.

The effect on capacity is larger than the effect on one customer's wait. With 64 agents running at an average context of 3,380 tokens, a decode step reads 44 GB and takes 13.2 ms, or about 4,830 tokens/s. The 600 tokens that one ten-step agent writes therefore use 124 ms of GPU time. Without reuse, that agent costs 921 + 124 = 1,045 ms. With reuse it costs 72 + 124 = 196 ms. **One GPU completes about 5.3 times as many agent conversations.**

As a published reference point, the [SGLang paper](https://arxiv.org/abs/2312.07104) reports a 74.1% cache hit rate for Vicuna-33B over a month in Chatbot Arena, with first-token latency reduced by 1.7× on average.

---

## 4. What breaks a prefix

A key and a value depend on [every token before them](00_foundations.md#3-attention-and-why-the-kv-cache-works). If token 10 changes, the KV of tokens 11 onwards is different, even where the text is the same. The match therefore stops at the first difference.

![Matched and recomputed tokens after six kinds of change](diagrams/05_prefix_breaks.svg)

The table uses turn 2 (2,600 tokens, 101 computed when nothing breaks) unless it says otherwise. The positions are our own examples.

| What changed | Match stops at | Computed | Who pays |
|---|---:|---:|---|
| Nothing, next turn of the chat | 2,499 | 101 | expected |
| Same 2,000-token prompt sent twice (a retry) | 1,999 | 1 | expected |
| Clock time in the first line | 10 | 2,590 | every request |
| Customer's name in the first line | 10 | 1,990 on turn 1 instead of 464 | every new customer |
| Tool list in a different order, from token 900 | 900 | 1,700 | every request that lands on another order |
| One policy paragraph edited, at token 1,500 | 1,500 | 1,100 | every open chat, once |
| Oldest exchange dropped on turn 5 to save context | 1,536 | 1,900 instead of 101 | every turn while you keep dropping |
| Earlier reasoning text removed by the template | 2,000 | 200 instead of 101 | the first request after each customer message |
| Different LoRA adapter | 0 | 2,600 | the first request per adapter |
| Different `cache_salt` | 0 | 2,600 | the first request per salt |

Four of these are easy to miss because your own code looks unchanged.

**The chat template adds text.** The [Llama 3.2 template](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct) writes today's date into the system header when the runtime supplies a clock, so every prefix changes at midnight. That costs one cold request per prefix per day and is acceptable. A template or framework that writes the time to the second is not.

**Reasoning models rewrite history.** [Qwen3's template](https://huggingface.co/Qwen/Qwen3-8B) removes the thinking text of earlier turns once the customer sends a new message. The new prompt stops matching where the last answer began. The table assumes that 400 of the 500 answer tokens were thinking. The next prompt has 2,200 tokens, matches 2,000 and computes 200. If the last customer message started a long tool loop, everything after that message is computed again.

**Tool calls take a round trip through JSON.** The server parses the model's text into fields, your code sends the fields back, and the template turns them into text again. If spacing or key order differs from what the model wrote, the match stops at the tool call.

**A sliding window of history breaks the prefix on every turn.** Dropping the oldest exchange each turn costs 1,900 tokens, or 52 ms, each time. Dropping the two oldest exchanges together costs 1,300 tokens once, and the following turns compute about 101 again. In our example the oldest exchange also contains the order details, so keep those in a summary.

### Layout rules

1. Order the prompt by how often each part changes: policies and tools, then tenant or region, then the customer, then the conversation, then the newest message.
2. Put dates, request IDs and retrieved documents in the newest message.
3. Serialize tools and JSON in one fixed order with one fixed set of separators.
4. Append to history. Never edit it in place. Compact it rarely and in one large cut.
5. Check the result. Log prompt and cached tokens per request, and alert when a second turn computes more than a few hundred tokens.

vLLM follows the same rules but matches in whole 16-token blocks, so each of its matches rounds down. On turn 2 it reuses 156 blocks, or 2,496 tokens, instead of 2,499. `cache_salt` is a string you can attach to a request to keep one tenant's cached prefixes apart from another's. It gives isolation and costs one cold prefix per tenant.

---

## 5. When the pool cannot hold everyone's history

Finished conversations stay in the tree until their slots are needed. SGLang then removes the ends of branches that no running request holds, [least recently used first](https://docs.sglang.io/docs/advanced_features/radix_eviction_policy) by default.

```mermaid
stateDiagram-v2
  [*] --> Running: turn 1 computes 464
  Running --> Idle: request finishes, lock released
  Idle --> Running: next turn in time, computes 101
  Idle --> Evicted: unused longest and slots needed
  Evicted --> Running: turn 5 computes 2,864
  note right of Running
    locked, cannot be evicted
  end note
  note right of Idle
    the customer is typing
    or a tool is running
  end note
```

The important state is `Idle`. Capacity plans usually count running chats and leave this one out.

### The working-set rule

The **working set** is all the KV that will be used again soon. Pick the pause you want a conversation to survive. In that time, every conversation that takes a turn puts its history ahead of the idle one in the eviction order. The idle conversation survives while they all fit:

```math
\text{window}=\frac{\text{slots}-\text{shared prefix}}{\text{turns per second}\times\text{private tokens per conversation}}
```

**Private tokens** are the context minus the shared prefix. Over our five turns the average context after an answer is 3,700 tokens, so 2,164 are private. At 5 turns per second:

```math
\frac{396{,}728-1{,}536}{5\times 2{,}164}\approx 37\ \text{seconds}
```

A customer who takes a minute to reply usually finds the history gone. The next program checks this rule with a least-recently-used cache, one new conversation per second and random pauses. It treats each turn as instantaneous and evicts a conversation whole. The engine trims branches from the end, so its results would fall off more gradually.

```python
import heapq, random
from collections import OrderedDict

SLOTS, SHARED = 396_728, 1_536        # 52 GB pool; the common prefix is stored once

def cached_share(pause, slots=SLOTS, starts_per_s=1, seconds=3_000):
    """Share of prompt tokens found in the tree. Each conversation has 5 turns."""
    rng, tree, used, sent, hit = random.Random(1), OrderedDict(), 0, 0, 0
    todo, clock = [], 0.0
    for chat in range(starts_per_s * seconds):
        clock += rng.expovariate(starts_per_s)
        heapq.heappush(todo, (clock, chat, 0))
    while todo:
        now, chat, turn = heapq.heappop(todo)
        prompt = 2_000 + 600 * turn
        kept = tree.pop(chat, 0)      # this conversation's own branch, if still there
        sent, hit = sent + prompt, hit + SHARED + kept
        tree[chat] = prompt + 499 - SHARED      # the last answer token is not kept
        used += tree[chat] - kept
        while used > slots - SHARED:  # drop the branch unused for longest
            used -= tree.popitem(last=False)[1]
        if turn < 4:
            heapq.heappush(todo, (now + pause * rng.uniform(0.5, 1.5), chat, turn + 1))
    return hit / sent

private = 3_700 - SHARED              # average context after a turn, minus the prefix
print(f"window: {(SLOTS - SHARED) / (5 * private):.0f} s")                    # 37 s
for pause in (15, 30, 45, 60, 120):   # 95%, 94%, 67%, 56%, 49%
    print(f"pause {pause:3d} s: {cached_share(pause):.0%} of prompt tokens cached")
print(f"pause 120 s, 4x the slots: {cached_share(120, 4 * SLOTS):.0%}")       # 95%
```

![Cached share of prompt tokens against the pause between turns](diagrams/05_pause_window.svg)

The share falls around the calculated window and levels off at about 49%, because every request uses the shared prefix. A dashboard that shows a steady 50% hit rate can hide the loss of every conversation's history.

To survive a 120-second pause at this rate you need 120 × 5 × 2,164 = 1.3 million slots, or 170 GB. That is more than three pools. You have four options:

- **Keep idle history in CPU memory.** [HiCache](https://docs.sglang.io/docs/advanced_features/hicache) (`--enable-hierarchical-cache`) copies KV to host memory. Restoring 2,164 tokens is 284 MB, which takes about 4.4 ms at 64 GB/s. Recomputing them takes 60 ms.
- **Shorten the private part.** Summarize tool results before you append them.
- **Protect open sessions.** [`--enable-session-radix-cache`](https://docs.sglang.io/docs/advanced_features/session_radix_cache) evicts KV that no open session refers to first. Your application must send a `session_id` and close the session when it ends.
- **Send each conversation back to the GPU that holds it** when you run several.

### A flood of distinct documents

Suppose a nightly job summarizes product reviews on the same server, 8,000 tokens per document and nothing in common. Fifty documents need 400,000 slots, more than the whole pool. A prompt of that length takes about 250 ms to prefill, 13% more than 27.5 µs per token gives. All fifty are in the pool after 12 seconds, and by then every idle conversation is gone.

The shared prefix survives only if chats keep using it. A running chat locks it, and each new chat makes it recent again. If no chat is running during those 12 seconds, the prefix is evicted too, and the next customer computes 2,000 tokens instead of 464.

We run such jobs on another server or in another time window. If they must share one, the `slru` policy protects branches that have been reused at least twice, so documents read once are evicted first.

---

## 6. SGLang programs: gen, select and fork

SGLang also has a [frontend language](https://docs.sglang.io/docs/references/frontend/frontend_tutorial). A program is a Python function that builds one prompt and leaves named gaps:

- **`gen`** asks the model to write text into a gap.
- **`select`** fills a gap with one of your choices. It scores them and writes nothing.
- **`fork`** copies the prompt so far into several branches that continue in parallel.

The function runs in your process and sends ordinary requests to `/generate`. The engine sees no program, only prompts that share prefixes.

```text
@sgl.function
def triage(s, prompt):
    s += sgl.user(prompt)                                   # 2,000 tokens, 1,536 shared
    s += sgl.assistant(sgl.select("team", choices=TEAMS))   # 4 choices
    branches = s.fork(3)
    for b, task in zip(branches, ["Reply", "Internal note", "Refund decision"]):
        b += sgl.user(task + INSTRUCTIONS)                  # 40 tokens each
        b += sgl.assistant(sgl.gen("out", max_tokens=60))
```

Read as a data flow, each arrow below is KV that the next step reuses:

```mermaid
flowchart TB
  P["Customer prompt, 2,000 tokens<br/>1,536 cached, computes 464"] --> S1["select: 4 choices scored together<br/>computes 4 × 4 = 16"]
  S1 --> C["fork: send the text so far first<br/>computes 1 to 3"]
  C --> F1["Reply<br/>computes 40"]
  C --> F2["Internal note<br/>computes 40"]
  C --> F3["Refund decision<br/>computes 40"]
  F1 --> J["Your Python joins the results"]
  F2 --> J
  F3 --> J
```

The program computes about 600 prompt tokens. Four separate requests, one to classify and three to write, would send 2,000 + 3 × 2,042 = 8,126 and compute all of them on a server without a prefix cache. That is more than 13 times as many.

Before the branches start, the frontend [sends the common text with `max_new_tokens` set to 0](https://github.com/sgl-project/sglang/blob/main/python/sglang/lang/backend/runtime_endpoint.py). The KV is then in the tree when the three requests arrive. Without that request, branches that start together can all miss, because none of them has finished prefill when the others are matched.

You can do the same from any client. Send the shared prefix once, wait, then send the branches at the same time.

### How select scores choices

`select` does not mask tokens and sample, which is how [constrained decoding](04_serving_with_vllm.md) works. It appends each choice to the prompt, runs prefill on all of them and reads the log-probability of each choice's tokens. With the default method, `token_length_normalized`, the best **average per token** wins.

That average can favour long labels. Suppose the model gives these probabilities:

| Choice | Token probabilities | Probability of the whole label | Average log-probability |
|---|---|---:|---:|
| `shipping` | 0.40 | **0.40** | −0.92 |
| `payment dispute` | 0.18, then 0.99 | 0.18 | **−0.86** |

`select` returns `payment dispute`, although the model finds `shipping` more than twice as likely. The second token was easy to guess after the first, and it raised the average. The [documentation](https://docs.sglang.io/docs/references/frontend/choices_methods) describes this weakness and offers `greedy_token_selection`, which compares the first token first, and `unconditional_likelihood_normalized`, which costs one more request. Our rule is to use short labels of equal token length, such as A, B, C and D, and to map them to names in code.

| Use | When |
|---|---|
| `select` | you need a score for every choice, for thresholds or evaluation |
| Regex or JSON constraint | you need a valid value inside a longer answer |
| `gen` in plain Python over the OpenAI-compatible endpoint | production agents, adapters, tools, or more than one engine |

The last row is our default. In the current source, `gen` has no argument for choosing an adapter, and a program written in the frontend language is harder to move to another engine. We use the language for evaluation scripts and for trying out branching prompts.

---

## 7. Why adapters cannot share KV

A LoRA adapter adds a small matrix product to some of the base model's weights. [Serving with vLLM](04_serving_with_vllm.md) covers the maths and how one batch mixes adapters. What matters for the cache is that the same token produces different keys and values under each adapter.

Even an adapter that does not touch the K and V matrices changes the output of the first layer it modifies. Every later layer computes its keys and values from that changed output. Reusing the base model's KV would mix two models in one answer.

SGLang prevents this by adding the adapter's ID to [the key it uses to search the tree](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/managers/req.py). Identical text under two adapters goes into two separate branches:

```mermaid
flowchart TB
  R(("root")) --> B["base model<br/>1,536-token prefix<br/>201 MB"]
  R --> A1["adapter: returns<br/>same 1,536 tokens<br/>201 MB"]
  R --> A2["adapter: fraud<br/>same 1,536 tokens<br/>201 MB"]
  B --> B1["customers on base<br/>464 computed"]
  A1 --> A11["customers on returns<br/>464 computed"]
  A2 --> A21["customers on fraud<br/>464 computed"]
```

The three middle boxes hold the same text and share nothing. Their memory adds up:

| Adapters in use, plus base | Prefix copies | Slots | Memory | Share of the pool |
|---:|---:|---:|---:|---:|
| 0 | 1 | 1,536 | 0.2 GB | 0.4% |
| 7 | 8 | 12,288 | 1.6 GB | 3% |
| 100 | 101 | 155,136 | 20.3 GB | 39% |

Three rules follow. Do not switch adapters in the middle of a conversation, because the new adapter starts from zero. If an adapter was trained on your policies, remove those policies from its prompt. If the adapters differ only in tone, put the tone in the customer part of the prompt and use the base model.

The adapter is chosen with `model="base-model:adapter-name"` on the OpenAI-compatible endpoint and with `lora_path` on the native one. In the [current docs](https://docs.sglang.io/docs/advanced_features/lora), `--max-device-loras` sets how many adapters one batch can mix. The default is 8 and includes the base model.

---

## 8. Memory fraction and the request cap

SGLang and vLLM both take a memory fraction, but the two fractions do not cover the same things. [`--mem-fraction-static`](https://docs.sglang.io/docs/advanced_features/hyperparameter_tuning) covers the weights and the KV pool only. Activations and CUDA graphs must fit in what is left over.

![What the vLLM and SGLang memory fractions cover on one H100](diagrams/05_memory_fraction.svg)

Compare the black lines. A vLLM budget of 0.90 and an SGLang fraction of 0.85 give the same 52 GB pool. If you copy 0.90 from one to the other, SGLang builds a 56 GB pool and leaves 8 GB for everything else.

If you do not set the fraction, SGLang [estimates it](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/arg_groups/memory_hook.py). For Llama 3.1 8B on one H100, the current source reserves:

```math
\underbrace{8{,}192\times1.5}_{\text{prefill chunk}}+\underbrace{256\times2}_{\text{decode graphs}}+\underbrace{464}_{\text{prefill graphs}}+\underbrace{512+128}_{\text{fixed}}=13{,}904\ \text{MiB}
```

The card reports 81,559 MiB, so the fraction is (81,559 − 13,904) / 81,559 ≈ 0.83. In the 80 GB arithmetic of this series that is a 50.4 GB pool, or 384,521 slots. We set 0.85 to get 52 GB. The startup log prints `available_gpu_mem`, and the documentation recommends leaving 5 to 8 GB.

### The default request cap is too high

The cap on running requests also has a default. The [current source](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/mem_cache/kv_cache_configurator/configurator.py) computes slots ÷ context length × 512, then keeps the result between 2,048 and 4,096:

```math
\frac{396{,}728}{131{,}072}\times512\approx1{,}550\ \rightarrow\ 2{,}048
```

At 2,500 tokens per chat, only 158 chats fit. With the shared prefix stored once, (396,728 − 1,536) / 964 = **409 chats** fit.

Step time becomes the limit even earlier. With 409 chats at an average context of 2,250 tokens, a decode step reads 137 GB and takes about 41 ms, because sharing saves memory and not reads. Choose the cap from a latency target.

Suppose we want an average gap of 25 ms between tokens. Reading the weights takes 4.78 ms of each step, and each chat adds 0.088 ms of KV reads. New prompts take time too. A finished chat is replaced once every 500 steps by a prompt with 464 tokens to compute, which adds 0.026 ms per chat and step:

```math
\frac{25-4.78}{0.088+0.0255}=178\ \text{chats}
```

This adds prefill time to decode time, the cautious one of the two models that [vLLM performance](07_vllm_performance.md) compares. Without the prefill term the result would be 229 chats, and their real average gap would be 31 ms.

Longer conversations lower the cap. In our five-turn chats the average context while answering is 3,450 tokens, and the same formula gives 140 chats. We start at 178, go down to 140 if most customers reach five turns, and let the rest of the pool hold idle history.

This launch command follows from the numbers in this document:

```bash
sglang serve \
  --model-path meta-llama/Llama-3.1-8B-Instruct \
  --mem-fraction-static 0.85 \
  --max-running-requests 178 \
  --enable-cache-report \
  --enable-metrics
```

By default SGLang stops all running chats while it prefills. If long prompts share this server, read [SGLang performance](09_sglang_performance.md#2-chunk-size-and-mixed-chunk) before you launch. That document also tunes the queue policy, and [vLLM performance](07_vllm_performance.md) does the same budget for vLLM.

---

## 9. Using these numbers

### The hit rate fell from 90% to 55% at the evening peak. Nothing was deployed. Why?

Check the window before you look for a prompt bug. If traffic doubles from 5 to 10 turns per second, the window halves to 18 seconds, and ordinary typing pauses exceed it. A prompt bug gives a sudden drop at the time of a release and also lowers the hit rate of new chats. A pool that is too small gives a drop that follows traffic, and new chats still match 1,536 tokens.

```mermaid
flowchart TD
  A["Hit rate is lower<br/>than expected"] --> B{"Do new chats still<br/>match 1,536 tokens?"}
  B -->|"no"| C["Prefix changed at the top:<br/>date, tool order, template,<br/>adapter, salt"]
  B -->|"yes"| D{"Does a second turn sent<br/>after 1 s compute about 101?"}
  D -->|"no"| E["History is rewritten:<br/>truncation, reasoning removed,<br/>JSON reformatted"]
  D -->|"yes"| F{"Is the usual pause longer<br/>than the window?"}
  F -->|"yes"| G["Pool too small: CPU tier,<br/>shorter history, more GPUs"]
  F -->|"no"| H["Something floods the pool:<br/>batch job, long documents"]
```

SGLang exports `sglang:cache_hit_rate`, `sglang:prompt_tokens_total` and `sglang:cached_tokens_total` when `--enable-metrics` is on. Split the per-request counts by turn number, because one average hides which case you have.

### Cached tokens went from 92% to 97% and TTFT did not change. Is the metric wrong?

No. For a 2,000-token prompt, computed tokens fell from 160 to 60. Both are below 175, so both prefills take one 4.8 ms step on an idle GPU. The saving still helps under load, because one step can prefill more waiting requests.

### Can one GPU serve 100 merchants, each with an adapter and the same 1,536-token policy?

With 100 adapters and the base model, prefix copies take 155,136 slots. The remaining 241,592 slots hold 250 chats at peak length instead of 409. Only 7 adapters and the base model can be in one batch at the default setting, so requests for the others wait. If a 300-token merchant section in the prompt can replace the adapter, all merchants share one copy of the policy.

### Should the agent keep full tool results in its context?

Suppose that a tool returns 2,000 tokens and the agent needs 200. Keeping all of it costs 1,800 extra computed tokens once, which is 50 ms. It also costs 1,800 slots, or 236 MB, for as long as the conversation stays in the pool, and every later decode step reads those bytes. The computation happens once, but the memory stays occupied until the conversation is evicted. Trim the result **before** you append it, because removing it later breaks the prefix.

---

## 10. Numbers to remember

| Quantity | Value |
|---|---|
| Computed tokens | prompt − cached, at least 1 |
| Next turn of a warm chat | new message + 1 |
| Reuse stops lowering TTFT below | about 175 computed tokens (4.8 ms) |
| Ten-step agent | 33,500 sent, 2,633 computed |
| Pool on our H100 | 52 GB = 396,728 slots at `--mem-fraction-static 0.85` |
| Chats that fit at peak length | 158 alone, 409 with the prefix shared |
| Request cap for an average gap of 25 ms | 178 single-turn chats, 140 five-turn chats |
| How long idle history survives | (slots − prefix) ÷ (turns per second × private tokens) = 37 s |
| One extra adapter | one more copy of the prefix, 201 MB |

## Where this connects

| Document | What it adds |
|---|---|
| [Foundations](00_foundations.md) | KV size, step time and the reason cached tokens are still read |
| [vLLM architecture](01_vllm_architecture.md) | the other design: blocks, block hashes, preemption |
| [SGLang architecture](03_sglang_architecture.md) | how the tree matches, splits, locks and evicts |
| [Serving with vLLM](04_serving_with_vllm.md) | templates, sampling, grammars, tool parsing, LoRA maths |
| [Benchmarking](06_benchmarking.md) | how to generate multi-turn load and measure TTFT by turn |
| [SGLang performance](09_sglang_performance.md) | queue order, chunk size and the running cap under load |

**Next:** [Benchmarking](06_benchmarking.md) shows how to test these calculations on the workload you will serve.
