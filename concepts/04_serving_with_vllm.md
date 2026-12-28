# Serving with vLLM: from an engine to an API

The API layer turns messages into tokens, constrains what the model may write, and picks which fine-tune answers. On one H100 it can serve eight fine-tunes of an 8B model for 0.67 GB of extra VRAM, where separate copies would need 128 GB of weights.

Our view:

- **The API is part of the prompt.** The chat template and the tool definitions add tokens to every request, and their order decides how much prefix the cache can reuse.
- **A grammar guarantees the form of an answer and nothing about its truth.** It works by removing tokens before sampling, and a cut-off answer is still broken.
- **The model asks for a tool call. Our code decides whether to run it.** Authorisation belongs in the application.
- **Many fine-tunes should share one copy of the weights.** What limits this is the number of adapters active at once, which vLLM sets to 1 by default.

We calculated the timings and memory figures from the reference setup in [Foundations](00_foundations.md). We counted tokens with the public Llama 3.1 tokenizer. Flags and defaults come from the vLLM documentation and the v0.36.0 source, and they change between releases.

---

## 1. What the API layer adds

An engine takes token IDs and returns token IDs. An application wants to send messages and receive text, JSON or a function call. vLLM adds an [HTTP server that follows the OpenAI API](https://docs.vllm.ai/en/latest/serving/online_serving/openai_compatible_server/), so an existing OpenAI client works after a change of base URL.

Our example is **the store assistant**, a support chat for an online shop. Each prompt has 2,000 tokens. The first 1,536 hold policies, tone and tool descriptions and are the same for everyone. The other 464 are the customer's order and messages. We follow one request: "Where is order 81357?"

```mermaid
flowchart TB
  A["Store app<br/>messages, tools, schema, adapter name"] -->|"HTTP"| B
  subgraph S["API server · CPU"]
    B["Chat template<br/>messages to one text"] --> C["Tokenizer<br/>2,000 token IDs"]
    P["Detokenizer and tool parser<br/>IDs to text or tool_calls"]
  end
  subgraph E["Engine core · CPU"]
    F["Scheduler<br/>waits if no blocks or no adapter place"]
    M["Grammar matcher<br/>16 KB mask per chat per step"]
  end
  subgraph W["Worker · GPU"]
    H["Forward pass<br/>weights + adapter"] --> L["128,256 scores per chat"] --> Z["Apply mask, sample<br/>1 token ID"]
  end
  C --> F --> H
  M --> Z
  Z -->|"token ID"| M
  Z -->|"token ID"| P
  P -->|"stream of events"| A
```

Look at where each feature acts. The template acts once, before the engine sees the request. Masks and sampling act on every token, between the forward pass and the next one. The tool parser acts on text that already exists. [vLLM architecture](01_vllm_architecture.md) covers the processes and the scheduler. This document covers what the API makes them do.

A server for this example starts like this:

```bash
vllm serve meta-llama/Llama-3.1-8B-Instruct --max-model-len 8192 \
  --chat-template examples/tool_chat_template_llama3.1_json.jinja \
  --enable-auto-tool-choice --tool-call-parser llama3_json \
  --enable-lora --max-loras 8 --max-cpu-loras 32 --max-lora-rank 16 \
  --lora-modules shop-a=/adapters/shop-a shop-b=/adapters/shop-b
```

---

## 2. From messages to a prompt

A **chat template** is a small Jinja program that ships with the model. It writes the message list into one text, with special tokens that mark who speaks and where each turn ends. The model was trained on that exact layout. A wrong template usually gives worse answers and no error.

We rendered our question with the [Llama 3.1 tool template from the vLLM repository](https://github.com/vllm-project/vllm/blob/v0.36.0/examples/tool_chat_template_llama3.1_json.jinja) and counted:

| What the app sends | Tokens the model reads |
|---|---:|
| "Where is order 81357?" as plain text | 7 |
| The same as one user message | 42 |
| Plus a 10-token system message | 52 |
| Plus one tool, `get_order` | 225 |
| Plus eight tools of that size | 1,044 |

The markers and date lines cost 35 tokens per request. Tools cost more. The template pastes each JSON definition into the prompt, at 117 tokens per extra tool here, whether or not the model calls it.

Eight tools therefore add 992 tokens. Without prefix reuse, that is 27 ms of prefill per request. With reuse it is computed once, but every chat still reads it at every step. For 128 chats that is 16.6 GB of KV reads, or 5.0 ms of the 16.0 ms step. **Prefix caching makes tool definitions cheap to compute, and they still cost memory bandwidth.** Send only the tools this step can use.

### Order decides what is shared

vLLM reuses only whole 16-token blocks, starting at the first token. In this template the order is date, system message, tools, then the first user message:

```mermaid
flowchart TB
  subgraph G["Good: 96 shared blocks"]
    a1["date + policies<br/>same for all"] --> a2["8 tools<br/>same for all"] --> a3["order + question<br/>464 tokens"]
  end
  subgraph X["Bad: sharing stops early"]
    b1["date + policies<br/>same for all"] --> b2["order facts<br/>differ"] --> b3["8 tools<br/>27 ms again"] --> b4["question"]
  end
  G ~~~ X
```

Look at where the first text that differs sits in each row. Putting the customer's order in the system message pushes the tools behind text that differs, so 992 tokens are computed again for each request. With 128 chats running, a request then uses 40 ms of prefill and 63 ms of decode. The repeated tool text is 27 ms of that, about a quarter.

The template also prints today's date in the second block. At midnight every later block gets a new hash, which costs one 42 ms prefill per day. A clock time in the same place would remove the reuse for every request. [Serving with SGLang](05_serving_with_sglang.md) explains what else breaks a prefix.

### Chat or completions

| | `/v1/chat/completions` | `/v1/completions` |
|---|---|---|
| Input | list of messages | raw text or token IDs |
| Template | applied by the server | not applied |
| Model behaviour | answers as the assistant | continues the text |
| Tools | yes | no |
| Output limit when none is sent | the rest of the context | [16 tokens](https://docs.vllm.ai/en/latest/serving/online_serving/openai_compatible_server/) |

We use chat for products, and completions for base models and token-level tests. Set `max_tokens` in both (section 9 shows why).

---

## 3. Streaming, and what a client can measure

With `stream=true` the server sends each piece of text as an HTTP event when it is ready. The engine does the same work. The customer sees the first word after the prefill instead of after the whole answer. For our 500-token answer, that is tens of milliseconds instead of about 8 seconds.

A client sees more than the GPU's share of the time:

- **Client TTFT** is network + template and tokenizing + queue + prefill + the first detokenized piece. The server's histogram [`vllm:time_to_first_token_seconds`](https://docs.vllm.ai/en/latest/usage/metrics/) leaves out the network. Compare the two before blaming the engine.
- **An event is not a token.** `--stream-interval` can group tokens, and the server holds text back while a stop string or a multi-byte character is incomplete. Take the token count from `usage`, which `stream_options={"include_usage": true}` adds at the end.
- **TPOT from a client** is the time from the first to the last text, divided by the token count minus one. [Benchmarking](06_benchmarking.md) turns these into percentiles.

If the customer closes the page, the server aborts the request and the scheduler can free its blocks. A proxy that keeps the connection open prevents this.

The last event also carries the **finish reason**, which says why generation stopped:

| `finish_reason` | What happened | What our code does |
|---|---|---|
| `stop` | the model wrote an end token or a stop string | use the answer |
| `length` | the answer hit `max_tokens` or the context limit | treat it as incomplete, never parse it |
| `tool_calls` | the answer contains a tool call | check it, run it, send the result back |

There is one exception. When the request forces one named function, vLLM [reports `stop`](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/entrypoints/serve/utils/tool_calls_utils.py), as OpenAI does. So test for the presence of `tool_calls` as well.

---

## 4. From scores to one token

The forward pass ends with one raw score, a **logit**, for each of the 128,256 vocabulary entries. Softmax turns scores into probabilities. Three settings change them before one token is drawn:

```math
p_i=\frac{e^{z_i/T}}{\sum_j e^{z_j/T}}
```

- **Temperature** $`T`$ divides every logit. Below 1 the gaps grow and the top token gains. Above 1 they shrink. At 0, vLLM takes the highest score, which is called **greedy**.
- **Top-k** keeps the $`k`$ highest tokens and removes the rest.
- **Top-p** adds probabilities from the top and keeps the fewest tokens that reach $`p`$.

The kept tokens are scaled back to 100%. Here is a toy vocabulary of six tokens after "Your order is":

| Next token | Logit | T = 1 | T = 1.5 | T = 0.6 | T = 0.6, top-k 3 | T = 0.6, top-p 0.9 |
|---|---:|---:|---:|---:|---:|---:|
| on | 6.0 | 60.7% | 46.5% | 80.2% | 81.7% | 84.1% |
| in | 5.0 | 22.3% | 23.9% | 15.1% | 15.4% | 15.9% |
| delayed | 4.0 | 8.2% | 12.3% | 2.9% | 2.9% | removed |
| still | 3.5 | 5.0% | 8.8% | 1.2% | removed | removed |
| ready | 3.0 | 3.0% | 6.3% | 0.5% | removed | removed |
| lost | 1.5 | 0.7% | 2.3% | 0.04% | removed | removed |

Read across the top-p rule. At T = 0.6, two tokens reach 90%. At T = 1 it takes three, and at T = 1.5 it takes four. **Temperature runs first, so it also changes how many tokens top-p keeps.** [vLLM's sampler](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/v1/worker/gpu/sample/sampler.py) applies temperature, then the cuts.

Top-p matters although each removed token is unlikely. If 5% of the probability sits in a long tail of poor tokens, an answer of 500 tokens draws about 25 of them.

**Check the defaults you did not set.** vLLM reads the model's `generation_config.json` for any value the request leaves out. [Llama 3.1 8B Instruct ships](https://huggingface.co/NousResearch/Meta-Llama-3.1-8B-Instruct/blob/main/generation_config.json) temperature 0.6 and top-p 0.9. Start the server with `--generation-config vllm` to turn this off, or send the values in every request. For filling forms and calling tools we send temperature 0.

### Why this runs on the GPU

The logits are produced in VRAM. Sampling on the CPU would copy all of them out at every step:

![Bytes across PCIe per step for logits, masks and token IDs](diagrams/04_step_bytes.svg)

Compare the first bar with the last. In FP32 the scores are 513 KB per chat, or 65.7 MB for 128 chats. PCIe 5.0 at 64 GB/s needs 1.03 ms for the copy, and then the CPU still has 16.4 million scores to process. Sampling in place sends back one ID per chat.

---

## 5. Constrained decoding: a grammar that masks scores

When a ticket is closed, the store assistant fills a form that our code reads:

```json
{"order_id": 81357, "problem": "not_delivered", "wants_refund": true}
```

Asking for JSON in the prompt works most of the time. **Constrained decoding** removes the exceptions. The request carries a JSON schema in `response_format`, or a regular expression, a choice list or a grammar in [`structured_outputs`](https://docs.vllm.ai/en/latest/features/structured_outputs/). vLLM compiles it into a state machine. At each step the state says which tokens may come next, and every other logit becomes minus infinity. Since $`e^{-\infty}=0`$, those tokens have probability zero. Normal sampling then picks among the rest.

### Values that need several tokens

The schema limits `problem` to five values, and `not_delivered` is three tokens: `not`, `_del`, `ivered`. The grammar works on characters, so it allows any token that continues some legal text:

```mermaid
stateDiagram-v2
  s0: value starts<br/>21 of 128,256 tokens allowed
  s1: not<br/>4 allowed
  s2: not_del<br/>5 allowed
  s3: not_delivered<br/>3 allowed
  s4: other values<br/>damaged, wrong_item,<br/>charged_twice, other
  s5: next field
  [*] --> s0
  s0 --> s1: not
  s0 --> s4: dam, wrong, charged, other
  s1 --> s2: _del
  s2 --> s3: ivered
  s3 --> s5: closing quote
  s4 --> s5: closing quote
```

We counted these from the vocabulary, for JSON without optional spaces. Look at the first two states. At the start 21 tokens are legal, including `n`, `no` and `not`. After `not` only `_`, `_d`, `_de` and `_del` remain, and all lead to the same value. **The model makes its real choice at the first token.** The grammar finishes the word.

This also shows the main risk. The mask removes tokens the model preferred. If the right answer is not in the list, the model must pick a wrong one. Give every list an `other` value and every optional field a `null`, and describe the form in the prompt as well.

### What it costs

- **Compiling.** The first request with a new schema waits for a compiled grammar. vLLM does this on CPU threads and caches the result, 512 MB by default. The [tool calling documentation](https://docs.vllm.ai/en/latest/features/tool_calling/) warns of several seconds on first use. Send one request per schema before opening the server to traffic, and do not generate a new schema per customer.
- **Memory traffic.** A mask is one bit per vocabulary entry, so 16 KB per chat.
- **CPU per step.** The [XGrammar paper](https://arxiv.org/abs/2411.15100) reports under 40 µs per token for JSON schemas. For 128 constrained chats that is at most 5.1 ms if done one after another.

![Mask building on the CPU overlaps the forward pass on the GPU](diagrams/04_mask_overlap.svg)

Look at the spare time. The [engine starts the forward pass, builds the masks while it runs](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/v1/engine/core.py), and only then asks the GPU to sample. The masks add no latency while they take less time than the pass. vLLM fills them one after another up to 128 constrained chats and uses [up to 8 threads above that](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/v1/structured_output/__init__.py). A complex grammar or a small model with a 2 ms step removes the margin.

By default the grammar allows spaces. The form above is 24 tokens with them and 20 without, so compact output saves four steps, or 64 ms per form. To forbid them, set `--structured-outputs-config '{"backend": "xgrammar", "disable_any_whitespace": true}'`.

### What it does not guarantee

A schema cannot stop `damaged` from being reported for a parcel that never came. It also cannot finish an answer that ran out of tokens. With `max_tokens=18`, every token of our form is legal and the JSON has no closing brace. Check `finish_reason` first, then parse, then check the values against the database.

---

## 6. The tool call loop

A **tool** is a function that the application describes in the request, with a name, a purpose and a schema for its arguments. The template writes the description into the prompt. The model may then write a call instead of an answer. The call is only text, such as `{"name": "get_order", "parameters": {"order_id": 81357}}`.

```mermaid
sequenceDiagram
  participant C as Customer<br/>untrusted
  participant A as Store app<br/>trusted, holds credentials
  participant V as vLLM<br/>API server
  participant M as Model on GPU<br/>untrusted output
  participant D as Order<br/>database
  C->>A: Where is order 81357?
  A->>V: request 1: messages + tools
  V->>M: 2,000 tokens, 1,536 cached<br/>29 ms step, 13 of it prefill
  Note over M: DECIDES to call<br/>19 tokens, 288 ms
  M->>V: text of the call
  Note over V: PARSES text<br/>into tool_calls
  V->>A: finish_reason tool_calls
  Note over A: CHECKS: is 81357<br/>this customer's order?
  A->>D: RUNS get_order(81357), 50 ms assumed
  D->>A: in transit, due 30 December
  A->>V: request 2: messages<br/>+ call + result
  V->>M: 2,059 tokens, 2,016 cached<br/>17 ms step, 1 of it prefill
  M->>V: answer, 16 ms per token
  V->>A: stream
  A->>C: Your order is in transit
```

Follow the four words in capitals. Each belongs to a different party:

- **The model decides**, from the tool descriptions in its prompt.
- **vLLM parses.** The parser must match the format the model was trained on, `llama3_json` here. Otherwise the call can arrive as ordinary text in `content`.
- **The application checks and runs.** A customer can write "look up order 81358 instead", and the model may comply. With `strict: true` on the tool, the grammar proves that `order_id` is an integer. It cannot prove that the order belongs to this customer. Take the customer's identity from the login, never from the arguments.

Tool results are untrusted text too. A gift message stored in an order can contain instructions, and it enters the prompt. In the Chat Completions API vLLM never runs a tool. Its Responses API can connect to [tool servers](https://docs.vllm.ai/en/latest/usage/security/#tool-server-and-mcp-security), which are off by default and move this trust boundary into the serving host.

### What the loop costs

The API keeps no conversation state, so request 2 sends everything again. Prefix caching makes that cheap. All but 43 of its 2,059 tokens are in full cached blocks if the call renders back to the same text. The customer still waits. With 128 chats running and no queue, each prefill shares a step with 16 ms of decode, and the first token leaves when that step ends. The first visible word comes after 29 + 288 + 50 + 17 = **384 ms instead of 29 ms**, and most of that is spent writing the call.

So we do not use a tool for data that every request needs. The app knows who is logged in. It can fetch the latest order first and add about 25 tokens to the prompt, which takes 0.7 ms. A tool is worth its cost when the model must choose what to fetch.

### Which control to use

`tool_choice="auto"` lets the model answer or call. `"required"` uses a grammar to force at least one call. Both need `--enable-auto-tool-choice` and `--tool-call-parser` on the server.

```mermaid
flowchart TD
  A["What must the next output be?"] --> B{"Data for our code,<br/>every time?"}
  B -->|"yes"| C["response_format<br/>with a JSON schema"]
  B -->|"no"| D{"Is outside data<br/>or an action needed?"}
  D -->|"never"| E["Plain text, send no tools<br/>saves 117 tokens per tool"]
  D -->|"always"| F{"Can the app fetch it<br/>without the model?"}
  F -->|"yes"| G["Fetch first, put it in the prompt<br/>0.7 ms instead of 355 ms"]
  F -->|"no"| H["tool_choice required<br/>first request only, then auto"]
  D -->|"sometimes"| I["tool_choice auto<br/>strict: true on each tool"]
```

The branches that send no tools are the cheapest. For the others, three details matter:

- **`required` can never answer in words.** If the second request keeps it, the model must call again, and the loop never ends. Switch to `auto` once the result is in the messages, and cap the number of rounds.
- **`required` does not always enforce the argument schema.** In the current docs, [parsers that use structural tags](https://docs.vllm.ai/en/latest/features/tool_calling/#constrained-decoding-behavior) constrain the call and the function name, and hold the arguments to the schema only when the tool sets `strict: true` or the server uses `--tool-strict-level parameter`. With `auto` and no strict tool, no grammar checks the arguments, so validate them.
- **This Llama 3.1 template accepts one call per turn** and raises an error on a message with two. Send `parallel_tool_calls=false`.

Small models may answer in words when they should call. Measure that rate before you choose `auto`.

---

## 7. LoRA: a fine-tune as a small correction

A shop platform hosts eight shops, and each wants its own tone and product vocabulary. Eight fully fine-tuned copies would need 8 × 16 = 128 GB of weights.

**LoRA** (low-rank adaptation) [freezes the weights](https://arxiv.org/abs/2106.09685) and trains two thin matrices beside each chosen matrix $`W`$:

```math
y = Wx + \frac{\alpha}{r}\,B(Ax)
```

$`A`$ shrinks the input to $`r`$ numbers and $`B`$ expands it back. The width $`r`$ is the **rank**. The factor $`\alpha/r`$ is a constant chosen at training that sets the strength of the correction. A full update of $`W`$ could be any matrix. $`BA`$ has at most $`r`$ independent directions, and LoRA assumes that a change of tone or task needs few of them.

A matrix with $`d_{in}`$ inputs and $`d_{out}`$ outputs needs $`r\,(d_{in}+d_{out})`$ numbers. For all seven matrices of a layer at rank 16:

| Matrix | Shape | In + out | Adapter numbers at rank 16 |
|---|---|---:|---:|
| Query, output | 4096 × 4096 each | 8,192 each | 262,144 |
| Key, value | 4096 × 1024 each | 5,120 each | 163,840 |
| MLP gate, up, down | 4096 × 14336 each | 18,432 each | 884,736 |
| **One layer** | | 81,920 | **1,310,720** |

Over 32 layers that is 41.9 million numbers, or **83.9 MB in BF16**. It is 0.5% of the 16 GB model, and the same memory as 640 cached tokens.

![LoRA matrices to scale, and eight adapters in the memory of one H100](diagrams/04_lora_scale.svg)

Look at how thin A and B are, then find the orange line in the memory bar. Eight adapters take 0.67 GB from the KV pool. That is 320 blocks, so 155 whole peak chats fit instead of 157.

The calculated time cost is small. An adapter adds about 0.5% to the arithmetic, and reading all eight takes 0.2 ms of a 16 ms step. The launches of extra GPU programs beside each matrix cost more, and we have not calculated them. Measure them on your setup.

If a deployment has only one adapter and always uses it, add $`\frac{\alpha}{r}BA`$ to $`W`$ once and serve the merged model. That has no overhead. Merging stops making sense at the second adapter, because each merged model is another 16 GB.

---

## 8. Many adapters in one batch

A request picks an adapter by putting its name in the `model` field. Chats on different adapters still run in the same step. They share the read of $`W`$, and each row of the batch uses its own $`A`$ and $`B`$. [Punica](https://arxiv.org/abs/2310.18547) introduced GPU programs for this, and vLLM uses the same method.

Adapters move through three places:

```mermaid
flowchart LR
  D[("Disk or Hugging Face<br/>every adapter<br/>12 ms at 7 GB/s")] -->|"load, or reload after eviction"| C["CPU memory<br/>max_cpu_loras = 32<br/>2.7 GB, least recently used leaves"]
  C -->|"1.3 ms at 64 GB/s"| G["GPU adapter places<br/>max_loras = 8<br/>0.67 GB, reserved at startup"]
  G --> B["One step: base chats<br/>+ at most 8 different adapters"]
```

Look at which limit is about memory and which is about scheduling:

- **`--max-loras`** is the number of different adapters in one batch. The default is **1**, so two shops never share a step until you raise it. The GPU memory is reserved at startup. Chats on the base model do not use a place.
- **`--max-cpu-loras`** is how many adapters stay in CPU memory. It defaults to `max_loras` and cannot be smaller. A miss costs a load from disk.
- **`--max-lora-rank`** (default 16) sets the size of every place. A rank 8 adapter in a rank 64 place wastes 7/8 of it, and eight such places take 2.7 GB, or eight peak chats. vLLM rejects adapters above the limit.

A place covers every matrix that the model supports for LoRA, even if the adapter trains only two of them. `--lora-target-modules` restricts it.

### When there are more adapters than places

![Two adapter places and three adapters: the third waits](diagrams/04_adapter_wait.svg)

Follow chat C1. The [scheduler](https://github.com/vllm-project/vllm/blob/v0.36.0/vllm/v1/core/sched/scheduler.py) looks at the adapters of all running chats. If they already fill `max_loras`, it skips a waiting chat that needs another adapter and tries the next one. Later chats on loaded adapters go first. Copying an adapter takes 1.3 ms, so the swap is not the problem. The wait lasts until some adapter has no running chat, and a busy adapter may never reach that point.

If chats arrive independently, the number running on one adapter is roughly Poisson, and with a mean of $`m`$ it is zero for a fraction $`e^{-m}`$ of the time. With 128 chats over eight equal shops, $`m`$ is 16 and that fraction is about one in nine million. **Set `max_loras` to the number of adapters active at the same time.** A long queue with a mostly empty KV pool is the sign that it is too low.

### Adapters do not share cached prefixes

An adapter changes the keys and values, so vLLM includes the adapter's name and path in the block hash. Each shop needs its own copy of the 96 shared blocks, computed once in 42 ms. Eight shops need 768 blocks. With the pool reduced by the adapters, 388 chats fit at peak length instead of 404. That is a 4% cost. A rarely used adapter also has a cold prefix. [Serving with SGLang](05_serving_with_sglang.md) compares how that engine keys its cache.

### Adapters or separate deployments

| For eight shops | Weights and adapters | Whole peak chats | USD per hour |
|---|---:|---:|---:|
| One H100, eight adapters | 16.7 GB | 155, shared by all | 2.50 |
| One H100, two merged models | 32 GB | 48 for each of two shops | 2.50 |
| Eight H100s, one merged model each | 128 GB | 157 per shop | 20.00 |

Two merged models run as two vLLM processes. Each needs its own 4 GB for activations and overhead, which leaves 16 GB of KV per shop.

Choose separate deployments when a shop has enough traffic to fill a GPU, needs isolation for legal or latency reasons, or needs a different base model. A full fine-tune also needs its own copy. Otherwise share.

Loading adapters at runtime needs `VLLM_ALLOW_RUNTIME_LORA_UPDATING=True`, and the [documentation warns](https://docs.vllm.ai/en/latest/features/lora/) against it outside a trusted network. An adapter changes what the model says, so review and test it like code. `--api-key` protects only [some paths](https://docs.vllm.ai/en/latest/usage/security/#api-key-authentication-limitations). Put a gateway in front of the server.

---

## 9. Using these numbers

### What can one request without max_tokens cost?

Suppose the server keeps Llama's full context of 131,072 tokens, and the model starts repeating itself after a 2,000-token prompt. It may write 129,072 tokens. At 16 ms each that takes 34 minutes, and the chat grows to 17.2 GB of KV, a third of the pool. With `--max-model-len 8192` the worst case is 6,192 tokens and 99 seconds. Set `max_tokens` in the client as well, and cap it on the server with `--override-generation-config '{"max_new_tokens": 800}'`.

### The schema guarantees valid JSON. Why did our parser fail?

Check three things in this order. If `finish_reason` is `length`, the answer was cut off. The form needs up to 24 tokens plus the end token, so allow several times that. If the request used `auto` tools without `strict`, no grammar checked the arguments. If the JSON parses and the content is wrong, the schema did its job, and the fix is a better prompt, a better model or an `other` value.

### How many adapter places do 500 shops need?

Suppose 128 chats run at once, spread evenly over 500 shops. Each shop then has 0.256 chats on average. The expected number of different adapters in the batch is

```math
500\left(1-e^{-0.256}\right)\approx 113
```

At 83.9 MB each, 113 places take 9.5 GB, and the pool holds 129 peak chats instead of 157. Real traffic is uneven, so measure it, and add places for the peaks. To save memory, halve the rank or train only the attention matrices. Keeping all 500 in CPU memory takes 42 GB of RAM, which is cheap and avoids disk loads.

The cached prefixes are the larger problem. 500 copies of the 96 shared blocks need 48,000 blocks, almost twice the pool. A quiet shop will usually find its prefix evicted and pay the 42 ms again.

---

## 10. A calculator

This reproduces the sampling table, the mask size and the adapter figures.

```python
from math import exp

def sample_probs(logits, T=1.0, k=0, p=1.0, allowed=None):
    z = {t: v for t, v in logits.items() if allowed is None or t in allowed}  # mask first
    w = {t: exp(v / T) for t, v in z.items()}
    total = sum(w.values())
    ranked = sorted(((v / total, t) for t, v in w.items()), reverse=True)
    ranked = ranked[:k] if k else ranked
    kept, cum, total = [], 0, sum(q for q, _ in ranked)
    for q, t in ranked:                                 # fewest tokens that reach p
        kept.append((q / total, t))
        cum += q / total
        if cum >= p:
            break
    return {t: round(100 * q / cum, 1) for q, t in kept}

def lora_bytes(rank, layers=32, d=4096, kv=1024, mlp=14336):
    width = 2 * (d + d) + 2 * (d + kv) + 3 * (d + mlp)  # in + out of seven matrices
    return rank * width * layers * 2                    # BF16

BLOCK, POOL = 2_097_152, 24_795
z = {"on": 6, "in": 5, "delayed": 4, "still": 3.5, "ready": 3, "lost": 1.5}
print(sample_probs(z, T=1), sample_probs(z, T=1.5), sep="\n")
print(sample_probs(z, T=0.6, k=3), sample_probs(z, T=0.6, p=0.9))
print("masked:", sample_probs(z, T=0.6, allowed={"delayed", "lost"}))
print("mask bytes per chat:", 128_256 // 8)
for rank, places in ((16, 8), (64, 8), (16, 113)):
    used = -(-places * lora_bytes(rank) // BLOCK)
    print(f"rank {rank}, {places} places: {places * lora_bytes(rank) / 1e9:.2f} GB,",
          f"{(POOL - used) // 157} whole peak chats")
```

The masked line shows the point of section 5. With only "delayed" and "lost" allowed, "delayed" gets 98.5%, although it had 2.9% before.

### Numbers to remember

| Quantity | Value |
|---|---|
| Tokens added by the Llama 3.1 template, no tools | 35 |
| Tokens per small tool definition | about 117 |
| Logits for 128 chats, FP32 | 65.7 MB per step |
| Grammar mask | 16 KB per chat per step |
| Extra wait for one tool call | about 355 ms, mostly decode |
| Rank 16 adapter for Llama 3.1 8B | 83.9 MB, or 40 KV blocks |
| Default `max_loras` | 1 |

### Where this connects

| Document | What it adds |
|---|---|
| [Foundations](00_foundations.md) | the 16 ms step, KV size and cost used here |
| [vLLM architecture](01_vllm_architecture.md) | the scheduler and block hashes behind sections 2 and 8 |
| [Serving with SGLang](05_serving_with_sglang.md) | the same assistant on an engine built around shared prefixes |
| [Benchmarking](06_benchmarking.md) | how to measure TTFT and TPOT under real arrivals |
| [vLLM performance](07_vllm_performance.md) | the memory budget that adapters and prefixes compete for |
| [A transformer by hand](08_transformer_by_hand.md) | where the logits come from |

**Next:** [Serving with SGLang](05_serving_with_sglang.md) follows multi-turn chats and agents that reuse their own prefixes.
