# SGLang architecture: the cache is a tree of prefixes

SGLang keeps every finished prompt and answer in a tree of token sequences, where each token points to its own 128 KiB of KV cache. When 1,536 of a prompt's 2,000 tokens are already in the tree, the GPU computes 464 tokens instead of 2,000. Prefill drops from 55 ms to 12.8 ms, and one H100 holds 409 such chats at peak length instead of 158. Memory is then no longer the limit, because a decode step with 409 chats takes about 41 ms.

Our view:

- **The tree is an index, and it lives on the CPU.** It stores token IDs and slot numbers. The keys and values stay on the GPU and are never copied when a prefix is reused.
- **One token per slot is a small advantage over vLLM.** It saves at most 15 tokens per diverging prompt, or 0.41 ms of prefill in our setup.
- **The order of the queue matters more, but only when the cached text does not fit in the pool.** When everything fits, sorting by cached prefix gains little.
- **Sharing a cache between customers leaks timing.** Decide who may share a prefix before the first shared deployment, because the fix costs memory.

We calculated the numbers from the [reference setup](00_foundations.md#1-the-reference-setup): Llama 3.1 8B in BF16 on one H100, with a 52 GB KV pool and 27.5 µs of prefill per token. We did not measure them. Statements about SGLang refer to the source code of version 1.0.1, and [section 7](#7-where-sglang-and-vllm-differ) lists what depends on the version.

The running example is **the store assistant**, a support chat for an online shop. The first 1,536 tokens of every prompt hold the policies, the tone and the tool descriptions, and are identical for everyone. The next 464 tokens are one customer's order and messages. An answer is 500 tokens.

---

## 1. Three processes, and one owns the GPU

```mermaid
flowchart TB
  U["Client"] -->|"HTTP: messages"| M
  subgraph P1["Main process"]
    M["HTTP server<br/>+ tokenizer manager<br/>text to token IDs"]
  end
  subgraph P2["Scheduler process"]
    Q["Waiting queue<br/>+ running batch"] --> T["Radix tree<br/>which slots to reuse"]
    T --> R["Model runner<br/>starts the GPU programs"]
    R --> G[("GPU memory<br/>weights 16 GB<br/>KV pool 52 GB")]
  end
  subgraph P3["Detokenizer process"]
    D["Token IDs to text"]
  end
  M ==>|"2,000 token IDs<br/>16 KB"| Q
  R ==>|"1 token ID per chat<br/>per step"| D
  D ==>|"text pieces"| M
  M -->|"stream"| U
```

Only the scheduler process uses the GPU. Look at the thick arrows. They are [ZeroMQ](https://zeromq.org/) sockets between processes, and they carry only token IDs, text and request settings. A 2,000-token prompt crosses as 16 KB of 64-bit integers. Its KV cache is 262 MB, about 16,000 times larger, and never leaves the scheduler's GPU.

- **The main process** runs the HTTP server and the tokenizer manager. It applies the chat template and turns text into token IDs.
- **The scheduler process** decides which chats run in the next step, and runs them. It holds the radix tree, the list of free slots and the GPU memory. With tensor parallelism there is one scheduler process per GPU. All of them receive the same requests and make the same decisions.
- **The detokenizer process** turns sampled token IDs back into text.

Detokenizing has its own process so that string work does not delay the Python process that starts GPU steps. With a 16 ms step for 128 chats, any CPU work that the scheduler finishes between steps adds to every chat's inter-token latency. SGLang also overlaps this CPU work with the GPU step, which [SGLang performance](09_sglang_performance.md) covers.

vLLM divides the same jobs differently. Its API server process tokenizes and detokenizes, an engine core process schedules, and [one worker process per GPU](https://docs.vllm.ai/en/latest/design/arch_overview/) runs the model. SGLang puts scheduling and model execution for a GPU in one process.

Both engines choose the work again at every step, as [vLLM architecture](01_vllm_architecture.md) explains, but their default order differs. vLLM serves running chats first and fills the rest of the step with prompt tokens. SGLang runs waiting prompts first, in steps of their own, and decodes when no prompt can be admitted. [SGLang performance](09_sglang_performance.md) shows what that does to latency and how to change it.

---

## 2. The memory pool: one slot per token

At startup SGLang reserves the KV pool and divides it into **slots**. A slot holds the keys and values of one token in all 32 layers:

```math
52\times10^{9}\ \mathrm{B}\ /\ 131{,}072\ \mathrm{B\ per\ slot}=396{,}728\ \text{slots}
```

A slot is not one contiguous piece of memory. The pool has 64 buffers, one for K and one for V in each layer, and slot 900 means row 900 in all of them. Each row is 8 heads × 128 numbers × 2 bytes = 2 KiB.

A chat's slots can be anywhere in the pool, so the attention program needs to know where each position is. That is the job of **req_to_token**, a table in GPU memory with one row per running chat. Entry $`j`$ of the row is the slot that holds token $`j`$. It is SGLang's counterpart of the vLLM block table, with one 4-byte entry per token instead of one per 16-token block. A 2,500-token chat uses 10 KB of its row.

![Tree nodes, req_to_token rows and the slot pool](diagrams/03_slots_and_rows.svg)

Look at the green parts. Chats A and B have different rows, but the first 1,536 entries of both rows contain the same slot numbers. That is all that sharing a prefix means here. Reusing the policy text copies 1,536 small integers into B's row and moves no keys or values.

One slot per token also means that a chat never owns a part-filled block. The 2,500-token chat needs 2,500 slots in SGLang. In vLLM it needs 157 blocks, which is room for 2,512 tokens. The 12 spare tokens are 0.5% of the chat, so this alone is not a reason to choose an engine.

---

## 3. One request, and when the tree is used

Chat B arrives while chat A is being answered. A's prompt is already in the tree.

```mermaid
sequenceDiagram
  participant M as Main process
  participant S as Scheduler (CPU)
  participant T as Radix tree (CPU)
  participant G as GPU
  participant D as Detokenizer
  M->>S: 2,000 token IDs, joins the waiting queue
  S->>T: match the first 1,999 tokens
  T-->>S: 1,536 slot numbers
  S->>T: lock the matched path
  S->>S: take 464 free slots, evict if too few
  S->>G: write B's req_to_token row, run prefill on 464 tokens
  G-->>S: first token, after 12.8 ms
  S->>T: insert the prompt: 464 new tokens
  loop 499 decode steps
    S->>S: take 1 free slot
    S->>G: run one step for all running chats
    G-->>S: 1 token ID per chat
    S->>D: token IDs
    D->>M: text
  end
  S->>T: insert the answer: 499 tokens, then unlock the path
```

Look at the tree column. The tree is used when a request is admitted, after prefill and at the end. It takes no part in the decode loop, where attention finds everything through the req_to_token row.

Three details of this order matter in practice:

1. **The prompt enters the tree after prefill, not at arrival.** Before prefill the slots contain nothing useful. A long prompt that is split into chunks is [inserted after every chunk](https://github.com/sgl-project/sglang/blob/v1.0.1/python/sglang/srt/managers/scheduler.py), so another request can reuse the first chunks early.
2. **The answer enters the tree at the end.** Until then its slots belong to the running chat alone. A customer's next message can then reuse the assistant's previous answer as well as the prompt.
3. **The answer adds 499 tokens, not 500.** The last sampled token is never fed back into the model, so no keys or values exist for it.

---

## 4. How the tree changes

A **radix tree** is a tree in which each node holds a run of tokens, and the path from the root to a node spells out a prefix. In SGLang, a [node](https://github.com/sgl-project/sglang/blob/v1.0.1/python/sglang/srt/mem_cache/radix_cache.py) stores:

- its run of token IDs, and the slot number for each
- links to its parent and children. Children are stored in a dictionary keyed by their first token, so at most one child can match
- a **lock count**, the number of running chats whose path goes through the node
- the **last-used time**

Two operations change the shape of the tree:

- **Match** walks down from the root and compares tokens. If the prompt stops matching in the middle of a node, the node is split at that point, so that the shared part becomes a node of its own.
- **Insert** walks the same way, then adds the remaining tokens as a new child.

![Six states of the radix tree](diagrams/03_tree_states.svg)

Follow the policy text through the six states. In state 1 the tree has one 2,000-token node, and nothing marks the policy as shared. The shared boundary appears in state 2, when a second prompt diverges from the first. Nobody configures the boundary. The split creates it.

The split happens during the match, before B's prefill. It divides one list of slot numbers into two lists. The upper node inherits the lock of the node it was cut from, and then B's lock is added to it, which gives 2.

Two chats with the same prefix can also be prefilled in the same step, before either is in the tree. Both compute the prefix. When the second one is inserted, SGLang finds the tokens already present, frees the duplicate slots and [points the chat's row at the tree's copy](https://github.com/sgl-project/sglang/blob/v1.0.1/python/sglang/srt/mem_cache/unified_radix_cache.py).

A shared run in the middle of two prompts is never found. The path from the root must match first, because the keys and values of a token depend on every token before it.

---

## 5. Locks, eviction and a full pool

The free list shrinks as chats arrive, because finished chats stay in the tree. That is intended. A slot that holds an old conversation costs nothing until a running chat needs it.

```mermaid
flowchart TB
  I["Insert after prefill"] --> L["Locked<br/>used by 1 or more chats<br/>cannot be evicted"]
  L -->|"last chat finishes, lock 0"| C{"Has children?"}
  C -->|"yes"| P["Unlocked, has children<br/>cannot be evicted yet"]
  C -->|"no"| F["Unlocked leaf<br/>can be evicted"]
  P -->|"its last child is evicted"| F
  F -->|"slots needed,<br/>least recently used first"| X["Slots return<br/>to the free list"]
```

Look at the only exit. A node leaves the tree when it is unlocked, has no children and has the oldest last-used time among such leaves. When a leaf is removed, its parent may become a leaf and is considered next. Eviction therefore removes a conversation from its tip towards the root, and the policy text at the top goes last. A new prompt that matches an unlocked node locks it again. The policy's lock count is above zero whenever any store chat is running.

Eviction removes whole nodes. In state 6 above the scheduler needs 600 slots. B's answer gives 499, which is not enough, so B's 464 prompt tokens go as well, and 963 slots are freed. The GPU erases nothing. The slot numbers return to the free list, and the next chat overwrites the contents.

Least recently used (LRU) is [the default policy](https://docs.sglang.io/docs/advanced_features/radix_eviction_policy) in the current docs. The alternatives include least frequently used and an order based on request priority.

### What if every node is locked?

```mermaid
flowchart TD
  A["A chat needs slots"] --> B{"Enough free slots?"}
  B -->|"yes"| Z["Allocate"]
  B -->|"no"| C{"Enough after evicting<br/>unlocked leaves?"}
  C -->|"yes"| Y["Evict oldest leaves"] --> Z
  C -->|"no"| D{"New request or<br/>running chat?"}
  D -->|"new request"| E["Stays in the waiting queue<br/>TTFT grows"]
  D -->|"running chat needs<br/>its next slot"| F["Retract: remove the chat<br/>with the fewest answer<br/>tokens, free its slots,<br/>queue it again"]
  F --> B
```

Look at the last branch. A running batch cannot wait for memory, because every chat in it needs one more slot for the next step. SGLang then **retracts** a chat. It releases the chat's slots and puts it back in the waiting queue. When the chat runs again, it prefills whatever part of its prompt and partial answer is no longer in the tree. The idea is the same as vLLM's preemption, described in [vLLM architecture](01_vllm_architecture.md).

To keep this rare, SGLang reserves room for future answers when it admits a chat. [SGLang performance](09_sglang_performance.md#schedule-conservativeness) explains how large the reserve is and how to tune it.

---

## 6. Cache-aware ordering

The tree tells the scheduler how many tokens of each waiting prompt are cached. It can use this number to decide who runs next. The option `--schedule-policy lpm` turns on **longest prefix match**, which runs the request with the most cached tokens first. The default is `fcfs`, first come, first served. Both use the tree to reuse prefixes. Only the order differs.

The order matters when the cached text does not fit in the pool. Suppose the shop adds an assistant for four product manuals, W, X, Y and Z, of 120,000 tokens each. The pool holds three. Eight questions are waiting in the order W X Y Z W X Y Z, and each adds 200 tokens. Assume that they run one at a time, that each manual is one node, and that eviction is plain least recently used.

| Order | What happens | Tokens computed | Prefill time |
|---|---|---:|---:|
| `fcfs`: W X Y Z W X Y Z | Z evicts W, then W evicts X, and so on. Every manual is gone just before it is needed again | 961,600 | 79 s |
| `lpm`: W W X X Y Y Z Z | The second question about a manual runs while the manual is cached | 481,600 | 39 s |

Sorting halves the work in this simple model. The times are three times what 27.5 µs per token would give, because attention compares each token with all [earlier ones](00_foundations.md#6-compute-bound-or-memory-bound), and at 120,000 tokens that costs more than the rest of the model.

SGLang 1.0.1 narrows the gap with two mechanisms:

- **Partial eviction.** A manual is prefilled in 15 chunks of up to 8,192 tokens, and each chunk becomes a node. Eviction removes only as many nodes as it needs, from the end of the manual.
- **Refresh.** On every 32nd scheduling pass, the prefixes of the first 128 waiting requests are [marked as recently used](https://github.com/sgl-project/sglang/blob/v1.0.1/python/sglang/srt/managers/schedule_policies/planner.py). Eviction then prefers text that nobody in the queue needs.

In our simulation of both rules, `fcfs` computes between 570,000 and 740,000 tokens for this queue, depending on when the refresh falls. Sorting still computes 481,600.

For the store assistant alone, sorting changes little. The policy takes 1,536 of 396,728 slots, so it is cached for everyone in any order.

```mermaid
flowchart TD
  A{"Do the shared<br/>prefixes in use fit in<br/>the pool together?"} -->|"yes: store policy,<br/>0.4% of the pool"| B["Keep fcfs<br/>every order hits the cache"]
  A -->|"no: 4 manuals,<br/>121% of the pool"| C{"Can some users wait<br/>longer than others?"}
  C -->|"yes: batch jobs"| D["Use lpm<br/>481,600 tokens, against<br/>570,000 or more"]
  C -->|"no: TTFT target<br/>for every user"| E["Keep fcfs, and send each<br/>manual to its own replica"]
```

Look at the second question. A prompt with nothing cached is sorted last, so it waits for as long as well-cached prompts keep arriving. [SGLang performance](09_sglang_performance.md) calculates that wait and covers the other queue policies.

The rule sorts by the number of cached tokens and not by the percentage. A 4,000-token prompt with 1,600 cached goes ahead of a 1,000-token prompt with 900 cached, although the second needs only 100 tokens of work.

---

## 7. Where SGLang and vLLM differ

vLLM stores its cache index as a hash table. The key of each full 16-token block is a hash of its tokens and the previous block's hash. Both structures tell the scheduler how much of a prompt is already in GPU memory.

```mermaid
flowchart LR
  subgraph V["vLLM · hash table"]
    direction TB
    v0["2,000 tokens<br/>125 blocks to hash"] --> v1["look up block 0, 1, 2, ..."]
    v1 --> v2["first miss: stop<br/>answer: 96 blocks<br/>= 1,536 tokens"]
  end
  subgraph S["SGLang · radix tree"]
    direction TB
    s0["2,000 tokens"] --> s1["policy node:<br/>1,536 equal"]
    s1 --> s2["next token has no<br/>child: stop<br/>answer: 1,536 slots"]
  end
  V ~~~ S
```

Look at the two answers. They are equal, because 1,536 is a multiple of 16. The difference appears when the shared part ends inside a block.

![Token matching and block matching at token 1,545](diagrams/03_token_vs_block.svg)

Suppose the policy grows to 1,545 tokens. vLLM reuses 96 full blocks and computes from token 1,536. SGLang reuses all 1,545. The loss is between 0 and 15 tokens for each prompt, and 7.5 on average if lengths are random. At 27.5 µs per token the worst case is 0.41 ms, compared with 42 ms saved by reusing the policy at all.

Block size matters more when prefixes are short. With 40 shared tokens and 10 new ones, vLLM reuses 32 tokens and computes 18, while SGLang computes 10. Thousands of short classification prompts are such a workload.

| | SGLang | vLLM |
|---|---|---|
| Unit of reuse | 1 token by default on an H100, 64 on a B200 | 1 full block, 16 tokens by default |
| Index | radix tree | hash table with chained hashes |
| Table read by attention | req_to_token, 1 entry per token | block table, 1 entry per block |
| An answer becomes reusable | when the chat finishes | each time a block fills |
| Same new prefix twice in one step | computed twice, then merged | [computed once](https://docs.vllm.ai/en/latest/design/prefix_caching/) |
| What shares a step, by default | prompts or decode rows, never both | running chats first, then prompt tokens |
| Queue order | `fcfs` by default, `lpm` and others available | [`fcfs` or `priority`](https://docs.vllm.ai/en/latest/configuration/engine_args/) |

The row about a new prefix needs an example. Four store chats arrive together on a cold server. Their 8,000 tokens fit in one prefill step. In vLLM the first request registers its blocks when they are allocated. The other three find them in the same step, and the step computes 1,536 + 4 × 464 = **3,392 tokens**. In SGLang none of the four prompts is in the tree yet, so the step computes **8,000 tokens**, or 220 ms instead of 93 ms. Under `lpm`, SGLang moves requests that share an uncached prefix [to the back of the queue](https://github.com/sgl-project/sglang/blob/v1.0.1/python/sglang/srt/managers/schedule_policies/planner.py), so that one can go first. They still join the same step if it has room. In both engines, one warm-up request with the policy text at startup removes the problem.

### Where they do not differ

Both engines keep the index on the CPU and the data on the GPU. In both, a match starts at the first token, running chats protect their entries, and eviction is least recently used with the end of a conversation first. Neither saves decode bandwidth. Each chat's attention still reads the shared slots at every step, as [Foundations](00_foundations.md#where-should-the-kv-cache-live) explains.

The queue policy is not a consequence of the data structure. A hash table can also report how many tokens are cached, so vLLM could sort by it. The tree makes some things easier, such as walking all branches of a prefix, but we would not choose an engine for its index.

### What depends on the version

- **Slot size of the match.** `--page-size` sets how many tokens are matched and stored as one unit. In version 1.0.1 the default is 1 on an H100, A100 or L4. The [attention kernel can raise it](https://github.com/sgl-project/sglang/blob/v1.0.1/python/sglang/srt/arg_groups/overrides.py). On a B200 the default kernel for Llama does not support single-token pages, so SGLang changes the size to 64. With a page of 64, SGLang matches in 64-token steps, and the comparison with vLLM reverses.
- **Which tree runs.** Version 0.5.9 used a Python tree by default and offered an experimental C++ one. Version 1.0.1 uses a [unified tree](https://github.com/sgl-project/sglang/blob/v1.0.1/python/sglang/srt/mem_cache/unified_cache/tree_core_registry.py) with a Rust core, and falls back to Python where Rust is not supported.
- **Models with other state.** Some models use sliding-window attention or recurrent (Mamba) layers. For them, equal tokens are not enough. The node must also still hold the window or the recurrent state at that position, so the usable match can be shorter.

---

## 8. Identical prompts still need one token of work

A customer double-clicks and sends the same 2,000-token prompt twice. All 2,000 tokens are in the tree, but SGLang matches at most 1,999. The last token goes through the model again.

The reason is what the cache stores. To pick the first answer token, the engine needs the scores that come out of layer 32 at the last position. The cache contains keys and values, which are inputs to attention for later tokens. It contains no scores and no final hidden state. The only way to get them is to run the last token through all 32 layers, using the 1,999 cached tokens as context.

vLLM applies the same rule in whole blocks. It may reuse at most 1,999 tokens, which is 124 full blocks or 1,984 tokens, and it computes 16.

| Case | SGLang computes | vLLM computes |
|---|---:|---:|
| Same 2,000-token prompt again | 1 | 16 |
| New customer, 1,536 shared | 464 | 464 |
| A's second message, 60 new tokens | 61 | 64 |

In the third case the new prompt has 2,560 tokens: 2,000 + 500 + 60. SGLang finds 2,499 of them and computes the last answer token plus the 60 new ones. This only works if the chat template produces the same tokens for the old turns, which [Serving with SGLang](05_serving_with_sglang.md) examines.

The old answer is not returned. The second request samples its own tokens, and with a temperature above zero the text can differ. Even at temperature zero, a different batch can change rounding and occasionally a token. If you want the same answer for the same question, put a response cache in front of the engine.

---

## 9. A shared cache leaks timing

Reuse makes a request faster, and the client can see that. Suppose someone sends a prompt with the store policy followed by a guess at another customer's text. If the guess is right, more tokens are cached and the first token arrives sooner. Repeating this lets the attacker extend the guess piece by piece. The keys and values are never exposed. The response time is enough.

The size of the signal depends on how much text matches. One hit on 464 tokens saves 12.8 ms, which is easy to see. A single token is 27.5 µs, which is hidden by network noise. Researchers have shown two ways around the noise:

- [Prompt leakage through KV-cache sharing](https://www.ndss-symposium.org/ndss-paper/i-know-what-you-asked-prompt-leakage-via-kv-cache-sharing-in-multi-tenant-llm-serving/) (NDSS 2025) attacks longest prefix match directly. The attacker watches the **order** in which responses return. A correct guess moves ahead in the queue, and one token is enough to change the order. This attack needs `lpm`. The timing attack works with any queue policy.
- [An audit of public APIs](https://arxiv.org/abs/2502.07776) used response times to detect caches shared between customers at seven providers.

The defence is to make prefixes from different owners unequal. SGLang and vLLM both accept a `cache_salt` with a request. SGLang makes it [part of the key](https://github.com/sgl-project/sglang/blob/v1.0.1/python/sglang/srt/mem_cache/radix_cache.py) that selects a child node, so each salt has its own branch under the root:

```mermaid
flowchart TB
  R["root"] --> A["salt = shop A<br/>policy: 1,536 slots, 201 MB"]
  R --> B["salt = shop B<br/>policy: 1,536 slots, 201 MB"]
  A --> A1["customer 1<br/>464"]
  A --> A2["customer 2<br/>464"]
  B --> B1["customer 3<br/>464"]
  X["Shop B guesses<br/>customer 1's text"] -.->|"searches only<br/>shop B's branch"| B
```

Look at the two policy nodes. They contain the same tokens and still occupy separate slots. Isolation costs memory:

| Who shares a salt | Copies of the policy | Peak chats that fit |
|---|---:|---:|
| Everyone | 1 | 409 |
| Each shop, 50 shops | 50, or 10.1 GB | 331 |
| Each customer | one per chat | 158 |

We would start with one salt per organisation. Customers of the same shop can still probe each other, so use a salt per customer when messages contain health, payment or legal details.

The salt works only if the attacker cannot choose it. Set it in your gateway from the authenticated account, make it a long random value, and discard any `cache_salt` that the client sends. The [vLLM security guide](https://docs.vllm.ai/en/latest/usage/security/) gives the same advice, and adds that a salt is not full isolation. Tenants still share the queue and the GPU.

---

## 10. Using these numbers

### How many store chats fit, and are they as fast as before?

The policy takes 1,536 slots once. Each chat needs 464 + 500 = 964 more at its peak.

```math
\frac{396{,}728-1{,}536}{964}=409\ \text{chats}\qquad\text{instead of}\qquad\frac{396{,}728}{2{,}500}=158
```

vLLM fits 404 with 16-token blocks, so the two engines are within about 1% of each other. The chats do not decode as fast as before. A step with about 400 chats takes about 40 ms, because every chat reads the shared policy again. If the limit for inter-token latency is 25 ms, latency caps the batch long before the pool does. Set the limit with `--max-running-requests`.

### How long does a finished chat stay in the cache?

Take 10 new store requests per second. Each one adds 463 or 464 prompt slots and 499 answer slots, about 963 in total. The pool has room for 395,192 / 963 = 410 of them, so it turns over in about **41 seconds**. It is less in practice, because running chats hold locked slots.

A customer who reads for a minute before writing again finds only the policy in the cache. The second message then computes 2,560 - 1,536 = 1,024 tokens, or 28 ms, instead of 61 tokens, which take one 4.8 ms step. If second turns are common, compare the pool's turnover time with the time customers take to reply. SGLang can also keep evicted entries [in CPU memory](https://docs.sglang.io/docs/advanced_features/hicache_design).

### The cached-token count is far below 1,536. Where do we look?

Start the server with `--enable-cache-report`, which returns the number of cached prompt tokens with each response. Then:

1. **A small constant number, such as 12.** The prompts diverge at token 12. Look for a date or a customer name near the top.
2. **Zero for some requests, 1,536 for others.** Look for different salts, different adapters, or several replicas with separate caches.
3. **1,536 when quiet, zero when busy.** The policy was evicted while no store chat was running, or many requests arrived before the first prefill finished.

### Should we turn on longest prefix match?

Add up the distinct prefixes that are used within a few minutes. If they fit in 396,728 slots with room for running chats, keep `fcfs`. If they do not, compare both policies on recorded traffic. Watch the TTFT of requests with nothing cached, because the average hides them. [Benchmarking](06_benchmarking.md) explains how to replay traffic fairly.

---

## 11. A radix tree you can run

This version matches, splits, locks, evicts and inserts like the one described above. It keeps token counts instead of real slots. The first part replays the store chats, and the second replays the four manuals.

```python
from itertools import takewhile, count
class Node:
    def __init__(s, key, parent, now): s.key, s.parent, s.used, s.lock, s.kids = key, parent, now, 0, {}
class Tree:
    def __init__(s, slots): s.root, s.free, s.now = Node((), None, 0), slots, count(1)
    def match(s, toks):
        n, pos, now = s.root, 0, next(s.now)
        while pos < len(toks) and toks[pos] in n.kids:
            c = n.kids[toks[pos]]; c.used = now
            same = sum(1 for _ in takewhile(lambda p: p[0] == p[1], zip(c.key, toks[pos:])))
            if same < len(c.key):                       # stopped inside a node: split it
                top = Node(c.key[:same], n, now); top.lock = c.lock
                n.kids[toks[pos]], top.kids[c.key[same]], c.key, c.parent = top, c, c.key[same:], top
                return top, pos + same
            n, pos = c, pos + same
        return n, pos
    def pin(s, n, d):                                   # +1 or -1 from a node up to the root
        while n: n.lock += d; n = n.parent
    def leaves(s, n): return [n] if not n.kids else [x for k in n.kids.values() for x in s.leaves(k)]
    def run(s, prompt, answer=()):                      # one request, start to finish
        n, hit = s.match(prompt[:-1]); s.pin(n, 1)      # the last token is never matched
        toks = prompt + answer[:-1]                     # the last answer token has no KV
        while s.free < len(toks) - hit:
            v = min((x for x in s.leaves(s.root) if not x.lock), key=lambda x: x.used)
            s.free += len(v.key); del v.parent.kids[v.key[0]]
        s.free -= len(toks) - hit; s.pin(n, -1)
        m, pos = s.match(toks); s.free += pos - hit     # slots that duplicate the tree go back
        if pos < len(toks): m.kids[toks[pos]] = Node(toks[pos:], m, next(s.now))
        return hit, len(prompt) - hit
tag = lambda name, n: tuple((name, i) for i in range(n))
policy, t = tag("policy", 1536), Tree(396_728)
a1, ans = policy + tag("A", 464), tag("A answer", 500)
for name, p, a in [("A", a1, ans), ("B", policy + tag("B", 464), tag("B answer", 500)),
                   ("A again", a1 + ans + tag("A2", 60), ()), ("A's first prompt", a1, ())]:
    print(f"{name:17} cached, computed = {t.run(p, a)}")
jobs = [(m, q) for q in range(2) for m in "WXYZ"]
for order in (jobs, sorted(jobs)):
    t = Tree(396_728)
    print("computed", sum(t.run(tag(m, 120_000) + tag((m, q), 200))[1] for m, q in order))
```

It prints `(0, 2000)` for A, `(1536, 464)` for B, `(2499, 61)` for A's second message and `(1999, 1)` for the repeated prompt. The two queue orders compute 961,600 and 481,600 tokens. The program stores each manual as one node and has no refresh, so it shows the simple model from section 6. It runs one request at a time, so it shows no waiting or retraction.

### Numbers to remember

| Quantity | Value |
|---|---|
| Slot | 1 token, 128 KiB across 64 buffers |
| Pool | 396,728 slots |
| Store policy | 1,536 slots, 201 MB, 0.4% of the pool |
| Prefill with the policy cached | 464 tokens, 12.8 ms instead of 55 ms |
| Peak store chats that fit | 409 shared, 158 not shared |
| Token matching against 16-token blocks | at most 15 tokens, 0.41 ms |
| Identical prompt | 1 token computed |

### Where this connects

| Document | What it adds |
|---|---|
| [Foundations](00_foundations.md) | why 128 KiB per token, and why shared prefixes still cost bandwidth |
| [vLLM architecture](01_vllm_architecture.md) | the step loop, blocks, chained hashes and preemption |
| [Serving with SGLang](05_serving_with_sglang.md) | how to write prompts and programs that keep the prefix intact |
| [Benchmarking](06_benchmarking.md) | how to compare two engines without the cache distorting the result |
| [SGLang performance](09_sglang_performance.md) | overlap scheduling, queue policies in detail, and what shares a step |

**Next:** [Serving with vLLM](04_serving_with_vllm.md) covers the API in front of the engine.
