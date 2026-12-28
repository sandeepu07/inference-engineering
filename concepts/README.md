# Concepts

These documents explain how LLM inference works as we understand it, with the arithmetic and what it
means for serving. The [notebooks](../notebook/) run the same ideas as code.

**Naming:** `NN_topic_name.md`, numbered in reading order. Diagrams live in `diagrams/` with the same number.

| # | Topic | Status | Core ideas |
|---|---|---|---|
| 00 | [Foundations](00_foundations.md) | ✅ | Forward pass, KV cache, VRAM budget, compute-bound vs memory-bound, batching, latency metrics, cost |
| 01 | [vLLM architecture](01_vllm_architecture.md) | ✅ | Processes, step loop, continuous batching, paged KV blocks, chunked prefill, prefix caching, preemption, async scheduling |
| 02 | [Tiling](02_tiling.md) | ✅ | How a GPU multiplies a matrix larger than its on-chip memory: tiles, chunks, waves, L2 reuse, decode against prefill |
| 03 | [SGLang architecture](03_sglang_architecture.md) | ✅ | Three processes, token slots, the radix tree, locks and eviction, cache-aware ordering, comparison with vLLM |
| 04 | [Serving with vLLM](04_serving_with_vllm.md) | ✅ | Chat templates, streaming, sampling, constrained decoding, tool calls, LoRA adapters |
| 05 | [Serving with SGLang](05_serving_with_sglang.md) | ✅ | Multi-turn chats and agents, what breaks a prefix, a full pool, gen/select/fork programs |
| 06 | [Benchmarking](06_benchmarking.md) | ✅ | Load generators, open and closed loops, percentiles, Little's law, goodput, fair comparisons, a simulation |
| 07 | [vLLM performance](07_vllm_performance.md) | ✅ | Memory share, chat cap, token budget, prefix caching, CUDA graphs, a tuning procedure |
| 08 | [A transformer by hand](08_transformer_by_hand.md) | ✅ | Embeddings, attention, heads, FFN, layer norm and logits with real numbers, parameter counts, which matrices get cached |
| 09 | [SGLang performance](09_sglang_performance.md) | ✅ | Chunk size and mixed chunk, overlap scheduling, queue policies, running cap, attention kernels |
| 10 | [Number formats](10_number_formats.md) | ✅ | FP16, BF16, FP8, INT8 and INT4: range, precision, overflow, hardware support |
| 11 | [Quantization](11_quantization.md) | ✅ | Groups and scales, bits per weight, weight-only against weights and activations, KV in 8 bits, testing quality |
| 12 | [Mixture of experts](12_mixture_of_experts.md) | ✅ | Router and experts, tensor, pipeline, data and expert parallelism, traffic between GPUs, load balancing |

Status: ⬜ not started · 🟨 in progress · ✅ done

## Reading order

Read 00 to 12 in order, and skip 08 if you already know how attention works. If queries, keys and values are new to you, start with 08. The arrows show which document each one builds on most.

```mermaid
flowchart LR
  D08["08 Transformer by hand"] --> D00["00 Foundations"]
  D00 --> D01["01 vLLM architecture"]
  D00 --> D02["02 Tiling"]
  D00 --> D10["10 Number formats"]
  D01 --> D03["03 SGLang architecture"]
  D01 --> D04["04 Serving with vLLM"]
  D03 --> D05["05 Serving with SGLang"]
  D01 --> D06["06 Benchmarking"]
  D06 --> D07["07 vLLM performance"]
  D07 --> D09["09 SGLang performance"]
  D03 --> D09
  D10 --> D11["11 Quantization"]
  D02 --> D11
  D11 --> D12["12 Mixture of experts"]
```

Most examples share one setup, so numbers carry over between documents: Llama 3.1 8B on one H100, serving a support assistant for an online store. The numbers are calculated from published specifications unless the text links a source or says that they come from a simulation.
