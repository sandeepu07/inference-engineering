# Concepts

These documents explain how LLM inference works as we understand it, with the arithmetic and what it
means for serving. The [notebooks](../notebook/) run the same ideas as code.

**Naming:** `NN_topic_name.md`, numbered in reading order. Diagrams live in `diagrams/` with the same number.

| # | Topic | Status | Core ideas |
|---|---|---|---|
| 00 | [Foundations](00_foundations.md) | ✅ | Forward pass, KV cache, VRAM budget, compute-bound vs memory-bound, batching, latency metrics, cost |
| 01 | [vLLM architecture](01_vllm_architecture.md) | ✅ | Processes, step loop, continuous batching, paged KV blocks, chunked prefill, prefix caching, preemption, async scheduling |

Status: ⬜ not started · 🟨 in progress · ✅ done
