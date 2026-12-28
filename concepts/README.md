# Concepts

How LLM inference works, written up as we understand it: the mechanism, the arithmetic behind it, and
what it means for serving. The [notebooks](../notebook/) run the ideas; these documents reason them through.

**Naming:** `NN_topic_name.md`, numbered in reading order. Diagrams live in `diagrams/` with the same number.

| # | Topic | Status | Core ideas |
|---|---|---|---|
| 00 | [Foundations](00_foundations.md) | ✅ | Forward pass, KV cache, VRAM budget, compute-bound vs memory-bound, batching, latency metrics, cost |
| 01 | Architecture | ⬜ | How a serving engine is put together: scheduler, KV-cache manager, workers |

Status: ⬜ not started · 🟨 in progress · ✅ done
