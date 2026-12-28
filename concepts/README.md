# Concepts

These documents explain how LLM inference works as we understand it, with the arithmetic and what it
means for serving. The [notebooks](../notebook/) run the same ideas as code.

**Naming:** `NN_topic_name.md`, numbered in reading order. Diagrams live in `diagrams/` with the same number.

| # | Topic | Status | Core ideas |
|---|---|---|---|
| 00 | [Foundations](00_foundations.md) | ✅ | Forward pass, KV cache, VRAM budget, compute-bound vs memory-bound, batching, latency metrics, cost |
| 01 | Architecture | ⬜ | The parts of a serving engine: scheduler, KV-cache manager, workers |

Status: ⬜ not started · 🟨 in progress · ✅ done
