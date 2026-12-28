# Tiling: how a GPU multiplies a matrix that does not fit on the chip

One weight matrix of an 8B model takes 117 MB, and each of the GPU's 132 compute blocks has at most 228 KiB of working memory for it. The GPU cuts the work into 1,792 tiles and reads each weight from VRAM once instead of 2,000 times. That cuts 470 GB of traffic to 191 MB and turns a 140 ms multiply into one that takes 0.24 ms at peak arithmetic speed.

Our view:

- **Tiling is about reuse.** A byte that arrives on the chip should do as much arithmetic as possible before it is evicted.
- **The order of the tiles matters as much as their size.** Running them by row instead of by column would re-read the weights about 14 times.
- **Decode wastes tensor cores, and this usually costs no time.** This multiply takes 35 µs with 1 chat and 36.5 µs with 128, because reading the weights sets the time.
- **Kernel choice is a performance setting.** Two programs that do the same multiply can differ in speed, and in the last bits of the answer.

We calculated every number below from published specifications, except where we link to somebody else's measurement. The reference setup is the one in [Foundations](00_foundations.md#1-the-reference-setup): Llama 3.1 8B in BF16 on one H100 SXM.

---

## 1. The multiply we will follow

The MLP in each layer starts by widening every token vector from 4,096 numbers to 14,336. This is the **up-projection**. In a prefill of 2,000 tokens it is one matrix multiply:

```math
\underset{2{,}000\times14{,}336}{Y}=\underset{2{,}000\times4{,}096}{X}\cdot\underset{4{,}096\times14{,}336}{W}
```

X holds one row per token. W holds the weights. M is the number of rows of Y (2,000), N is the number of columns (14,336), and **K** is the side that X and W share (4,096). Each number in Y is a dot product of length K, so it needs 4,096 multiplies and 4,096 adds:

```math
2MNK=2\times2{,}000\times14{,}336\times4{,}096=235\ \text{GFLOP}
```

At 989 TFLOPS that is 0.24 ms. Each of the 32 layers has three MLP multiplies of this size, so a step runs 96 of them.

![X, W and Y to scale, with one tile, its strips and one chunk](diagrams/02_shapes.svg)

In the upper part, look at how small the orange tile is. Everything in the lower part happens inside one SM to produce that one tile.

### Why the obvious method fails

Suppose a core fetches one row of X and one column of W for each output number. That is 16 KiB of reads for 8,192 FLOPs, or 0.5 FLOPs per byte. For all 28.7 million outputs it adds up to 470 GB, which takes **140 ms** at 3.35 TB/s. The arithmetic needs 0.24 ms.

The matrices themselves are only 16.4 + 117.4 + 57.3 = 191 MB, which takes 0.057 ms to move. The naive method re-reads each weight once for every token and each input once for every output column. The rest of this document is about removing those repeated reads.

---

## 2. The places a number can live

| Level | Capacity on an H100 | Share of W it can hold | Who can use it |
|---|---:|---:|---|
| VRAM | 80 GB | all of it | every SM |
| L2 cache | 50 MB | 43% | every SM |
| Shared memory | up to 228 KiB per SM | 1/503 | threads in one thread block |
| Registers | 256 KiB per SM | 1/448 | one thread |

An **SM (streaming multiprocessor)** is one of the H100's [132 compute blocks](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/), each with 4 tensor cores. **Shared memory** is the part of an SM's 256 KiB of L1 memory that a program fills and empties by explicit instruction. [NVIDIA's tuning guide](https://docs.nvidia.com/cuda/hopper-tuning-guide/index.html) gives a maximum of 228 KiB per SM, and 227 KiB for a single program instance. L2 works differently. It is a **cache**, so the hardware decides what stays. A program influences it mainly through the order of its reads. NVIDIA also offers hints that ask L2 to keep some data longer.

A program on the GPU is called a **kernel**. It starts as many **thread blocks**. A thread block is a group of threads that runs on one SM and shares that SM's shared memory.

```mermaid
flowchart TB
  V[("VRAM · 80 GB<br/>all of X, W and Y")]
  L[("L2 · 50 MB<br/>all of X + 9 strips of W<br/>25.8 MB")]
  S["Shared memory · 228 KiB per SM<br/>2 to 7 chunk pairs of 32 KiB"]
  T["4 tensor cores per SM<br/>one instruction:<br/>64 × 16 by 16 × 128"]
  R["Registers · 256 KiB per SM<br/>128 × 128 running sums, 64 KiB"]
  V ==>|"each strip read once<br/>1,229 FLOPs per byte"| L
  L ==>|"each strip read by many SMs<br/>64 FLOPs per byte"| S
  S --> T
  T <-->|"add 64 times"| R
  R -->|"once per tile, 32 KiB"| V
```

Follow the two thick arrows. Each has its own bandwidth and its own intensity (FLOPs per byte moved), and a kernel has to satisfy both. Section 5 works out the numbers.

---

## 3. Cutting the work: tiles, strips and chunks

NVIDIA documents the method in its [matrix multiplication guide](https://docs.nvidia.com/deeplearning/performance/dl-performance-matrix-multiplication/index.html). Partition the output into tiles, give each tile to a thread block, and let the block step through K while it accumulates.

**Tile.** We cut Y into tiles of 128 × 128. There are ⌈2,000 / 128⌉ = 16 rows and 14,336 / 128 = 112 columns, so **1,792 tiles**.

**Strip.** One tile depends on 128 full rows of X and 128 full columns of W. Each strip is 128 × 4,096 × 2 bytes = 1 MiB. The two together are 2 MiB, nine times larger than shared memory.

**K chunk.** A dot product can be added up in pieces. We cut K into 64 chunks of 64, and the thread block holds only a few chunks of each strip at a time. It multiplies one pair and adds the result to the sums:

```math
Y_{tile}=\sum_{c=1}^{64}X_{chunk\,c}\cdot W_{chunk\,c}
```

A chunk pair is 128 × 64 of X and 64 × 128 of W, 16 KiB each. The result of every pair is a full 128 × 128 block of partial sums. The sums stay in registers as FP32, which takes 64 KiB, and are rounded to BF16 and written to VRAM once at the end. Keeping them on the chip saves 63 round trips. FP32 also limits the rounding error over 4,096 additions. A running sum in BF16 has only 128 steps per power of two, so it would soon be too large for small terms to change it. [Number formats](10_number_formats.md#3-range-against-precision) compares the step sizes.

```mermaid
sequenceDiagram
  participant V as VRAM
  participant L as L2 cache
  participant S as Shared memory (2 buffers)
  participant T as Tensor cores + registers
  Note over T: running sums = 0 (64 KiB)
  V->>L: X and W, chunk 1
  L->>S: chunk pair 1 into buffer A (32 KiB)
  par multiply
    S->>T: A: 2.1 MFLOP, 0.28 µs at peak
  and load ahead
    L->>S: chunk pair 2 into buffer B (32 KiB)
  end
  Note over S,T: swap buffers, repeat to chunk 64
  T->>V: round to BF16, write tile once (32 KiB)
  Note over T: 17.9 µs of arithmetic per tile
```

Look at the parallel section. A block that loaded a chunk and then multiplied it would leave the tensor cores idle during every load. With at least two buffers, one is being filled while the other is being multiplied. In CUTLASS, NVIDIA's open-source kernel library, [separate groups of warps](https://github.com/NVIDIA/cutlass/blob/main/media/docs/cpp/efficient_gemm.md#hopper-warp-specialization) do the loading and the multiplying on Hopper. Each buffer goes through a small cycle:

```mermaid
stateDiagram-v2
  direction LR
  [*] --> Empty
  Empty --> Loading: loader starts copying the next 32 KiB
  Loading --> Full: copy complete, barrier signals
  Full --> InUse: 8 tensor core instructions
  InUse --> Empty: multiplier releases the buffer
  Empty --> [*]: after chunk 64
```

If a multiplier often finds no full buffer, the kernel is waiting for memory. If the loader often finds no empty buffer, the kernel is limited by arithmetic, which is what we want.

---

## 4. Waves: 1,792 tiles on 132 SMs

If each SM runs one tile at a time, 132 tiles run together. NVIDIA calls such a round a **wave**. Our multiply needs 1,792 / 132 = 13.6, so 14 waves. The last one has 76 tiles and leaves 56 SMs idle. (Real SMs start their next tile when they finish the previous one, so real waves overlap. The count still predicts the time well when all tiles take equally long.)

The remaining question is which 132 tiles go first.

![Tiles coloured by wave in two orders, with the L2 space each needs](diagrams/02_waves.svg)

Compare the two bars with the 50 MB mark.

- **By column.** A wave covers a little over 8 columns of 16 tiles. It needs all of X (16.4 MB) and 9 strips of W (9.4 MB). This fits. X stays in L2 for the next wave, and W passes through once.
- **By row.** A wave covers one row of 112 tiles and part of the next. It needs only 2 strips of X, but all 117.4 MB of W. The start of W is evicted before the next wave asks for it, so the kernel reads W again in every wave.

We replayed both orders through a simulated L2 that evicts the least recently used chunk (the code is in section 10):

| Order | From VRAM, with writing Y | Memory time | Arithmetic time | Limited by |
|---|---:|---:|---:|---|
| No sharing: each tile loads its own strips | 3.77 GB | 1.13 ms | 0.24 ms | memory |
| By row | 1.69 GB | 0.51 ms | 0.24 ms | memory |
| **By column** | **0.19 GB** | **0.057 ms** | **0.24 ms** | **compute** |
| By column, if only 25 MB of L2 is usable | 0.40 GB | 0.12 ms | 0.24 ms | compute |

The last column compares arithmetic with the VRAM link only. Section 5 checks the link from L2 to the SMs, which is also too slow unless SMs share their loads.

**The rule is to keep the small matrix in L2 and read the large one through it once.** CUTLASS aims at the same reuse by [mapping consecutive thread blocks to compact regions](https://github.com/NVIDIA/cutlass/blob/main/media/docs/cpp/efficient_gemm.md#threadblock-rasterization) of the output, so that neighbours read the same data at about the same time.

The 25 MB row is a safety check. [Published microbenchmarks](https://arxiv.org/abs/2501.12084) describe the Hopper L2 as two partitions, each closer to half of the SMs. If both halves had to keep their own copy of X, the useful capacity could be nearer 25 MB. X would then be re-read in every wave, and the multiply would still be compute-bound.

---

## 5. Intensity at each level

[Foundations](00_foundations.md#6-compute-bound-or-memory-bound) compares FLOPs per byte with one ridge point, 295. That ridge describes the VRAM link. The L2 link has a ridge of its own.

| Reads counted | FLOPs per byte | Bandwidth needed for 989 TFLOPS |
|---|---:|---:|
| VRAM, one output number at a time | 0.5 | 1,980 TB/s |
| VRAM, every tile fetches its own strips | 62 | 15.9 TB/s |
| VRAM, strips shared through L2 | 1,229 | 0.8 TB/s |
| L2 to shared memory, 128 × 128 tiles | 64 | 15.5 TB/s |

The first three rows include writing Y. The 64 in the last row comes from the tile shape alone. A chunk pair moves 32,768 bytes and feeds 2,097,152 FLOPs. For a tile of $`m\times n`$ in a 2-byte format:

```math
I_{tile}=\frac{2\,m\,n\,k}{2\,(m+n)\,k}=\frac{m\,n}{m+n}
```

The chunk length $`k`$ cancels. It sets how much shared memory a buffer takes, and the tile shape sets how much traffic the SM causes. A 64 × 64 tile gives 32, 128 × 128 gives 64 and 256 × 128 gives 85.

The last row needs more than the hardware seems to deliver. NVIDIA does not publish an L2 bandwidth for the H100 that we could find. The same microbenchmark paper measured 4,472 bytes per clock on an H800 PCIe card, an export version with 114 SMs. That is about 7.8 TB/s at 1,755 MHz. An H100 SXM has 132 SMs and may reach somewhat more, but the 128 × 128 tile asks for twice the measured rate. **Reading each weight from VRAM once is necessary, but it is not enough.**

Hopper kernels reduce this traffic with **thread block clusters**, which are groups of thread blocks on neighbouring SMs. The hardware can [multicast one load](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#data-movement-and-conversion-instructions-cp-async-bulk) into the shared memory of several blocks in the cluster. Four SMs working on a 2 × 2 group of tiles then load like one 256 × 256 tile, at 128 FLOPs per byte, and need 7.7 TB/s. NVIDIA's [Hopper example in CUTLASS](https://github.com/NVIDIA/cutlass/blob/main/examples/48_hopper_warp_specialized_gemm/48_hopper_warp_specialized_gemm.cu) uses 128 × 128 tiles, a K chunk of 32 and clusters of 4 × 2, which gives 171 FLOPs per byte and 5.8 TB/s.

---

## 6. Inside one SM: warps and fragments

![Memory layout of one SM and the split of a tile between warps](diagrams/02_sm.svg)

Read the two bars first. Two chunk pairs use 64 KiB of shared memory, so there is room for deeper buffering. The running sums fill a quarter of the registers.

A **warp** is 32 threads that execute the same instruction together. On Hopper the tensor cores are driven by a **warpgroup**, which is four consecutive warps, 128 threads. The instruction is `wgmma`, and the [PTX reference](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html#asynchronous-warpgroup-level-matrix-instructions) fixes its shape for BF16:

- M is always 64 rows.
- N is a multiple of 8, up to 256 columns.
- K is 16.

With N = 128, one instruction multiplies 64 × 16 of X by 16 × 128 of W and adds the result to 64 × 128 sums. Our tile has 128 rows, so it takes two warpgroups. Each issues 4 instructions per chunk to cover 64 values of k.

NVIDIA calls the part of a matrix held by one thread its **fragment**. The PTX reference gives each warp 16 of the 64 rows, and each thread 64 of the sums. The sums must be divided because a thread cannot read another thread's registers. W has to be in shared memory, where every warp can reach it. X can be in shared memory or in registers.

The diagram pairs each warp with one tensor core. NVIDIA documents four tensor cores per SM and four warps per warpgroup, and the pairing is our reading of that.

The fixed 64 rows matter for the next section. **The hardware has no BF16 `wgmma` for one row.** A kernel can use an older warp-level instruction with 16 rows, or it can fill the unused rows with zeros.

---

## 7. Decode: the same matrix with very few rows

In decode, each chat contributes one token, so X has one row per chat. W is unchanged, and so are the 112 tile columns. With 128 chats or fewer there is one row of tiles: 112 tiles, one wave, 20 idle SMs.

The next table assumes that every tile does the arithmetic of a full 128 × 128 tile, even where rows are empty. NVIDIA's guide says that [all tiles perform the same amount of maths](https://docs.nvidia.com/deeplearning/performance/dl-performance-matrix-multiplication/index.html), and calls the loss **tile quantization**. One tile takes 17.9 µs at one SM's share of the peak.

| Chats | Tile rows used | Tiles, waves | Read X, W, write Y | Tile arithmetic | Longer of the two, per chat | FLOPs per byte |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1 of 128 | 112, 1 | **35.1 µs** | 17.9 µs | 35.1 µs | 1.0 |
| 16 | 16 of 128 | 112, 1 | **35.2 µs** | 17.9 µs | 2.20 µs | 16 |
| 128 | 128 of 128 | 112, 1 | **36.5 µs** | 17.9 µs | 0.28 µs | 123 |
| 129 | 129 of 256 | 224, 2 | **36.8 µs** | 35.8 µs | 0.29 µs | 123 |
| 256 | 256 of 256 | 224, 2 | **38.5 µs** | 35.8 µs | 0.15 µs | 233 |

With one chat, the tensor cores compute 128 rows and 127 of them are thrown away. The multiply still takes 35 µs because reading W takes 35 µs. **Empty rows waste arithmetic that was idle anyway.** This is why adding chats costs almost no time in the weight multiplies. This one takes 4% longer with 128 chats than with one.

![Read time and tile arithmetic against the number of rows](diagrams/02_rows.svg)

The multiply takes as long as the higher of the blue and orange lines. The blue line hardly rises, because W is most of the traffic. The orange line jumps once for every 128 rows. From 129 to 256 rows it is still just under the blue line.

### Do the 20 idle SMs matter?

We think they do not here. To deliver 3.35 TB/s, each of the 112 busy SMs has to pull 30 GB/s. The L2 measurement in section 5 leaves about 70 GB/s for each. This is an estimate, because a kernel also has to keep enough loads in flight. It would matter with far fewer tiles, and then a library can cut K as well. The [cuBLAS documentation](https://docs.nvidia.com/cuda/cublas/index.html#gemm-algorithms-numerical-behavior) says some algorithms split K to occupy more of the GPU when K is large compared with M and N. Different blocks then compute partial sums of the same tile, and an extra pass adds them.

### 128 is not a special batch size

A full tile looks like a reason to run 128 chats. It is a coincidence of our tile size. At 129 chats the tile count doubles and the time grows by 1%, provided that a cluster loads each strip of W once for both tile rows. Without that, the L2 link would add about 8 µs. Memory for the KV cache sets the number of chats. The pool on this GPU holds [157 whole chats at peak length](01_vllm_architecture.md), and a full decode step reaches only 38 FLOPs per byte with 128 chats, because attention also reads 37.7 GB of KV that belongs to individual chats.

---

## 8. Prefill: where rows cost time

Every prompt token in the step adds a row of X. Beyond 256 rows the orange line is on top, so the tile count sets the time.

| Prompt tokens in the step | Tiles, waves | Useful arithmetic | Tile arithmetic | Read and write | Time per token |
|---:|---:|---:|---:|---:|---:|
| 128 | 112, 1 | 15.2 µs | 17.9 µs | **36.5 µs** | 0.28 µs |
| 464 | 448, 4 | 55.1 µs | **71.7 µs** | 40.2 µs | 0.15 µs |
| 512 | 448, 4 | 60.8 µs | **71.7 µs** | 40.7 µs | 0.14 µs |
| 2,000 | 1,792, 14 | 237.5 µs | **250.8 µs** | 57.1 µs | 0.13 µs |
| 2,048 | 1,792, 14 | 243.2 µs | **250.8 µs** | 57.6 µs | 0.12 µs |
| 2,049 | 1,904, 15 | 243.3 µs | **268.7 µs** | 57.6 µs | 0.13 µs |

Large prefills use tiles well. At 2,000 tokens the loss to part-filled tiles and the last wave is 5%. This explains little of the gap between the 32 ms ideal and the 55 ms we assume for a whole prefill in Foundations. We attribute the rest to L2 traffic, attention, smaller kernels and launch time, which this model leaves out.

**Take the store assistant**, a support chat for an online shop. Its prompts start with the same 1,536 tokens of policies and tool descriptions, followed by 464 tokens about one customer. When the engine reuses the shared part from its [prefix cache](03_sglang_architecture.md), X shrinks from 2,000 rows to 464. The up-projection drops from 251 µs to 72 µs, a factor of 3.5 for 4.3 times fewer tokens. W is still read in full. The cached prefix removes rows, and it never removes the read of the weights.

The same arithmetic sets a floor for [chunked prefill](01_vllm_architecture.md), where the engine splits a prompt over several steps. A 128-token chunk alone takes 2.3 times as long per token as a full prompt, because only 128 rows share the read of W. In a real engine the chunk joins decode rows in one matrix, so 128 chats plus a 512-token chunk are one X of 640 rows and one read of W. [vLLM performance](07_vllm_performance.md) covers how to set that budget.

---

## 9. Who chooses the tile

The tile in this document is an illustration. This is what we know and what we assume:

| Documented by NVIDIA | Our model |
|---|---|
| Output tiles, stepping through K, waves, tile quantization | 128 × 128 tiles with a K chunk of 64 for this multiply |
| Tile sizes that cuBLAS [can use](https://docs.nvidia.com/deeplearning/performance/dl-performance-matrix-multiplication/index.html), from 64 × 64 to 256 × 128, with larger ones more efficient (measured on an A100) | One tile per SM at a time |
| A heuristic picks the kernel from the shapes and the GPU | Every tile runs at the SM's peak rate |
| The `wgmma` shapes and the 228 KiB limit | L2 evicts the least recently used chunk |

**cuBLAS** is NVIDIA's library for matrix multiplies. It ships many kernels, and its rules for choosing one are not published. You can still read its choice. The [cuBLASLt interface](https://docs.nvidia.com/cuda/cublas/index.html#cublasltmatmulheuristicresult-t) returns the algorithm it selected, with a tile ID and a wave count, for a given shape.

```mermaid
flowchart TD
  A["Shape of this step<br/>M rows · N = 14,336 · K = 4,096"] --> B{"Enough tiles of 256 × 128<br/>to fill 132 SMs?"}
  B -->|"yes: 2,000 rows<br/>896 tiles, 7 waves of double tiles"| C["Large tile<br/>85 FLOPs per byte from L2"]
  B -->|"no: 256 rows or fewer<br/>(times below are for 128)"| D{"Does the tile arithmetic<br/>take longer than the reads?"}
  D -->|"no: BF16 weights<br/>17.9 vs 36.5 µs"| E["Tile choice barely matters<br/>memory sets the time"]
  D -->|"yes: INT4 weights<br/>17.9 vs 10.2 µs"| F["Smaller tile, 64 × 64<br/>up to 64 rows: 224 tiles, 9.0 µs"]
  F --> G["Cost: 32 FLOPs per byte from L2"]
```

This is our reasoning for a kernel choice, and cuBLAS may decide differently. Compare the 85 with the 32. A large tile lowers L2 traffic. Then compare 17.9 with 9.0. A small tile wastes less arithmetic when the matrix is thin.

Two consequences reach the people who run a serving engine:

1. **The result can change with the batch size.** cuBLAS [states](https://docs.nvidia.com/cuda/cublas/index.html#experimental-batch-invariance) that results may depend on the problem shape, because it is free to select other kernels or split K for other shapes. Partial sums added in another order round differently. The same prompt at temperature 0 can then produce a different token when the server is busier. By default, vLLM [does not guarantee reproducible results](https://docs.vllm.ai/en/latest/usage/reproducibility.html).
2. **An engine comparison can be a kernel comparison.** Weight multiplies usually go through the same library in every engine. Attention does not, because its scores must never leave the chip, so engines use special kernels for it. [SGLang performance](09_sglang_performance.md) shows which ones each engine picks.

---

## 10. A simulation of the tile order

This replays every chunk load through an L2 model and reproduces the tables above.

```python
from collections import OrderedDict
from math import ceil

BW, FLOPS, SMS = 3.35e12, 989e12, 132

def up_projection(rows, order="col", l2=50e6, K=4096, N=14336, tile=128, chunk=64):
    R, C = ceil(rows / tile), ceil(N / tile)
    tiles = [(r, c) for c in range(C) for r in range(R)]     # column by column
    if order == "row":
        tiles.sort()
    cache, used, read = OrderedDict(), 0, 0
    for start in range(0, len(tiles), SMS):                  # one wave
        for k in range(ceil(K / chunk)):                     # SMs walk K together
            for r, c in tiles[start:start + SMS]:
                x_rows = min(tile, rows - r * tile)
                for key, size in ((("X", r, k), 2 * x_rows * chunk),
                                  (("W", c, k), 2 * tile * chunk)):
                    if key not in cache:                     # miss: fetch from VRAM
                        read, used, cache[key] = read + size, used + size, size
                    cache.move_to_end(key)
                    while used > l2:
                        used -= cache.popitem(last=False)[1]
    moved = read + 2 * rows * N                              # plus writing Y once
    waves = ceil(len(tiles) / SMS)
    t_tiles = waves * 2 * tile * tile * K / (FLOPS / SMS)    # empty rows count too
    print(f"{rows:5} rows {order} L2 {l2/1e6:.0f} MB: {len(tiles):5} tiles {waves:3} waves "
          f"{moved/1e6:7.1f} MB  memory {moved/BW*1e6:6.1f} us  tiles {t_tiles*1e6:6.1f} us  "
          f"{2*rows*N*K/moved:7.1f} FLOPs/B")

up_projection(2000)
up_projection(2000, order="row")
up_projection(2000, l2=25e6)
for rows in (1, 16, 128, 129, 256, 464):
    up_projection(rows)
```

It leaves out launch time, L2 bandwidth, multicast and stalls, so its times are lower bounds.

---

## 11. Using these numbers

### Should we cap the batch at a multiple of 128?

Not for decode. Up to 256 rows, reading W sets the time of this multiply, and going from 128 to 129 chats adds 0.3 µs per matrix. Set the cap from KV memory and from the token latency you promised. Rounding matters more for prefill-only steps with a few hundred rows. There, 464 and 512 tokens cost the same 72 µs, so the 48 extra tokens are free.

### Does padding prompts to a common length help?

No. An engine that packs prompts puts the real tokens of all requests into one X. Suppose we pad 8 store assistant prompts of 464 uncached tokens to 2,000. X grows from 3,712 rows to 16,000, and the arithmetic grows 4.3 times to produce rows nobody uses. Tile quantization wastes at most 127 rows for the whole step, however many prompts are in it.

### We quantized the weights to INT4 and decode is not 4 times faster. Why?

Take the up-projection with 128 chats. W shrinks from 117.4 to 29.4 MB (ignoring scales), so the reads fall from 36.5 to 10.2 µs. If the kernel expands the weights to BF16 before multiplying, the tile arithmetic is still 17.9 µs, so the tiles now set the time. The gain for this matrix is 36.5 / 17.9 = 2.0 times, not 3.6. Kernel shape starts to matter once the weights are small. The KV cache does not shrink at all, so the whole step gains even less, at most 1.2 times. [Quantization](11_quantization.md#5-what-each-choice-does-on-our-h100) works that out.

### A profiler shows 99% GPU utilization during single-chat decode. Is the GPU busy?

It is busy reading. That metric says a kernel was running, and says nothing about how many tensor cores had work. One row in a 128-row tile on 112 of 132 SMs uses under 1% of the available tile rows. Useful arithmetic takes 0.12 µs of the 35 µs. Compare measured tokens per second with weight bytes divided by bandwidth instead.

### How would the picture change on a larger GPU?

Keep the method and replace four numbers: SM count, L2 size, VRAM bandwidth and peak FLOPS. For example, 264 such SMs would finish the 1,792 prefill tiles in 7 waves instead of 14. In decode with 128 chats they would still get only 112 tiles, so 152 SMs would have nothing to do unless the kernel used smaller tiles or split K. Thin matrices benefit least from extra SMs.

### Numbers to remember

| Quantity | Value |
|---|---|
| Up-projection weights against shared memory of one SM | 117 MB against 228 KiB, 503 times |
| Tiles and waves, 2,000-token prefill | 1,792 tiles, 14 waves |
| One tile | 2 strips of 1 MiB, 64 chunk pairs of 32 KiB, 64 KiB of sums |
| FLOPs per byte: naive, one tile, shared through L2 | 0.5, 64, 1,229 |
| Traffic from an $`m\times n`$ tile in BF16 | mn / (m + n) FLOPs per byte |
| One full tile on one SM | 17.9 µs |
| Reading this W once | 35 µs |
| Largest X for which reading W sets the time | 256 rows |

---

## Where this connects

| Document | What it adds |
|---|---|
| [Foundations](00_foundations.md) | the roofline and the step time for the whole model |
| [vLLM architecture](01_vllm_architecture.md) | who decides how many rows X has in each step |
| [SGLang architecture](03_sglang_architecture.md) | how cached prefixes remove rows |
| [vLLM performance](07_vllm_performance.md) | choosing the token budget, which is the largest X |
| [SGLang performance](09_sglang_performance.md) | attention kernels, and why they distort comparisons |
| [Quantization](11_quantization.md) | what happens when W gets smaller |

**Next:** [SGLang architecture](03_sglang_architecture.md) looks at how an engine finds the rows it does not have to compute at all.
