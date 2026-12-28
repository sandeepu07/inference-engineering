# Number formats: what 16, 8 and 4 bits can store

A cached key element of 5.3 becomes 5.3125 in BF16, 5.5 in FP8 E4M3 and 4.57 in INT4. In return, FP8 takes half the bytes of BF16 and INT4 takes a quarter. On our H100, storing the KV cache in FP8 raises the store assistant from 404 chats to 811.

Our view:

- **A format divides a fixed number of bits between range and precision.** Exponent bits set how large and how small a value can be. Mantissa bits set how finely it is rounded.
- **Running out of range is worse than running out of precision.** Rounding to E4M3 costs a few percent. Overflow turns 2,622 into 448, or into NaN.
- **Storing a format and calculating in it are different.** Any GPU can store FP8 bytes. Only Ada, Hopper and newer NVIDIA GPUs multiply them directly.
- **What to compress first depends on what is short.** If requests queue because the pool is full, it is usually the KV cache. If the weights leave no room for chats, it is the weights. If steps are slow, it is whichever of the two a step reads more of.

We calculated the storage, timing and capacity numbers from the formats, published specifications and the setup in [Foundations](00_foundations.md#1-the-reference-setup). The accuracy results come from the linked papers.

---

## 1. How a float is built

A floating-point number has three fields:

- **Sign**, 1 bit.
- **Exponent**, which picks a power of two. The value lies between that power and the next one.
- **Mantissa**, which counts equal steps between those two powers. With $`M`$ mantissa bits there are $`2^M`$ steps.

```math
\text{value}=(-1)^{s}\times 2^{\,e-\text{bias}}\times\left(1+\frac{m}{2^{M}}\right)
```

The **bias** is a constant that lets the unsigned exponent field express negative powers. It is 7 for E4M3, 15 for FP16 and E5M2, and 127 for BF16 and FP32. In the name E4M3, E is the number of exponent bits and M is the number of mantissa bits.

Take 5.3, one element of a key that the store assistant has cached. We chose this value for the example. It lies between 4 and 8.

```mermaid
flowchart LR
  A["Input 5.3"] --> B["Power of two below: 4<br/>exponent field 2 + 7 = 9<br/>bits 1001"]
  B --> C["E4M3 has 8 steps<br/>from 4 to 8<br/>each step is 0.5"]
  C --> D["(5.3 - 4) / 0.5 = 2.6<br/>round to 3, bits 011"]
  D --> E["Stored byte 0 1001 011<br/>reads back 4 + 3 × 0.5 = 5.5"]
```

The error appears in the third and fourth boxes, where 5.3 has to take one of 8 steps. BF16 has 128 steps in the same interval, so its step is 0.031 and it stores 5.3125.

The step doubles each time the value crosses a power of two. A float therefore keeps the *relative* error roughly constant, while the absolute error grows with the value.

Values below the smallest normal power are **subnormal**. The exponent field is 0, the leading 1 disappears, and the steps stay the same size down to zero. In E4M3 that step is $`2^{-9}`$, about 0.002.

---

## 2. One value in seven formats

![5.3 stored in FP32, FP16, BF16, FP8 E4M3, FP8 E5M2, INT8 and INT4](diagrams/10_bit_layouts.svg)

Compare the blue cells first. FP32 and BF16 have the same 8 exponent bits, so BF16 is FP32 with 16 mantissa bits removed. FP16 and E5M2 share 5 exponent bits in the same way. Then compare the green cells, which decide how close the last column gets to 5.3.

**INT8** and **INT4** have no exponent. They store a whole number, and a group of values shares one **scale**, a higher-precision number that converts it back. The scale is the group's largest absolute value divided by the largest integer in use, 127 for INT8 or 7 for INT4:

```math
q=\mathrm{round}\left(\frac{x}{\text{scale}}\right)\qquad x'=q\times\text{scale}
```

If the largest neighbour of 5.3 is 16, the INT8 scale is 16/127 = 0.126. Then 5.3 / 0.126 = 42.07, which is stored as 42 and reads back as 5.291. How many values share a scale, and what the scales cost in memory, is covered in [Quantization](11_quantization.md).

![Values each format can store from 0 to 16, and from 0 to 0.25](diagrams/10_number_line.svg)

In the top panel, the floats have many marks near zero and few near 16. The integers are evenly spaced. INT8 lands closer to 5.3 than either FP8 format does. The lower panel shows the opposite case. At 0.05, E4M3 stores 0.0508 and INT8 stores 0, because 0.05 is less than half of its 0.126 step.

---

## 3. Range against precision

| Format | Bytes | Largest value | Smallest normal | Steps per power of two | Worst rounding error |
|---|---:|---:|---:|---:|---:|
| FP32 | 4 | 3.4 × 10³⁸ | 1.2 × 10⁻³⁸ | 8,388,608 | 0.000006% |
| FP16 | 2 | 65,504 | 6.1 × 10⁻⁵ | 1,024 | 0.05% |
| BF16 | 2 | 3.4 × 10³⁸ | 1.2 × 10⁻³⁸ | 128 | 0.4% |
| FP8 E5M2 | 1 | 57,344 | 6.1 × 10⁻⁵ | 4 | 12.5% |
| FP8 E4M3 | 1 | 448 | 0.0156 | 8 | 6.25% |
| INT8 | 1 | 127 × scale | none | evenly spaced | half a scale |
| INT4 | 0.5 | 7 × scale | none | evenly spaced | half a scale |

The error column is half a step divided by the lower power of two, for values in the normal range. The FP8 rows match Table 1 of the [FP8 formats paper](https://arxiv.org/abs/2209.05433) by NVIDIA, Arm and Intel.

**FP16 against BF16.** They use the same 2 bytes. FP16 has 8 times more steps, and BF16 reaches as far as FP32. Models are usually published in BF16. Every BF16 weight between 6.1 × 10⁻⁵ and 65,504 converts to FP16 without any rounding, because 7 mantissa bits fit inside 10. The problem is the activations computed while serving, which can exceed 65,504. vLLM currently [refuses FP16 for several model types](https://github.com/vllm-project/vllm/blob/main/vllm/config/model.py), including Gemma 2 and Gemma 3, and gives numerical instability as the reason.

**E4M3 against E5M2.** E4M3 rounds half as coarsely, and E5M2 reaches 128 times further. E4M3 gives up infinity and keeps a single NaN pattern so that it can reach 448 rather than 240. The paper recommends E4M3 for weights and activations, and E5M2 for gradients. Serving has no gradients, so FP8 in an inference engine normally means E4M3. In vLLM, `fp8` for the KV cache [is `fp8_e4m3`](https://github.com/vllm-project/vllm/blob/main/vllm/config/cache.py).

---

## 4. Overflow, lost small values and what a scale does

Real activations contain outliers. In one hidden state of LLaMA2-7B, the largest activation is 2,622 and the median is 0.2, according to [Table 1 of the massive activations paper](https://arxiv.org/abs/2402.17762). An 8-bit format has to hold both:

| Format | 2,622 is stored as | 0.2 is stored as |
|---|---:|---:|
| FP16 | 2,622 | 0.2000 |
| BF16 | 2,624 | 0.2002 |
| E5M2 | 2,560 | 0.1875 |
| E4M3, no scale | **448** | 0.203 |
| E4M3, scale 2,622/448 = 5.85 | 2,622 | 0.206 |
| INT8, scale 2,622/127 = 20.6 | 2,622 | **0** |

E4M3 without a scale loses 83% of the outlier. With a scale, both values survive, because dividing by 5.85 makes every value smaller, and the steps shrink with the values. INT8 with one scale keeps the outlier and stores everything below 10.3 as zero. In that hidden state, the top 1% starts at 1.1, so more than 99% of the values would be lost.

So FP8 can work with one simple scale where INT8 needs smaller groups or separate handling of outliers.

What happens above the maximum depends on the format and on the conversion:

```mermaid
flowchart TD
  A["Value after dividing<br/>by the scale"] --> B{"Larger than the<br/>format's maximum?"}
  B -->|"no"| C{"Less than half<br/>the smallest step?"}
  C -->|"yes: under 0.001 in E4M3"| Z["Stored as 0"]
  C -->|"no"| R["Rounded, at most<br/>6.25% error in E4M3's normal range"]
  B -->|"yes"| D{"Does the conversion<br/>saturate?"}
  D -->|"yes"| S["Clamped: 2,622<br/>becomes 448,<br/>wrong, but finite"]
  D -->|"no, FP16 or E5M2"| I["Infinity"]
  D -->|"no, E4M3"| N["NaN"]
  I -->|"infinity - infinity"| N
  N --> X["NaN spreads through<br/>every later layer of that chat"]
```

A clamped value lowers quality without any error message, so only an evaluation finds it. Infinity or NaN breaks the answer visibly. The [ONNX conversion tables](https://onnx.ai/onnx/technical/float8.html) list both behaviours for each FP8 type.

Overflow inside the multiplication is a separate matter. A dot product adds thousands of terms and would pass 448 quickly, so H100 Tensor Cores take FP8 inputs and [add in FP16 or FP32](https://developer.nvidia.com/blog/nvidia-hopper-architecture-in-depth/).

---

## 5. Which GPU can calculate in which format

Peak dense Tensor Core rates, without the sparsity factor of two that some product pages include:

| GPU | Architecture | FP16 | BF16 | FP8 | INT8 | INT4 |
|---|---|---:|---:|---:|---:|---:|
| [T4](https://www.nvidia.com/en-us/data-center/tesla-t4/) | Turing | 65 T | no | no | 130 T | 260 T |
| [A100](https://images.nvidia.com/aem-dam/en-zz/Solutions/data-center/nvidia-ampere-architecture-whitepaper.pdf) | Ampere | 312 T | 312 T | no | 624 T | 1,248 T |
| [L4](https://images.nvidia.com/aem-dam/Solutions/geforce/ada/nvidia-ada-gpu-architecture.pdf) | Ada | 121 T | 121 T | 242 T | 242 T | 484 T |
| [H100 SXM](https://www.nvidia.com/en-us/data-center/h100/) | Hopper | 989 T | 989 T | 1,979 T | 1,979 T | not listed |

T means 10¹² operations per second. Blackwell GPUs, which are not in this table, also [multiply 4-bit floats](https://developer.nvidia.com/blog/introducing-nvfp4-for-efficient-and-accurate-low-precision-inference/). NVIDIA's [TensorRT support matrix](https://docs.nvidia.com/deeplearning/tensorrt/latest/getting-started/support-matrix.html) confirms that a T4 has no BF16 or FP8 and that an A100 has no FP8.

You can still store a format the GPU cannot multiply. The SM converts it after the bytes arrive:

```mermaid
flowchart LR
  subgraph AM["A100: FP8 storage, BF16 maths"]
    a1[("VRAM<br/>8B weights, 8 GB")] -->|"8 GB per step"| a2["SM converts<br/>FP8 to BF16"] --> a3["BF16 Tensor Cores<br/>312 T"]
  end
  subgraph HO["H100: FP8 storage, FP8 maths"]
    h1[("VRAM<br/>8B weights, 8 GB")] -->|"8 GB per step"| h2["SM converts the<br/>activations to FP8"] --> h3["FP8 Tensor Cores<br/>1,979 T"]
  end
  AM ~~~ HO
```

Both paths read half the weight bytes. Only the H100 path also doubles the arithmetic rate. The [vLLM FP8 documentation](https://docs.vllm.ai/en/latest/features/quantization/llm_compressor/fp8.html) describes the same split. FP8 calculation needs Ada, Hopper or Blackwell. Older GPUs from Turing onwards run FP8 checkpoints with FP8 weights and 16-bit activations.

[Which limit applies](00_foundations.md#6-compute-bound-or-memory-bound) decides whether that matters:

- **Decode is memory-bound**, so it gains from fewer bytes on any GPU.
- **Prefill is compute-bound**, so it gains from FP8 only where the Tensor Cores support it. At peak rate, our 2,000-token prefill goes from 32 ms to 16 ms on an H100.

Be careful with BF16 on a T4. PyTorch's `torch.cuda.is_bf16_supported()` [counts emulation as support by default](https://github.com/pytorch/pytorch/blob/main/torch/cuda/__init__.py), so it can return true on a GPU without BF16 hardware. Pass `including_emulation=False` to ask about hardware. vLLM does not list BF16 as [a supported type below compute capability 8.0](https://github.com/vllm-project/vllm/blob/main/vllm/platforms/cuda.py).

---

## 6. Which tensors tolerate which format

This is a first view. [Quantization](11_quantization.md) covers choosing and testing a scheme.

```mermaid
flowchart TB
  W[("Weights<br/>FP8, INT8 or INT4")] --> M["Matrix multiply<br/>sums in FP16 or FP32"]
  A["Input activations<br/>BF16, or FP8 with a scale"] --> M
  M --> K[("KV cache<br/>BF16, or FP8 with a scale")]
  K --> T["Attention<br/>scores and softmax"]
  M --> R["Residual stream<br/>and layer norms: BF16"]
  T --> R
  R -->|"next layer"| A
  R --> L["Output matrix<br/>often left in BF16"]
```

The cylinders are the tensors that stay in VRAM and are read on every step, so they are the ones worth shrinking. vLLM's [FP8 recipe](https://docs.vllm.ai/en/latest/features/quantization/llm_compressor/fp8.html) leaves the output matrix unquantized.

| Tensor | Known before serving? | What makes it hard | Reasonable start |
|---|---|---|---|
| Weights | yes, so scales can be computed offline with care | a few outliers per matrix | FP8, INT8, then INT4 |
| Activations | no, they depend on the prompt | extreme outliers, scales estimated or computed per step | BF16, or FP8 where hardware has it |
| KV cache | no, and each entry is reread until the chat ends | an error made once affects every later token | BF16, then FP8 with calibrated scales |
| Residual stream | no | carries the largest outliers and passes through every layer | BF16 |

Published results support the order. The [FP8 paper](https://arxiv.org/abs/2209.05433) quantized the inputs of every matrix multiplication in a 6.7B GPT-3 model. Perplexity, where lower is better, went from 8.51 to 8.41 with E4M3 and to 10.29 with INT8. In a 1.3B model with a baseline of 10.19, adding the residual connections to FP8 without per-tensor scales raised it to 12.59. With scales it was 10.44.

vLLM's KV cache option uses [a scale of 1.0 unless you calibrate](https://docs.vllm.ai/en/latest/features/quantization/quantized_kvcache.html), and its documentation recommends calibration. With a scale of 1.0, any key or value element above 448 cannot be stored correctly, and anything under about 0.001 becomes 0.

---

## 7. What halving the bytes buys

The benefit of 8 bits depends on how large the tensor was. We compare three models with 2,250-token chats:

| Model | Weights | KV per token | Cached tokens that equal the weights |
|---|---:|---:|---:|
| [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B/blob/main/config.json) | 1.19 GB | 112 KiB | 10,400, about 5 chats |
| Llama 3.1 8B | 16 GB | 128 KiB | 122,000, about 54 chats |
| Llama 3.1 70B | 141 GB | 320 KiB | 430,000, about 191 chats |

From 0.6B to 70B the weights grow 118 times, and KV per token grows less than 3 times. Parameters per layer grow with the square of the hidden size. KV per layer depends only on KV heads and head size, which are the same in all three. The 0.6B file is 1.50 GB because it stores the shared embedding table twice.

![Bytes per decode step for three models, and what 8 bits removes from each part](diagrams/10_halving.svg)

Look for the wider outlined area in each row. It is in the KV cache for 0.6B and 8B, and in the weights for 70B. That decides speed at 128 chats. Capacity can have a different answer:

| Setup | Chats, 16-bit | Chats, FP8 weights | Chats, FP8 KV | Step, 16-bit | Step, FP8 weights | Step, FP8 KV |
|---|---:|---:|---:|---:|---:|---:|
| 0.6B, 1 × H100 | 258 | 261 | **517** | 10.2 ms | 10.0 ms | **5.3 ms** |
| 8B, 1 × H100 | 176 | 203 | **352** | 16.0 ms | 13.7 ms | **10.4 ms** |
| 70B, 4 × H100 | 177 | 273 | **355** | 17.6 ms | **12.3 ms** | 14.0 ms |
| 70B, 2 × H100 | 0 | **88** | 0 | does not fit | | |

"Chats" is how many fit, and "step" is one decode step with 128 of them. The 16-bit pools are 66.8, 52, 131 and 0 GB. As in Foundations, each GPU has 72 GB usable and 4 GB set aside for activations and overhead, and the 70B times leave out traffic between GPUs. Two rules follow:

- **Capacity.** FP8 KV doubles the chats that fit. FP8 weights add half the weight bytes to the pool. The weights win only when half of them is more than the current pool.
- **Speed.** FP8 weights save more time per step while the cached tokens read per step are fewer than the last column of the first table. Beyond that, FP8 KV saves more.

```mermaid
flowchart TD
  A["Both at 16 bits,<br/>one goes to 8"] --> B{"Do the weights fit with<br/>room left for a KV pool?"}
  B -->|"no: 70B on 2 × H100"| W["Weights first"]
  B -->|"yes"| C{"What is short?"}
  C -->|"requests queue,<br/>pool is full"| D{"Half the weights<br/>larger than the pool?"}
  D -->|"yes"| W
  D -->|"no: 8 vs 52 GB"| K["KV cache first"]
  C -->|"steps are slow"| E{"Cached tokens in the batch<br/>above weights ÷ KV per token?"}
  E -->|"no: 8B, 32 chats"| W
  E -->|"yes: 8B, 128 chats"| K
```

If neither is short, change nothing, because fewer bits add error.

---

## 8. Using these numbers

### The store assistant is full at 404 chats. Weights or KV?

Every chat shares a 1,536-token prefix and holds 61 blocks of its own, so 404 fit in 24,795 blocks. In FP8 a block takes 1 MiB, and the pool holds 49,591 of them. After 96 for the prefix, (49,591 - 96) / 61 = **811 chats** fit. FP8 weights add 8 GB instead, about 15% more blocks, for 467 chats. [Quantization](11_quantization.md#11-using-these-numbers) shows what each choice does to the step time, and why you may prefer shorter gaps to more chats.

### A T4 has to serve a model published in BF16. What do you do?

Convert to FP16. The size is unchanged and nearly all weights convert exactly. The risk is range, since an activation above 65,504 becomes infinity. Check the engine's list of model types that refuse FP16, then test long prompts and look for NaN or empty answers. If the model fails, use FP32 at twice the bytes, or a newer GPU such as an L4.

### Will an FP8 checkpoint make an A100 faster?

Decode, yes. The weight read halves, so one chat on the 8B model reads 8 GB of weights per step rather than 16. With many chats the gain is smaller. At 128 chats the BF16 multiplies take 6.6 ms at peak on an A100, so cutting the weight read from 7.8 to 3.9 ms saves only about 1.3 ms. Prefill will not speed up, because the A100 converts to BF16 and calculates at 312 T as before. The conversion also adds work.

### Is INT8 less accurate than FP8 because it has no exponent?

Not for every value. With a largest value of 16, INT8 has a step of 0.126 everywhere. E4M3 has a step of 1 above 8, 0.5 above 4 and 0.25 above 2. INT8 is more precise above about one eighth of the maximum. E4M3 is more precise below about one sixteenth, and most values in a tensor with outliers are there. Look at the tensor's distribution before you choose.

---

## 9. An encoder and decoder

This converts a value to bits and back. It clamps on overflow and rounds to the nearest step.

```python
from math import frexp

FORMATS = {                      # exponent bits, mantissa bits, largest value
    "FP32": (8, 23, (2 - 2**-23) * 2.0**127),
    "FP16": (5, 10, 65504.0),
    "BF16": (8, 7, (2 - 2**-7) * 2.0**127),
    "FP8 E4M3": (4, 3, 448.0),
    "FP8 E5M2": (5, 2, 57344.0)}

def encode(x, fmt):
    E, M, top = FORMATS[fmt]
    bias = 2 ** (E - 1) - 1
    a, low = abs(x), 1 - bias                    # low: smallest normal power
    e = max(frexp(a)[1] - 1, low) if a else low  # power of two at or below a
    n = round(a / 2.0 ** (e - M))                # count steps, ties to even
    a = min(n * 2.0 ** (e - M), top)             # saturate on overflow
    if a < 2.0 ** low:                           # subnormal: exponent field 0
        field, mant = 0, a / 2.0 ** (low - M)
    else:
        e = frexp(a)[1] - 1
        field, mant = e + bias, (a / 2.0 ** e - 1) * 2 ** M
    return f"{int(x < 0)} {field:0{E}b} {int(mant):0{M}b}"

def decode(bits, fmt):
    E, M, _ = FORMATS[fmt]
    s, e, m = (int(b, 2) for b in bits.split())
    bias = 2 ** (E - 1) - 1
    value = (m / 2**M + (e > 0)) * 2.0 ** (max(e, 1) - bias)
    return -value if s else value

def integer(x, bits, largest):                   # one shared scale
    top = 2 ** (bits - 1) - 1
    scale = largest / top
    return max(-top, min(top, round(x / scale))) * scale

for x in (0.05, 5.3, 2622.0):
    for f in FORMATS:
        b = encode(x, f)
        print(f"{x:6} {f:9} {b:34} {decode(b, f):.7g}")
    print(f"{x:6} INT8 {integer(x, 8, 16):.4g}  INT4 {integer(x, 4, 16):.4g}")
```

| Input | FP16 | BF16 | E4M3 | E5M2 | INT8 | INT4 |
|---:|---:|---:|---:|---:|---:|---:|
| 0.05 | 0.04999 | 0.05005 | 0.05078 | 0.04688 | 0 | 0 |
| 5.3 | 5.3008 | 5.3125 | 5.5 | 5 | 5.291 | 4.571 |
| 2,622 | 2,622 | 2,624 | 448 | 2,560 | 16 | 16 |

The integer columns use a scale for a largest value of 16. In the last row the input is outside that range, so both clamp to 16. An outlier that calibration never saw is clamped the same way.

### Numbers to remember

| Quantity | Value |
|---|---|
| Steps between powers of two | FP16 1,024, BF16 128, E4M3 8, E5M2 4 |
| Largest value | FP16 65,504, E5M2 57,344, E4M3 448 |
| Worst rounding error in E4M3 | 6.25% |
| First GPU generation in our table with BF16 / with FP8 | Ampere / Ada and Hopper |
| Llama 3.1 8B: weights equal the KV cache at | 122,000 tokens, 54 chats |
| Store assistant with FP8 KV | 404 to 811 chats |

### Where this connects

| Document | What it adds |
|---|---|
| [Foundations](00_foundations.md) | the step time and memory budget used here |
| [A transformer by hand](08_transformer_by_hand.md) | where weights, activations, keys and values come from |
| [vLLM performance](07_vllm_performance.md) | how the pool is sized at startup and how to cap the running chats |
| [Quantization](11_quantization.md) | groups of scales, INT4 methods, and how to test quality |

**Next:** [Quantization](11_quantization.md) applies these formats to a whole model.
