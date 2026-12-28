# A transformer by hand: from five words to the next token

A model with 216 numbers can read "my order has still not" and give "arrived" a probability of 0.965. Llama 3.1 8B does the same kind of arithmetic with 8.03 billion numbers. In both models, a new token needs only the key and the value of each earlier token in each layer.

Our view:

- **A transformer block is mostly matrix multiplication.** The rest is a mask, a softmax, a normalization and an activation function.
- **Attention moves information between tokens.** Every other step works on one token at a time.
- **The FFN holds most of the parameters in a large model**, about 70% of Llama 3.1 8B.
- **The K and V rows are the only ones worth keeping between steps.** They are the KV cache.

We calculated every number here. The program in [section 12](#12-the-programs) prints the values in the small model, and you can check most of them on paper.

---

## 1. The model we will run

Our example is a store assistant, a support chat for an online shop. A customer writes about a late order, and the model continues the sentence:

> my order has still not ...

If the sentence is about a refund, the right continuation is "cleared" instead of "arrived". The model must therefore look back three words to find out which noun it is talking about. That is the job of attention.

The model follows the design of [GPT-2](https://cdn.openai.com/better-language-models/language_models_are_unsupervised_multitask_learners.pdf) and its [published code](https://github.com/openai/gpt-2/blob/master/src/model.py), with every size reduced:

| Size | This model | GPT-2 small | Llama 3.1 8B |
|---|---:|---:|---:|
| Vocabulary | 10 | 50,257 | 128,256 |
| Model width (numbers per token) | 4 | 768 | 4,096 |
| Layers (blocks in series) | 1 | 12 | 32 |
| Query heads | 2 | 12 | 32 |
| Head size | 2 | 64 | 128 |
| FFN width | 8 | 3,072 | 14,336 |
| Longest input, in tokens | 6 | 1,024 | 131,072 |

We fitted the weights to 18 short sentences about orders and refunds, added a training term that makes head 1 put its weight on the noun, and rounded every weight to one decimal. The model knows nothing else.

This is the whole path, with the shape of the data at each step. A shape of 5 × 4 means five rows, one per token, with four numbers each.

```mermaid
flowchart TB
  A["5 words<br/>my order has still not"] --> B["5 token IDs<br/>0 2 4 5 6"]
  B --> C["5 × 4<br/>embedding rows + position rows"]
  C --> D["5 × 4<br/>layer norm"]
  D --> Q["Q: 5 × 4<br/>two heads of 5 × 2"]
  D --> K["K: 5 × 4<br/>two heads of 5 × 2"]
  D --> V["V: 5 × 4<br/>two heads of 5 × 2"]
  Q --> S["Weights: 5 × 5 per head<br/>Q · K, scale, mask, softmax"]
  K --> S
  S --> H["Context vectors: 5 × 4<br/>two heads side by side, then mixed"]
  V --> H
  H --> F["FFN<br/>5 × 4 to 5 × 8 to 5 × 4"]
  F --> L["Last row only: 1 × 4<br/>layer norm"]
  L --> Z["1 × 10 logits<br/>softmax: arrived 0.965"]
```

Look for the number 5. It is the number of tokens, and it never appears in the shape of a trained matrix. That is why the same weights work for a prompt of 5 tokens or 2,000. Only the attention weights have two fives, so their size grows with the square of the prompt length.

---

## 2. Words become rows of numbers

### Tokens

A **tokenizer** cuts text into pieces from a fixed list, the **vocabulary**, and replaces each piece with its position in the list, the **token ID**. Our vocabulary has ten whole words:

| ID | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| Word | my | the | order | refund | has | still | not | arrived | cleared | yet |

"my order has still not" becomes `0 2 4 5 6`.

A list of all words would be too long and would still miss new ones. Real tokenizers use [byte pair encoding](https://arxiv.org/abs/1508.07909). It starts from single characters or bytes and repeatedly merges the pair that is most frequent in a training text. Frequent words end up as one token and rare words as several. GPT-2's published merge list gives these splits:

| Text in a store chat | Tokens | Count |
|---|---|---:|
| ` order`, ` refund`, ` arrived` | the whole word | 1 each |
| ` backordered` | ` back`, `ordered` | 2 |
| ` 48213` (an order number) | ` 48`, `213` | 2 |
| ` undelivered` | ` und`, `el`, `ivered` | 3 |

Product codes and order numbers cost more tokens than ordinary words. Count tokens with the model's own tokenizer when you size prompts.

### Embeddings

An ID says nothing about meaning. ID 2 is not "closer" to ID 3 than to ID 9. So the ID selects a row in a trained table, the **embedding matrix**, with one row per vocabulary entry. Ours is 10 × 4. This step is a lookup, not a multiplication.

### Positions

"The dog bit the man" and "the man bit the dog" contain the same tokens. Attention treats its input as a set, apart from the mask, so the order has to be written into the numbers. GPT-2 uses a second trained table with one row per position and adds it to the embedding:

| Token | Embedding row | + position row | = x |
|---|---|---|---|
| my | (1.0, -0.4, -1.2, 1.2) | (0.2, 1.5, -0.6, 0.5) | (1.2, 1.1, -1.8, 1.7) |
| order | (1.4, -0.5, -0.5, -1.5) | (-0.4, 0.6, 0.0, 0.1) | (1.0, 0.1, -0.5, -1.4) |
| has | (0.4, 1.5, -1.5, -1.5) | (-1.1, 0.0, -0.2, -0.4) | (-0.7, 1.5, -1.7, -1.9) |
| still | (0.2, -1.3, 0.3, -0.3) | (-1.0, 0.1, 0.3, -0.1) | (-0.8, -1.2, 0.6, -0.4) |
| not | (0.6, -1.2, 1.5, -1.4) | (-1.1, 0.0, 0.3, -0.2) | (-0.5, -1.2, 1.8, -1.6) |

A trained position table has a hard limit. Ours has six rows, so a seventh token has no position row and the model cannot accept it. The original transformer used [fixed sine and cosine values](https://arxiv.org/abs/1706.03762) instead of a trained table. Llama uses neither, as section 9 shows.

---

## 3. Queries, keys and values

We want a new vector for each token that includes information from the tokens before it. A plain average of the earlier rows would do that, but it would give "my" the same weight as "order". Attention computes the weights from the content.

Each row is first normalized (section 7 explains how), then multiplied by three trained 4 × 4 matrices:

- **Query, $`Q = h\,W_Q`$.** It is used to score the other tokens.
- **Key, $`K = h\,W_K`$.** It is what the queries are scored against.
- **Value, $`V = h\,W_V`$.** It is what a token contributes once the weights are known.

Here $`h`$ is the normalized input. The first two columns of each result belong to head 1 and the last two to head 2:

| Token | Q | K | V |
|---|---|---|---|
| my | (0.23, 1.18, 0.27, 0.78) | (-0.91, 0.60, -0.75, 0.63) | (1.96, -2.40, 0.10, -1.74) |
| order | (-1.20, -0.69, -2.20, 1.20) | (-1.41, -1.85, 0.58, -1.61) | (-0.27, 1.17, 1.92, 2.54) |
| has | (1.20, -0.24, 0.03, -0.43) | (0.10, -0.47, -2.09, 0.10) | (0.06, 1.54, 1.84, -0.77) |
| still | (-0.57, -0.58, 0.13, -0.49) | (0.77, 0.10, 1.44, -0.24) | (-1.32, 0.70, -1.26, 1.18) |
| not | (-0.77, -1.22, -0.81, -0.33) | (0.47, -0.92, 1.27, -1.01) | (-1.90, 2.19, 0.00, 2.41) |

You can check one entry. The normalized row for "not" is (-0.09, -0.63, 1.65, -0.93), and the first column of $`W_Q`$ is (-0.9, 0.8, -0.1, 0.2):

```math
(-0.09)(-0.9)+(-0.63)(0.8)+(1.65)(-0.1)+(-0.93)(0.2)=-0.77
```

Each row of Q, K and V depends only on its own row of the input. Nothing has moved between tokens yet.

---

## 4. The attention matrix

Attention is one formula:

```math
\text{context}=\mathrm{softmax}\left(\frac{QK^{\top}}{\sqrt{d_{head}}}+\text{mask}\right)V
```

Head 1 works through it in three products:

![Head 1 as three matrix products](diagrams/08_one_head.svg)

Follow the orange row for "not".

**Score.** Its query is multiplied with every key. A dot product is large when two vectors point the same way and are long. With the key of "order" it is:

```math
\frac{(-0.77)(-1.41)+(-1.22)(-1.85)}{\sqrt{2}}=2.36
```

**Mask.** A token may use only itself and the tokens before it. The scores to the right of the diagonal are replaced with minus infinity. This is the **causal mask**.

**Softmax.** It turns the remaining scores into positive weights that sum to 1, by taking $`e^{s}`$ of each score and dividing by the total. A masked score becomes $`e^{-\infty}=0`$. For the row "not":

| | my | order | has | still | not | Sum |
|---|---:|---:|---:|---:|---:|---:|
| Score $`s`$ | -0.02 | 2.36 | 0.35 | -0.51 | 0.54 | |
| $`e^{s}`$ | 0.98 | 10.6 | 1.42 | 0.60 | 1.72 | 15.3 |
| Weight | 0.06 | 0.69 | 0.09 | 0.04 | 0.11 | 1 |

**Weighted sum.** The weights multiply the value rows, which gives the **context vector** of "not" in head 1: (-0.32, 1.07). It is 69% the value of "order".

### Why the mask matters for serving

During training, the mask lets the model learn from every position at once. Row 2 must predict "has" without seeing that "has" comes next.

At serving time it has another effect. Our prediction comes from the last row, which has no later tokens to hide, so in this one-layer model removing the mask would not change the first answer. But the mask guarantees that the rows for "my" to "not" stay the same when a sixth token arrives. Without it, old rows would change at every step, and so would the K and V that the next layer computes from them. There would be nothing to cache. [Foundations](00_foundations.md#3-attention-and-why-the-kv-cache-works) builds on this property.

---

## 5. Why divide by the square root of the head size

Suppose each element of a query and a key is random with mean 0 and variance 1. A product of two such elements also has variance 1, and a dot product adds up $`d`$ of them. Variances of independent terms add:

```math
\mathrm{Var}(q\cdot k)=d\qquad\Rightarrow\qquad\text{standard deviation}=\sqrt{d}
```

So longer heads produce larger scores, even when nothing else has changed. Softmax depends on the differences between scores, and large differences give almost all the weight to one token. Take two keys, one scoring a standard deviation above the mean and the other a standard deviation below:

| Head size d | Gap without scaling, 2√d | Weight of the lower key | Gap after dividing by √d | Weight of the lower key |
|---:|---:|---:|---:|---:|
| 2 (this model) | 2.8 | 0.056 | 2 | 0.12 |
| 64 (GPT-2 small) | 16 | 0.0000001 | 2 | 0.12 |
| 128 (Llama 3.1 8B) | 22.6 | 0.00000000015 | 2 | 0.12 |

The problem is training. With two keys, the gradient through softmax is proportional to $`w(1-w)`$. At a weight of 0.12 that is about 0.1. At $`1.5\times10^{-10}`$ it is effectively zero, so the model could not learn to look at the other token. Dividing by $`\sqrt{d}`$ keeps the variance at 1 for any head size.

The divisor is the head size, not the model width. For Llama 3.1 8B it is $`\sqrt{128}`$, not $`\sqrt{4096}`$.

---

## 6. Two heads and the mixing matrix

One head produces one set of weights per token. Here "not" needs two. Head 1 finds the noun. Head 2 puts its largest weight, 0.48, on "has":

![Attention weights of both heads](diagrams/08_attention.svg)

Compare the two bottom rows. The heads read the same five tokens at the same time and choose differently, because each has its own columns of $`W_Q`$, $`W_K`$ and $`W_V`$.

Each head returns two numbers per token. They are placed side by side to restore the width of 4, and a trained 4 × 4 **mixing matrix** $`W_O`$, also called the output projection, combines them. Without it, numbers 1 and 2 of the attention output would carry only what head 1 found.

```mermaid
flowchart LR
  X["Row for not<br/>4 numbers"] --> A["Head 1<br/>0.69 on order<br/>-0.32, 1.07"]
  X --> B["Head 2<br/>0.48 on has<br/>1.12, -0.02"]
  A --> C["Side by side<br/>-0.32, 1.07<br/>1.12, -0.02"]
  B --> C
  C --> D["× W_O (4 × 4)<br/>-0.86, 0.70<br/>0.34, 2.69"]
```

The last box holds four numbers, and each is a mix of both heads.

The head size is usually the model width divided by the number of query heads: 4 / 2 = 2 here and 4,096 / 32 = 128 in Llama 3.1 8B. So splitting the same width into more heads does not add parameters. Heads run in parallel inside a layer. Layers run in series, and each reads the output of the one before.

---

## 7. FFN, residuals and layer norm

Attention has collected information from other tokens. The rest of the block processes each row separately.

```mermaid
flowchart TB
  X["x for the token not<br/>-0.50, -1.20, 1.80, -1.60"] --> N1["Layer norm<br/>-0.09, -0.63, 1.65, -0.93"]
  N1 --> AT["Attention, 2 heads + mixing<br/>-0.86, 0.70, 0.34, 2.69"]
  X -->|"residual: x is kept"| P1(("+"))
  AT --> P1
  P1 --> Y["-1.36, -0.50, 2.14, 1.09"]
  Y --> N2["Layer norm"]
  N2 --> UP["Expand to 8, then GELU"]
  UP --> DN["Back to 4<br/>0.10, 2.23, -0.57, -1.82"]
  Y -->|"residual"| P2(("+"))
  DN --> P2
  P2 --> Z["-1.25, 1.73, 1.58, -0.73<br/>to the next block, or to the output"]
```

Follow the two arrows that go around a step. Attention and the FFN only add to the row. They never replace it.

**FFN.** The feed-forward network, also called the MLP, multiplies the row by a 4 × 8 matrix, applies an activation function and multiplies by an 8 × 4 matrix. The activation function is [GELU](https://arxiv.org/abs/1606.08415), a smooth curve that passes large positive numbers almost unchanged and pushes negative ones to about zero. For "not" the first of the eight numbers is 2.44 and stays 2.42, and the sixth is -1.82 and becomes -0.06. Without this step, the two matrices would be equivalent to a single 4 × 4 matrix. GPT-2 expands by a factor of 4, and we use 2 to save space. In a [mixture of experts](12_mixture_of_experts.md), this is the part that is replaced by many smaller networks.

**Residual connections.** Adding the input back gives the training signal a direct path to the early layers, which made [very deep networks](https://arxiv.org/abs/1512.03385) trainable. It also means that the row for "not" still contains its own embedding after attention has added information from "order".

**Layer norm.** For each row separately, [layer norm](https://arxiv.org/abs/1607.06450) subtracts the mean and divides by the standard deviation:

```math
\text{norm}(x)=\gamma\,\frac{x-\mu}{\sqrt{\sigma^2+\epsilon}}+\beta
```

For "not" the mean is -0.375 and the standard deviation is 1.32, so -0.50 becomes -0.09. The gain $`\gamma`$ and shift $`\beta`$ are trained, with one pair per column. We left ours at 1 and 0. The constant $`\epsilon=10^{-5}`$ prevents a division by zero. Because the statistics come from a single row, the result does not depend on which other chats are in the batch.

GPT-2 and Llama normalize before attention and before the FFN (**pre-norm**). The original transformer did it after each addition. [Xiong et al.](https://arxiv.org/abs/2002.04745) show that pre-norm trains stably without the slow learning-rate warm-up that the original order needs.

---

## 8. From the last row to the next token

The output of the block has five rows, one prediction for each position. Only the last one matters, because it predicts what follows "not". It is normalized once more to (-1.19, 1.04, 0.93, -0.79) and multiplied with every embedding row. The results are the **logits**, one score per vocabulary entry:

| my | the | order | refund | has | still | not | arrived | cleared | yet |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| -3.68 | -2.92 | -1.46 | -2.27 | 0.88 | -1.08 | 0.54 | **5.54** | 0.85 | 0.64 |

The embedding of "arrived" is (-1.4, 1.4, 1.4, -1.4), so its logit is:

```math
1.4\times(1.19+1.04+0.93+0.79)=5.53
```

The program prints 5.54 because it does not round in between. Softmax turns the logits into probabilities: $`e^{5.54}`$ is 254.7, all ten exponentials add up to about 263.8, and 254.7 / 263.8 = **0.965**.

Here the output matrix is the embedding matrix with rows and columns swapped. The two are **tied**, so they are stored and counted once. GPT-2 does the same.

The engine now picks a token. Taking the largest probability is greedy decoding. [Serving with vLLM](04_serving_with_vllm.md) covers temperature, top-k and top-p.

### What each part contributes

We can switch off one part at a time and look at the most likely next word:

| Switched off | "my order has still not ..." | "my refund has still not ..." |
|---|---|---|
| Nothing | arrived 0.965 | cleared 0.973 |
| Position rows | **cleared 0.914** | cleared 0.749 |
| Head 1 | **cleared 0.972** | cleared 0.974 |
| Head 2 | **cleared 0.480** | cleared 0.971 |
| FFN | **yet 0.945** | **yet 0.628** |

The bold entries are wrong. Without head 1 the model says "cleared" with high confidence for both sentences, because head 1 was its main way to see the noun. A high probability says that the model prefers one token strongly. It does not say that the model has the information it needs.

---

## 9. Counting parameters: 216 to 8.03 billion

A **parameter** is one trained number. With vocabulary $`V`$, width $`d`$, $`L`$ layers, FFN width $`f`$ and context limit $`C`$, a GPT-2 style model without biases has:

```math
\underbrace{Vd}_{\text{embedding}}+\underbrace{Cd}_{\text{positions}}+L\,(\underbrace{4d^2}_{Q,K,V,O}+\underbrace{2df}_{\text{FFN}}+\underbrace{4d}_{\text{2 norms}})+\underbrace{2d}_{\text{final norm}}
```

For our model that is 40 + 24 + (64 + 64 + 16) + 8 = **216**. GPT-2 also adds a trained constant, a bias, to the output of each matrix in the block. With those 82,944 biases, the same count gives 124,439,808 for GPT-2 small, the model known as "124M".

Llama keeps this structure and changes six parts:

| Part | GPT-2 | Llama 3.1 8B | Effect on the count |
|---|---|---|---|
| Positions | trained table | **RoPE**: rotates each query and key by an angle set by its position | no parameters |
| Normalization | layer norm | **RMSNorm**: divides by the root mean square, no mean and no shift | $`d`$ per norm instead of $`2d`$ |
| FFN | 2 matrices, GELU | **SwiGLU**: 3 matrices, two expansions multiplied element by element | $`3df`$ instead of $`2df`$ |
| KV heads | one per query head | **GQA**: 8 KV heads for 32 query heads | K and V are 4,096 × 1,024 |
| Biases | yes | none | 0 |
| Output matrix | tied to the embedding | separate | $`2Vd`$ instead of $`Vd`$ |

The sizes are in Table 3 of the [Llama 3 paper](https://arxiv.org/abs/2407.21783), and the structure is in Meta's [reference code](https://github.com/meta-llama/llama-models/blob/main/models/llama3/model.py). The exact vocabulary, 128,256, includes 256 special tokens.

| Llama 3.1 8B | Calculation | Parameters |
|---|---|---:|
| Embedding and output | 2 × 128,256 × 4,096 | 1,050,673,152 |
| Attention | 32 × (2 × 4,096² + 2 × 4,096 × 1,024) | 1,342,177,280 |
| FFN | 32 × 3 × 4,096 × 14,336 | 5,637,144,576 |
| Norms | (2 × 32 + 1) × 4,096 | 266,240 |
| **Total** | | **8,030,261,248** |

At 2 bytes each in [BF16](10_number_formats.md) that is 16.06 GB, the 16 GB we use across this series.

![Share of parameters by part in three models](diagrams/08_parameters.svg)

Look at the blue part. In our model attention and the FFN are equal, because the FFN expands by only 2. In Llama the FFN has 4.2 times as many parameters as attention. One Llama layer is 436 MB, several times the on-chip memory of an H100, and [Tiling](02_tiling.md) shows how the GPU multiplies it in pieces.

---

## 10. The second token, with and without the cache

The model picked "arrived". To get the next word, it must run on six tokens: "my order has still not arrived".

Pushing all six rows through the model again repeats old work for five of them. Their embeddings and positions are the same, and the mask hides the new token from them, so their Q, K, V and outputs are the same as before.

Which old results does the new row need? Go through the block for "arrived":

- Its query is new and is used once.
- Its scores need the **keys of all six tokens**.
- Its context vector needs the **values of all six tokens**.
- Mixing, FFN, norms and logits use only its own row.

So we keep the K and V tables from section 3 and add one row to each. **Those two tables are the KV cache.**

![Rows computed for the second token](diagrams/08_second_token.svg)

Compare the blue cells. Without the cache, the program computes six rows in every table. With it, the program computes one row and reads five green rows of K and V. Strictly, a one-layer model could skip the old rows after V, since only the last row is used at the end. In a deeper model every layer except the last needs them, because they are the input to the next layer's K and V.

| Work for the second token | Without cache | With cache |
|---|---:|---:|
| Rows through the block | 6 | 1 |
| Multiplications by weights, excluding norms | 6 × 128 + 40 = 808 | 128 + 40 = 168 |
| Unmasked scores, both heads | 2 × 21 = 42 | 2 × 6 = 12 |
| Numbers read from the cache | 0 | 5 × 8 = 40 |
| Next token | yet 0.975 | yet 0.975 |

The program checks that both ways give the same ten probabilities.

An engine names the two kinds of pass **prefill** (all prompt rows at once) and **decode** (one new row):

```mermaid
sequenceDiagram
  participant T as Text
  participant M as Weights (216 numbers)
  participant C as KV cache
  T->>M: Prefill: 5 tokens, 5 rows
  M->>C: append 5 rows of K and V = 40 numbers
  M->>T: arrived (0.965), from the last row
  T->>M: Decode: 1 token, "arrived"
  C->>M: read 5 rows of K and V = 40 numbers
  M->>C: append 1 row = 8 numbers
  M->>T: yet (0.975)
  Note over T,C: 7 tokens now. Only 6 position rows exist, so this chat ends.
```

Look at the arrows to and from the cache. Each token adds 8 numbers and is read again at every later step. The size per token is the same formula for every model:

```math
2\ (K, V)\times\text{layers}\times\text{KV heads}\times\text{head size}
```

| Model | Calculation | Numbers per token | At 2 bytes each |
|---|---|---:|---:|
| This model | 2 × 1 × 2 × 2 | 8 | 16 bytes |
| GPT-2 small | 2 × 12 × 12 × 64 | 18,432 | 36 KiB |
| Llama 3.1 8B | 2 × 32 × 8 × 128 | 65,536 | 128 KiB |

[Foundations](00_foundations.md#how-big-the-cache-gets) starts from that last line. [vLLM](01_vllm_architecture.md) stores these rows in fixed blocks of 16 tokens, and [SGLang](03_sglang_architecture.md) indexes them in a tree of prefixes.

---

## 11. Using these numbers

### Can a chat reuse the K and V rows of "order" from another chat?

Only if everything before "order" is the same. The row depends on the position, which is added to the embedding here and applied to K by rotation in Llama. From the second layer on, it also depends on every earlier token, because attention has mixed them into the row. In our one-layer model, "my order" and "the order" give the same row for "order". With 32 layers they do not.

So an engine compares prompts from the first token and stops at the first difference. For the store assistant, the 1,536 tokens of shared policy text can be reused, but only if they come before the customer's name. [Serving with SGLang](05_serving_with_sglang.md) covers what breaks a prefix.

### How large is the attention matrix for a real prompt?

A 2,000-token prompt has 2,000 × 2,000 scores per head. With 32 heads at 2 bytes that is **256 MB per layer**, more than all the other temporary data in that layer. In decode it is one row per head: 2,250 × 32 × 2 bytes = 144 KB. This is why engines use attention programs that compute the scores in pieces and never write the whole matrix to memory. [SGLang performance](09_sglang_performance.md) shows which of these programs each engine chooses.

The arithmetic grows too. Each token costs about 0.52 million FLOPs in Llama 3.1 8B for every earlier token it reads, and in a prompt the average token has half the prompt before it. At 2,000 tokens this adds 3% to the 16 GFLOP per token. At 32,000 it adds about half. [Foundations](00_foundations.md#6-compute-bound-or-memory-bound) says what this does to prefill time.

### Does doubling the number of heads double the cache?

Not if the width stays the same. With 64 query heads of size 64 and 16 KV heads, Llama's K and V would still be 1,024 numbers wide. What changes the cache is the ratio of KV heads to query heads. If Llama 3.1 8B had one KV head for each of its 32 query heads, the cache would be 512 KiB per token, 4 times larger.

### Which weights does one decode step read?

All of them except most of the embedding table, where a token reads one row of 8 KB. That leaves 8,030,261,248 - 525,336,576 = 7.50 billion parameters, or **15.0 GB** in BF16. At 3.35 TB/s an H100 needs 4.5 ms for that, or 4.8 ms with the rounded 16 GB.

---

## 12. The programs

The first program holds the weights and the model. It prints the values used in sections 2 to 8, one line per token in the order of the sentence, then the second token and the results with parts switched off. It uses only the Python standard library.

```python
from math import exp, pi, sqrt, tanh
M = lambda text: [[float(x) for x in row.split()] for row in text.split(";")]
VOCAB = "my the order refund has still not arrived cleared yet".split()
E = M("1 -0.4 -1.2 1.2; 0.7 -0.5 -1 0.8; 1.4 -0.5 -0.5 -1.5; 1.4 -0.7 -0.8 -1.1; 0.4 1.5 -1.5 -1.5;"
      "0.2 -1.3 0.3 -0.3; 0.6 -1.2 1.5 -1.4; -1.4 1.4 1.4 -1.4; -1.5 1.5 -1.4 1.5; -1.5 -1.3 1.5 1.5")
P = M("0.2 1.5 -0.6 0.5; -0.4 0.6 0 0.1; -1.1 0 -0.2 -0.4;"
      "-1 0.1 0.3 -0.1; -1.1 0 0.3 -0.2; -0.7 0 0.4 0.2")
WQ = M("-0.9 -0.1 -1.1 0.9; 0.8 -0.1 0.3 -0.4; -0.1 -0.5 -0.1 -0.3; 0.2 0.5 0.6 0")
WK = M("-1 -0.7 0.9 -0.7; 0.2 0 -1 0.3; 0.3 -0.2 0.5 -0.2; 0 0.7 0.1 0.6")
WV = M("0.5 -0.5 0.4 1.1; 0.3 0.5 0.6 -0.8; -0.5 0.7 -0.2 0.6; 0.9 -1.4 -0.8 -1.1")
WO = M("0.3 -0.5 0.7 -0.3; -0.5 0.8 0.1 1.5; -0.2 -0.3 0.4 0.9; 0.2 -0.9 -0.9 1.1")
UP = M("-0.5 -0.6 0.1 0.6 -0.8 0.8 -1 -0.4; -0.3 -0.5 -0.1 -0.7 0.4 -0.4 0.2 1;"
      "1.4 -0.1 0.1 1 0.2 -1.1 -0.2 -0.7; -0.4 1.1 -0.1 -0.9 0.5 0.7 0.7 0.1")
DOWN = M("-0.4 1.2 -0.9 0.1; 0.7 0.1 0.1 -0.9; -0.1 0.3 -0.1 -0.1; 0 -0.3 -0.5 1;"
      "0.3 -0.2 0.5 -0.5; -0.6 0.9 0.2 -0.5; -0.2 -0.5 0.9 -0.4; 0.6 -0.8 -0.5 0.8")

def mul(a, b): b = list(zip(*b)); return [[sum(x * y for x, y in zip(r, c)) for c in b] for r in a]
def add(a, b): return [[x + y for x, y in zip(r, s)] for r, s in zip(a, b)]
def softmax(r): t = sum(map(exp, r)); return [exp(x) / t for x in r]
def gelu(x): return x / 2 * (1 + tanh(sqrt(2 / pi) * (x + 0.044715 * x ** 3)))
def norm(r):                                         # layer norm, gain 1 and shift 0
    m = sum(r) / len(r)
    return [(x - m) / sqrt(sum((y - m) ** 2 for y in r) / len(r) + 1e-5) for x in r]

def run(words, cache, off="", show=False):           # cache: a (K rows, V rows) pair per head
    def log(name, m):
        if show:
            for r in m: print(f"{name:14}", *(f"{round(x, 2) + 0:5.2f}" for x in r))
        return m
    past, out = len(cache[0][0]), [[] for _ in words]
    pos = [[0 if "positions" in off else a for a in r] for r in P[past:past + len(words)]]
    x = log("x", add([E[VOCAB.index(word)] for word in words], pos))
    h = log("norm(x)", [norm(r) for r in x])
    q, k, v = log("Q", mul(h, WQ)), log("K", mul(h, WK)), log("V", mul(h, WV))
    for n, (K, V) in enumerate(cache):               # head n owns columns 2n and 2n + 1
        part = lambda m: [r[2*n:2*n+2] for r in m]
        K += part(k)
        V += part(v)
        s = mul(part(q), zip(*K))                    # every query with every key
        s = log(f"scores {n+1}", [[a / sqrt(2) for a in r] for r in s])
        w = log(f"weights {n+1}", [softmax(r[:past+i+1]) for i, r in enumerate(s)])  # causal mask
        c = log(f"context {n+1}", mul(w, V))
        out = [a + ([0, 0] if f"head {n+1}" in off else b) for a, b in zip(out, c)]
    x = log("x + mixed", add(x, log("mixed", mul(out, WO))))
    up = log("FFN expanded", mul([norm(r) for r in x], UP))
    ffn = log("FFN output", mul([[gelu(a) for a in r] for r in up], DOWN))
    x = x if "FFN" in off else log("x + FFN", add(x, ffn))
    last = log("norm(last)", [norm(x[-1])])
    return softmax(log("logits", mul(last, zip(*E)))[0])

new = lambda: [([], []), ([], [])]
top = lambda p: f"{VOCAB[p.index(max(p))]} {max(p):.3f}"
text, kv = "my order has still not".split(), new()
print("next:", top(run(text, kv, show=True)))
a, b = run(["arrived"], kv), run(text + ["arrived"], new())
print("second token:", top(a), "| same as without cache:", a == b)
refund = "my refund has still not".split()
for off in ("nothing", "positions", "head 1", "head 2", "FFN"):
    print(f"off: {off:10}", top(run(text, new(), off)), top(run(refund, new(), off)))
```

Change the sentence, the weights or the `off` argument to test other cases. Keep to words in `VOCAB` and to six tokens.

The second program counts parameters and cache entries for the three models:

```python
def count(vocab, d, layers, ffn, q_heads, kv_heads, context=0, ffn_mats=2,
          norm=2, bias=0, tied=True):
    kv = d // q_heads * kv_heads                     # width of K, and of V
    parts = dict(
        embedding=vocab * d * (1 if tied else 2), positions=context * d,
        attention=layers * (2 * d * d + 2 * d * kv),  # Q and output, then K and V
        ffn=layers * ffn_mats * d * ffn,
        norms=(2 * layers + 1) * norm * d,           # two per block and a final one
        biases=bias * layers * (3 * d + 2 * kv + ffn))
    return f"{sum(parts.values()):,}", parts, "KV numbers per token:", 2 * layers * kv

print(*count(10, 4, 1, 8, 2, 2, context=6))
print(*count(50257, 768, 12, 3072, 12, 12, context=1024, bias=1))
print(*count(128256, 4096, 32, 14336, 32, 8, ffn_mats=3, norm=1, tied=False))
```

### Numbers to remember

| Quantity | Value |
|---|---|
| Shape of the attention weights | tokens × tokens, per head |
| Score divisor | √(head size), so √128 = 11.3 for Llama 3.1 8B |
| Parameters of Llama 3.1 8B | 8.03 billion: FFN 70%, attention 17%, embedding and output 13% |
| KV cache per token | 2 × layers × KV heads × head size = 65,536 numbers for Llama 3.1 8B |
| Rows computed per new token | all rows without the cache, 1 with it |

### Where this connects

| Document | What it adds |
|---|---|
| [Foundations](00_foundations.md) | what these matrices cost in bytes and milliseconds on an H100 |
| [vLLM architecture](01_vllm_architecture.md) | how an engine stores K and V rows for many chats |
| [Tiling](02_tiling.md) | how a GPU multiplies matrices that are larger than its on-chip memory |
| [SGLang architecture](03_sglang_architecture.md) | how K and V rows are shared between prompts with the same prefix |
| [Mixture of experts](12_mixture_of_experts.md) | what changes when many experts replace the FFN |

**Next:** [Foundations](00_foundations.md) puts a time and a cost on every step shown here.
