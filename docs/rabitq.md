# RaBitQ — Estimate distance from sign bits

**RaBitQ** stands for Randomized Bi-valued Quantization. In its original form, it stores one sign bit per dimension of a rotated vector, plus a few scalars. The bits give a rough direction. One of the scalars records how well that direction matches the original, so the scanner can correct the dot product. [Gao and Long, original RaBitQ paper](https://arxiv.org/html/2405.12497)

## 1. Separate length from direction

Take a database vector $x$ and query $q$, both in $\mathbb{R}^{D}$. In IVF, each list has a centroid $c\in\mathbb{R}^D$. For a candidate in that list, define the database and query residuals $r=x-c$ and $t=q-c$. Their lengths are $\alpha=\|r\|_2$ and $\beta=\|t\|_2$. Both sides subtract the same centroid, so $r-t=x-q$.

Choose one random orthogonal matrix $R\in\mathbb{R}^{D\times D}$ for the codebook and use it for both sides. Orthogonal means $R^{\mathsf T}R=I_D$, where $I_D$ is the identity matrix. This preserves lengths and dot products. When both lengths are positive, define the rotated unit directions

$$
u=\frac{Rr}{\alpha},\qquad v=\frac{Rt}{\beta}.
$$

The squared distance expands to

$$
\|x-q\|_2^2=\|r-t\|_2^2
=\alpha^2+\beta^2-2\alpha\beta\,u^{\mathsf T}v.
$$

The lengths can be computed before scoring the compressed candidate. The remaining question is how to estimate the cosine $u^{\mathsf T}v$. If either residual has zero length, use the other residual's squared length directly. A single reference center also works outside IVF. [RaBitQ paper, §3.1](https://arxiv.org/html/2405.12497#S3.SS1)

## 2. Encode the signs and record alignment

The one-bit code represents a unit vector $s\in\mathbb{R}^D$ whose $i$-th coordinate is $+1/\sqrt D$ or $-1/\sqrt D$. Choose the sign that matches $u_i$. These are the corners of a hypercube scaled so every corner has unit length.

Why is choosing the signs independently optimal? Since $s$ and $u$ are unit vectors, $\|s-u\|_2^2=2-2s^{\mathsf T}u$. The closest corner maximizes the dot product. The sum $s^{\mathsf T}u=\sum_{i=1}^{D}s_i u_i$ has one term per coordinate. Changing sign $i$ changes only term $i$. A matching sign gives $+|u_i|/\sqrt D$, the larger of the two choices. A zero coordinate can use either sign.

For $u=(0.8,-0.6)$, $(+,-)$ gives $(0.8+0.6)/\sqrt 2$. Choosing $(+,+)$ would give $(0.8-0.6)/\sqrt 2$. The first corner is closer. The encoder keeps the sign bits plus enough metadata to recover the length $\alpha$ and the alignment scalar $a$:

$$
a=s^{\mathsf T}u=\frac{\sum_{i=1}^{D}|u_i|}{\sqrt D}.
$$

A database code uses $D$ sign bits before metadata or padding. Implementations can fold $\alpha$ and $a$ into stored coefficients and also fold in centroid terms. [RaBitQ paper, §3.1–3.2](https://arxiv.org/html/2405.12497#S3)

```mermaid
flowchart LR
    X["Database vector x and list center c"] --> R["Residual r = x − c"]
    R --> L["Save length α"]
    R --> U["Rotate and normalize to u"]
    U --> S["Store one sign bit per coordinate"]
    U --> A["Compute alignment a"]
    S --> A
    L --> C["Code and correction metadata"]
    S --> C
    A --> C
```

## 3. Correct the dot product

Picture the code direction $s$ as two arrows. One goes along the true direction $u$ and has length $a$. The other is the sideways error $e=s-au$. It is perpendicular to $u$ because $u^{\mathsf T}e=u^{\mathsf T}s-a=0$.

$$
s=au+e.
$$

Take the dot product with query direction $v$, then divide by $a$. The estimated cosine is $\hat\gamma$:

$$
\hat\gamma=\frac{s^{\mathsf T}v}{a}
=u^{\mathsf T}v+\frac{e^{\mathsf T}v}{a}.
$$

The division restores the part along $u$. The sideways part remains as error. With $u=(0.8,-0.6)$ and $v=u$, the raw dot product is about $0.990$, and the corrected value is exactly $1$. With $v=(1,0)$, the corrected estimate is $1/1.4\approx0.714$, while the true dot product is $0.8$. This is an estimator, so individual estimates can even fall outside the range of a true cosine.

```mermaid
flowchart LR
    S["Code direction s"] --> A["Along u: a × u"]
    S --> E["Sideways error e"]
    A --> P["Dot with v and divide by a"]
    E --> P
    P --> T["True cosine + projected sideways error"]
```

Put the original lengths back in to estimate squared distance:

$$
\widehat d^{\,2}(q,x)=\alpha^2+\beta^2-2\alpha\beta\,\hat\gamma.
$$

This form also explains why GPU kernels can reuse a query dot product across lists. Since $\beta v=R(q-c)=Rq-Rc$, the last term can be computed from $s^{\mathsf T}Rq$ and $s^{\mathsf T}Rc$. Only the first dot product involves both the query and the code. The second depends on the candidate and its fixed centroid and can go into stored metadata. The query-to-centroid squared length $\beta^2$ is shared by candidates in a list. [RaBitQ paper, §3.2](https://arxiv.org/html/2405.12497#S3.SS2) · [GPU IVF-RaBitQ paper, §2.2](https://arxiv.org/html/2602.23999v2#S2.SS2)

### Why the random rotation matters

For a fixed data/query pair, draw $R$ uniformly from the orthogonal group, as in the paper's model. Around the true data direction, the sideways error has no preferred direction in the original coordinates. Conditional on the alignment $a$, rotating the perpendicular error within that subspace preserves its distribution. Its projected contribution has mean zero, so the corrected cosine is unbiased **over the draw of the rotation**. The index draws a rotation for the codebook and reuses it across queries.

The sideways arrow has length $\sqrt{1-a^2}$. Its projection onto a fixed direction in the $(D-1)$-dimensional perpendicular space is typically much smaller. The paper gives the following bound for the estimator before extra rounding or query quantization, for $D>1$:

$$
\Pr_R\!\left(
\left|\hat\gamma-u^{\mathsf T}v\right|>
\frac{\sqrt{1-a^2}}{a}\frac{\varepsilon}{\sqrt{D-1}}
\right)\leq 2e^{-c_0\varepsilon^2}.
$$

Here $\varepsilon>0$ sets the margin and $c_0>0$ is a constant. Better alignment narrows the margin. Multiplying a cosine-error margin by $2\alpha\beta$ converts it to a squared-distance margin. The original IVF design uses an optimistic lower estimate to skip candidates whose lower estimate already exceeds the current exact cutoff. This is a per-pair probability bound. Close scores, IVF routing, and any query rounding still affect top-$k$ recall. [RaBitQ paper, Theorem 3.2 and §4](https://arxiv.org/html/2405.12497#S3.SS2)

## 4. Compute the dot product on a GPU

cuVS exposes `QUANT4` and `LUT16` as ways to evaluate the sign-code contribution. **`QUANT4` uses four bits per query coordinate. `LUT16` uses FP16 table entries, with 16 entries per group of four code bits.** Neither mode changes the stored one-bit database code in the one-bit experiment.

Consider four query coordinates with integer values $(3,6,13,1)$ and candidate bits $(1,0,1,0)$, read left to right in coordinate order. If $b_i$ denotes the candidate bit and $y_i$ the integer query value, the signed sum is

$$
\sum_{i=1}^{4}(2b_i-1)y_i
=2\sum_{i=1}^{4}b_i y_i-\sum_{i=1}^{4}y_i
=2(3+13)-23=9.
$$

**Bit planes.** Split the query integers into four binary planes. Plane $j$ holds the bit of weight $2^j$ from each integer, for $j=0,1,2,3$. AND each plane with the candidate mask and count its one bits (popcount). Add the counts with their binary weights. The result is $\sum_i b_i y_i$.

| Weight | Query plane | AND with `1010` | Popcount |
| ---: | --- | --- | ---: |
| 1 | `1011` | `1010` | 2 |
| 2 | `1100` | `1000` | 1 |
| 4 | `0110` | `0010` | 1 |
| 8 | `0010` | `0010` | 1 |

The weighted count is $2+2+4+8=16$. In a real quantized query, write a dequantized coordinate as $\tilde w_i=\ell+\Delta y_i$, where $\ell$ is the shared offset and $\Delta$ is the step size. The full signed dot also includes the offset term $\ell\sum_i(2b_i-1)$. The normalization by $\sqrt D$ belongs to the unit code vector $s$.

**Lookup table.** For each four-coordinate group, precompute one value for each four-bit mask. In the GPU paper's unsigned form, entry `1010` holds $3+13=16$. The same signed conversion gives $9$. A table could also store signed contributions directly. Real LUT-mode entries use floating-point query values, so this integer example shows the shared algebra. The two modes can differ in rounding and give slightly different scores.

```mermaid
flowchart TD
    Q["Four query values: 3, 6, 13, 1"] --> B["QUANT4: make 4 bit planes"]
    Q --> T["LUT16: fill 16 mask entries"]
    M["Stored candidate mask: 1010"] --> A["AND and popcount each plane"]
    B --> A
    M --> L["Look up entry 1010"]
    T --> L
    A --> W["Weighted count: 2 + 2 + 4 + 8 = 16"]
    L --> S["Unsigned contribution: 16"]
    W --> C["Signed contribution: 2 × 16 − 23 = 9"]
    S --> C
```

At $D=128$, the lookup path builds $128/4=32$ groups and $32\times16=512$ FP16 entries, or 1 KiB per query before padding. This setup is reused across the candidates in the selected lists. Many candidates can make one lookup per group cheaper than evaluating four bit planes in the scan. The table takes more memory as dimension grows, which can limit shared-memory residency. [GPU IVF-RaBitQ paper, §3.4](https://arxiv.org/html/2602.23999v2#S3.SS4) · [cuVS IVF-RaBitQ API](https://docs.nvidia.com/cuvs/api-reference/cpp-api-neighbors-ivf-rabitq)

### More bits per database coordinate

The follow-up method uses a fixed grid with $2^B$ possible levels per coordinate for a $B$-bit code. The encoder searches for a scaled rounding that gives a grid vector aligned closely with the original direction. The grid has positive and negative halves, so the sign can still be kept as the first bit. GPU IVF-RaBitQ can scan that bit for every candidate and read extra bits for candidates that pass its first-stage check. Those extra bits improve the approximate distance. An exact rerank is a separate option that reads original vectors. [Extended RaBitQ paper](https://arxiv.org/html/2409.09913) · [GPU IVF-RaBitQ paper, §3.3](https://arxiv.org/html/2602.23999v2#S3.SS3)

## IVF-PQ vs. IVF-RaBitQ

Both indexes train IVF centroids, often store compressed residuals, and use `nprobe` to choose which lists to scan. A vector can be missed because its list was skipped, because its approximate score lost to another candidate, or because it failed to make a shortlist for refinement. [Original PQ paper](https://doi.org/10.1109/TPAMI.2010.57) · [GPU IVF-RaBitQ paper, §2–3](https://arxiv.org/html/2602.23999v2#S3)

| | IVF-PQ | IVF-RaBitQ |
| --- | --- | --- |
| Compression | Learn representative subvectors. Store one representative ID per block. | Rotate into a shared coordinate system. Store one sign per dimension in the original method, plus correction scalars. |
| Score | Add distance lookups for the chosen representatives. This is the distance to the PQ reconstruction. | Compute a code dot product and apply candidate-specific correction to estimate the original distance. |
| Code size | $Mb$ bits for $M$ blocks with $b$ bits per block. | $D$ sign bits in the original method. Multi-bit variants use $DB$ bits before metadata and padding. |
| Refinement | Can score shortlisted candidates against raw vectors. | Can refine from extra bits or score against raw vectors, depending on the design. |

At $D=768$, `PQ64x8` takes 64 code bytes per vector and one-bit RaBitQ takes 96 sign bytes before metadata. A code budget is only one part of total index size. Include IDs, centroids, padding, and any raw vectors kept for reranking when comparing memory.

### What the B300 runs show

In the saved SIFT1M run at batch 1,024 and 32 probes, pooled cuVS IVF-PQ reached 1.10M QPS at 56.18% recall@10. One-bit cuVS IVF-RaBitQ with `QUANT4` reached 511k QPS at 52.99%. A separate exploratory pass at the same batch with 1,024 lists and 32 probes compared `QUANT4` at 511k QPS and 52.77% with `LUT16` at 1.01M QPS and 52.78%. The different absolute recall figures come from different runs. These are workload-specific operating points with different recall, code budgets, or both. [Saved benchmark](https://github.com/shreyansh26/faiss-cuvs-benchmarks/blob/main/benchmark.csv) · [B300 exploratory pass](codex://threads/01a2353b-3bbc-7612-a74e-586d36c44023?hostId=remote-ssh-discovered%3A8xB300)

In a fixed-index diagnostic, going from 32 to 64 probes produced 13 fewer exact top-10 hits out of 100,000 slots when the approximate scorer returned 10 results directly. It also produced a better shortlist. Fetching 100 candidates and reranking by exact squared L2 raised recall@10 from 95.25% to 96.36% with those extra probes. This illustrates how a better candidate pool can produce a worse approximate ranking. The diagnostic used both one-bit codes and `QUANT4`, so it leaves their individual effects unresolved. [B300 fixed-index diagnostic](codex://threads/01a2353b-3bbc-7612-a74e-586d36c44023?hostId=remote-ssh-discovered%3A8xB300)

At one query in that diagnostic, a farther candidate had a true squared distance of 46,511 but an estimated score of 34,033. It beat a true neighbor whose distance was 41,949 and whose estimate was 36,895. At 32 probes the saved sweep had the same measured recall for every batch size, so that sweep gives no evidence that batch size 32 improved ranking. [B300 fixed-index diagnostic](codex://threads/01a2353b-3bbc-7612-a74e-586d36c44023?hostId=remote-ssh-discovered%3A8xB300) · [Saved measurements](https://github.com/shreyansh26/faiss-cuvs-benchmarks/blob/main/benchmark.csv)

The exploratory pass also reported **2-bit RaBitQ at 1.10M QPS and 60.82% recall** and **3-bit RaBitQ at 1.04M QPS and 65.78%**. Both used `LUT16` and four probes. Its IVF-PQ reference point was 1.18M QPS at 56.16% recall with 32 probes. These settings show that changing the stored bit budget can shift the operating point substantially. The GPU paper used eight stored bits per coordinate and a batch of 10,000 by default, so its speedups describe a different setup. To compare efficiency at a target recall, include all resident bytes such as codes, metadata, and any vectors used for refinement. [B300 exploratory pass](codex://threads/01a2353b-3bbc-7612-a74e-586d36c44023?hostId=remote-ssh-discovered%3A8xB300) · [GPU IVF-RaBitQ paper, experiment setup](https://arxiv.org/html/2602.23999v2#S4.SS1)

Related note — [Product quantization and IVF-PQ](pq.md). Discussion — [Compare RaBitQ and IVF-PQ · 8xB300](codex://threads/01a2383e-e62f-7e41-90e7-864a80291143?hostId=remote-ssh-discovered%3A8xB300).
