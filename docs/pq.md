# Product quantization — Search with short codes

Imagine scanning a million 128-dimensional FP32 vectors. The vector data alone takes 512 MB. **Product quantization (PQ)** splits each vector into blocks. It replaces each block with the ID of a learned representative. At search time a query builds a small distance table and uses those IDs to look up scores. This reduces how much data the scan reads and how much distance arithmetic it repeats. [Original PQ paper, Jégou, Douze, and Schmid](https://doi.org/10.1109/TPAMI.2010.57) · [Author manuscript hosted by CORE](https://core.ac.uk/download/pdf/48207765.pdf)

## Train one codebook for each block

Let $x\in\mathbb{R}^{D}$ be a database vector. Split its coordinates into $M$ disjoint blocks of equal length $d=D/M$, assuming $M$ divides $D$. Write $x^{(m)}\in\mathbb{R}^d$ for the block at position $m$, where $1\leq m\leq M$. Block 1 and block 2 get their own codebooks and learn different representatives.

Let $b$ be the bits stored per block, and let $K=2^b$ be the number of representatives per codebook. The representative with ID $j\in\{0,\ldots,K-1\}$ in codebook $m$ is the vector $c_{m,j}\in\mathbb{R}^d$. Let $x_i$ be training vector $i$ and $N_{\mathrm{train}}$ the number of training vectors. For each block $m$, k-means seeks a codebook that minimizes the sum of squared distances to the nearest representative:

$$
\min_{c_{m,0},\ldots,c_{m,K-1}}
\sum_{i=1}^{N_{\mathrm{train}}}
\min_{0\leq j<K}\|x_i^{(m)}-c_{m,j}\|_2^2.
$$

K-means alternates two steps. Assign each training block to its closest representative, then move each representative to the mean of its assigned blocks. The result depends on the training data and initialization. [Original PQ paper, §II](https://core.ac.uk/download/pdf/48207765.pdf)

## Encode a vector as a row of IDs

Once training ends, the codebook is shared by the database. For a vector $x$, let $z_m$ be the ID selected for block $m$. The whole code is the tuple $z=(z_1,\ldots,z_M)$. Looking up and concatenating the selected representatives gives the reconstructed vector $\hat x$.

$$
z_m=\operatorname*{arg\,min}_{0\leq j<K}\|x^{(m)}-c_{m,j}\|_2^2.
$$

$$
\hat x=(c_{1,z_1},c_{2,z_2},\ldots,c_{M,z_M}).
$$

The name **product** comes from the Cartesian product of the codebooks. Every representative in one block can be combined with every representative in another. $M$ codebooks of size $K$ give $K^M$ possible ID tuples from $MK$ learned representatives. The best representative in each block also minimizes total squared reconstruction error over those tuples because disjoint blocks contribute separate terms to the distance.

```mermaid
flowchart LR
    X["Vector x = (3, 4, 0, 2)"] --> A["Block 1 = (3, 4)"]
    X --> B["Block 2 = (0, 2)"]
    A --> C["Codebook 1 chooses ID 1 → (4, 4)"]
    B --> D["Codebook 2 chooses ID 1 → (0, 3)"]
    C --> Z["Store IDs (1, 1)"]
    D --> Z
```

For this example, let codebook 1 contain $(0,0)$ and $(4,4)$. Let codebook 2 contain $(0,0)$ and $(0,3)$, both in ID order. The vector $x=(3,4,0,2)$ encodes to $(1,1)$, which reconstructs to $(4,4,0,3)$. A code stores one ID per block, so the ideal packed size is $Mb$ bits per vector. With $D=128$, $M=16$, and $b=8$, each representative has eight coordinates and each vector uses a 16-byte code. The raw vector uses 512 bytes. The resulting $32\times$ ratio applies to the vector payload. IDs, codebooks, list metadata, padding, and any reranking vectors count separately. [Faiss index size conventions](https://github.com/facebookresearch/faiss/wiki/Faiss-indexes)

## Score a query with table lookups

Split the original query $q\in\mathbb{R}^D$ into the same blocks. For this query, prepare a table $T_q$ of shape $M\times K$. The entry at row $m$ and column $j$ is the squared distance from query block $q^{(m)}$ to representative $c_{m,j}$.

$$
T_q[m,j]=\|q^{(m)}-c_{m,j}\|_2^2.
$$

The scanner reads the code and adds one table entry per block. This is **asymmetric distance computation (ADC)** because the query stays uncompressed and the database vector is represented by its code.

$$
\widehat d^{\,2}(q,x)=\sum_{m=1}^{M}T_q[m,z_m]=\|q-\hat x\|_2^2.
$$

For $q=(2,4,0,1)$ and the two example codebooks, the table is

| Block | Distance to ID 0 | Distance to ID 1 |
| --- | ---: | ---: |
| 1, query $(2,4)$ | $2^2+4^2=20$ | $(-2)^2+0^2=4$ |
| 2, query $(0,1)$ | $0^2+1^2=1$ | $0^2+(-2)^2=4$ |

Code $(1,1)$ scores $4+4=8$. The exact squared distance to the original $x$ is $(-1)^2+0^2+0^2+(-1)^2=2$. Every other code examined by this query can reuse the same table. For example, code $(1,0)$ scores $4+1=5$. [Original PQ paper, §III](https://core.ac.uk/download/pdf/48207765.pdf)

With straightforward arithmetic, table setup evaluates $MK$ block distances, each over $d$ coordinates, for work proportional to $KD$. Scanning each candidate then costs $M$ lookups and a sum. At $M=16$ and $b=8$, a full FP32 table occupies $16\times256\times4=16$ KiB per table. Actual GPU speed depends on code layout, table precision and placement, how often tables are reused, and the cost of selecting the top results. Symmetric distance computation would also quantize the query, then compare pairs of codeword IDs. [Original PQ paper, §III](https://core.ac.uk/download/pdf/48207765.pdf) · [Faiss GPU similarity search paper](https://arxiv.org/abs/1702.08734)

## Add IVF to scan fewer codes

PQ controls **how to score a candidate**. An **inverted file (IVF)** controls **which candidates to score**. In the standard residual IVF-PQ design, use these steps:

1. Train `nlist` coarse centroids. Assign $x$ to its closest coarse centroid $c$ and put its ID in that centroid's list.
2. Encode the residual $r=x-c$ with PQ. The residual tells you where $x$ sits within its own cluster.
3. For query $q$, select the `nprobe` closest coarse centroids. For each selected centroid $c$, score entries as if the query were the residual $q-c$.
4. Merge the best scores from the scanned lists. Optionally reread original vectors and rerank a shortlist.

```mermaid
flowchart LR
    X["Build: vector x"] --> C["Assign x to coarse centroid c"]
    C --> R["Encode x − c with PQ"]
    R --> L["List holds vector ID and PQ code"]
    Q["Search: query q"] --> P["Probe nearest coarse centroids"]
    P --> T["Prepare scores for q − c in each list"]
    T --> S["Read only selected lists, sum lookups"]
    L --> S
    S --> K["Select global top k"]
```

If $\hat r$ is the PQ reconstruction of $r$, the approximate database vector is $c+\hat r$. Subtracting the same centroid from both sides gives the score:

$$
\|q-(c+\hat r)\|_2^2=\|(q-c)-\hat r\|_2^2.
$$

Each selected list can use a different $q-c$. Implementations can rearrange this formula to reuse parts of table setup across lists. Codebooks can also be organized differently across implementations. The math above describes the standard squared-L2 residual design. [Original PQ paper, §IV](https://core.ac.uk/download/pdf/48207765.pdf) · [Faiss IndexIVFPQ](https://faiss.ai/cpp_api/struct/structfaiss_1_1IndexIVFPQ.html) · [cuVS IVF-PQ guide](https://docs.nvidia.com/cuvs/user-guide/api-guides/indexing-guide/ivf-pq)

## Where recall goes

A true neighbor can be in an unprobed list. Increasing `nprobe` can recover it at the cost of scanning more codes. A true neighbor can also be scored poorly among the probed candidates. To see why, let $e=\hat x-x$ be the reconstruction error and $\langle\cdot,\cdot\rangle$ denote the dot product. Expanding the square gives the signed error in the ADC score:

$$
\|q-\hat x\|_2^2-\|q-x\|_2^2
=\|q-x-e\|_2^2-\|q-x\|_2^2
=-2\langle q-x,e\rangle+\|e\|_2^2.
$$

The error can move a distance up or down depending on the direction of $e$. Training PQ reduces reconstruction error, which helps, but even a small change can flip two nearly equal scores. A larger code budget can improve reconstruction. Exact reranking fixes score order among shortlisted vectors, and its recall still depends on which vectors made the shortlist.

Related notes — [RaBitQ and the IVF-PQ comparison](rabitq.md) · [How CAGRA can use IVF-PQ during build](cagra.md). Discussions — [Compare RaBitQ and IVF-PQ · 8xB300](codex://threads/01a2383e-e62f-7e41-90e7-864a80291143?hostId=remote-ssh-discovered%3A8xB300) · [Compare IVF-PQ batch results · 8xB300](codex://threads/01a2353b-3bbc-7612-a74e-586d36c44023?hostId=remote-ssh-discovered%3A8xB300).
