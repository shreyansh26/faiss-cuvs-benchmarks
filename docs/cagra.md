# CAGRA — How a GPU searches a neighbor graph

Suppose you have one million embeddings and want the 10 closest to a query. A flat search compares the query with every vector. **CAGRA** (CUDA approximate nearest-neighbor search with a graph) builds a graph once, then follows links to promising regions. Each step exposes a batch of neighbors the GPU can score in parallel. The search is approximate because it explores only part of the graph. [CAGRA paper](https://arxiv.org/html/2308.15136v2)

## The graph is a table of vector IDs

Let $X\in\mathbb{R}^{N\times D}$ hold $N$ vectors of dimension $D$. Row $x_i$ is the vector at node $i$. Let $G$ be the final outgoing degree. The adjacency table $A\in\{0,\ldots,N-1\}^{N\times G}$ holds $G$ neighbor IDs per row. With zero-based row and slot indices, $A[i,j]=v$ means you can go from node $i$ to node $v$ by following the link in slot $j$. Links are directed, so $v$ may have a different set of outgoing neighbors.

At $N=10^6$ and $G=64$ with 32-bit IDs, links alone take $4NG=256$ MB, about 244 MiB. An attached FP32 dataset with $D=128$ adds $4ND=512$ MB before padding, workspace, or other storage. The graph tells the GPU which rows to read. The attached dataset supplies the values to score. cuVS also supports optional PQ compression of the attached dataset. [cuVS CAGRA guide](https://docs.nvidia.com/cuvs/user-guide/api-guides/indexing-guide/cagra)

## Build a graph worth walking

The builder starts with a wide set of nearby nodes, then makes room for links that reach different parts of the graph.

```mermaid
flowchart LR
    X["Dataset vectors"] --> W["Find and rank many neighbors per vector"]
    W --> R["Count short two-hop substitutes"]
    R --> P["Keep edges with fewer substitutes"]
    P --> M["Mix in selected reverse links"]
    M --> A["Fixed-width table of neighbor IDs"]
```

### 1. Find candidate links

Find a larger number $G_0$ of approximate neighbors for each node, with $G_0>G$ in the usual setup. Order each row from nearest to farthest. The paper uses NN-Descent, which repeatedly tests neighbors of current neighbors. cuVS can also build this table via [IVF-PQ](pq.md). In that path it uses the database vectors as queries against a temporary index and collects their neighbors in batches. That IVF-PQ index is a build tool. Serving with an uncompressed CAGRA index follows the saved graph and scores the attached vectors. [CAGRA paper, §III-B](https://arxiv.org/html/2308.15136v2#S3.SS2) · [cuVS initial graph build](https://docs.nvidia.com/cuvs/user-guide/api-guides/indexing-guide/cagra#initial-graph-build-using-ivf-pq)

### 2. Count alternate two-hop routes

**A rank is a slot in an already sorted row.** The initial build uses distances to put IDs in order. Pruning can then read just the ID table. Suppose CAGRA is deciding whether to keep the direct edge from node X to node Y.

| Row for node | Rank 1 | Rank 2 | Rank 3 | Rank 4 |
| --- | --- | --- | --- | --- |
| X | Z | A | W | **Y** |
| Z | B | **Y** | C | D |
| W | E | F | G | **Y** |
| A | B | C | D | E |

1. Read Y's position in row X. The direct link has rank 4, which sets the cutoff for both hops.
2. Test X → Z → Y. Z is first in row X. Y is second in row Z. Both positions are strictly below 4, so this route adds one to the count.
3. Test X → W → Y. W is third in row X. Y is fourth in row W. A tie fails the cutoff, so this route adds zero.
4. Check row A. It has no link to Y, so the total stays at one.

```mermaid
flowchart LR
    X["Node X"] -->|"rank 4 sets cutoff"| Y["Node Y"]
    X -->|"rank 1 in row X"| Z["Node Z"]
    Z -->|"rank 2 in row Z passes"| Y
    X -->|"rank 3 in row X"| W["Node W"]
    W -->|"rank 4 in row W ties"| Y
```

In general, let $N_0(i)$ be the set of initial neighbors of node $i$. Let $\rho_i(j)$ be the one-based rank of node $j$ in node $i$'s initial row. For a direct link $i\to j$, the detour count $h(i,j)$ is the number of intermediate nodes $z$ that pass both tests:

$$
h(i,j)=\left|\left\{z\in N_0(i): j\in N_0(z),\,
\max\bigl(\rho_i(z),\rho_z(j)\bigr)<\rho_i(j)\right\}\right|.
$$

A low count gives an edge higher priority. This can preserve a farther neighbor that reaches a region with few other links. Ranks are local to each row. A rank-1 edge from Z can be physically longer than a rank-4 edge from X because their rows have different distance scales. Using positions as a proxy lets the optimizer count detours without loading vectors or recomputing distances. A counted detour can also lose an edge during the final trim. [CAGRA paper, Fig. 2 and §III-B](https://arxiv.org/html/2308.15136v2#S3.SS2) · [B300 chat examples](codex://threads/01a23832-b99b-7740-8b9b-5215de985365?hostId=remote-ssh-discovered%3A8xB300)

### 3. Add selected reverse links

If the pruned graph keeps $i\to j$, the reverse link $j\to i$ becomes an option for row $j$. The paper orders reverse links by the priority of their forward links and mixes them with pruned outgoing links, filling from those outgoing links when there are too few reverse links. The final rows still have width $G$. Reverse links improve reachability empirically. cuVS exposes a separate connectivity option for the initial graph. [CAGRA paper, §III-B–C](https://arxiv.org/html/2308.15136v2#S3.SS2) · [cuVS build parameters](https://docs.nvidia.com/cuvs/user-guide/api-guides/indexing-guide/cagra)

## Search by expanding the best available nodes

For a query vector $q\in\mathbb{R}^{D}$, this example uses squared Euclidean distance. The score of node $i$ is a scalar, with smaller scores ranked first.

$$
s(i)=\|q-x_i\|_2^2=\sum_{j=1}^{D}(q_j-x_{i,j})^2.
$$

The output has $k$ IDs. The traversal keeps up to $M\geq k$ scored nodes, called its internal top-$M$ list. An **expanded** node has already had its outgoing links read. A **seen** node has already been encountered for scoring. A node can be seen and still be waiting to expand.

1. Score sampled entry nodes and keep the closest $M$.
2. Pick up to $p$ of the closest retained nodes whose links have yet to be expanded. Mark them expanded.
3. Read their rows in $A$. Skip IDs that the visited table already remembers. Score the other IDs, merge them into the retained list, and keep the closest $M$ again.
4. Repeat until the search meets its stop condition or iteration limit. Return the closest $k$ retained nodes.

The paper describes convergence of the retained list. The cuVS single-CTA kernel checks for eligible parents after its minimum-iteration threshold and also enforces a maximum. An unchanged score list in one round can still contain a node whose links need to be explored. [CAGRA paper, §IV-A](https://arxiv.org/html/2308.15136v2#S4.SS1) · [cuVS single-CTA kernel](https://github.com/NVIDIA/cuvs/blob/main/cpp/src/neighbors/detail/cagra/search_single_cta_kernel.cuh)

### A query you can trace

Set $M=2$, $p=1$, $G=2$, and $k=1$. Numbers in the table are squared distances to the same query. An asterisk marks a node whose links have been expanded.

| Step | What the GPU scores | Retained list, closest first |
| --- | --- | --- |
| Seed | $A=5$, $B=6$ | $A:5$, $B:6$ |
| Expand $A$ | $C=8$, $D=9$ | $A^*:5$, $B:6$ |
| Expand $B$ | $E=2$ and an already-seen $C$ | $E:2$, $A^*:5$ |
| Expand $E$ | Its two links point to already-seen nodes | $E^*:2$, $A^*:5$ |

The result is $E$. In the first round, the search finds no better score. Keeping $B$ gives it a second route that discovers $E$. With $M=1$ in this toy trace, the seed step would discard $B$ and the search would miss that route.

## Where the GPU gets parallel work

Each round of one traversal has at most $pG$ neighbor slots to inspect. At $p=2$ and $G=64$, that is up to 128 slots. Duplicate IDs reduce the number of new distance calculations. The distance evaluations within that round are independent. The next round needs the previous round's retained scores.

```mermaid
flowchart LR
    S["Pick p parents"] --> A["Read up to p × G neighbor IDs"]
    A --> V["Check visited IDs"]
    V --> D1["Thread team scores one vector"]
    V --> D2["Thread team scores another vector"]
    V --> D3["Other teams score more vectors"]
    D1 --> T["Merge and keep best M"]
    D2 --> T
    D3 --> T
    T --> S
```

A **CTA** is a CUDA thread block. In single-CTA search, a block handles one query, and a large query batch supplies many blocks. A warp has 32 threads. CAGRA can split a warp into smaller teams and have each team compute one distance. Threads within a team load different coordinates and reduce partial sums. The kernel can also use a small visited hash table that periodically forgets older entries to save shared memory. In multi-CTA search, multiple blocks work on one query and merge their results. This exposes more work when there are few queries. [CAGRA paper, §IV-B–C](https://arxiv.org/html/2308.15136v2#S4.SS2)

| Parameter | What changes |
| --- | --- |
| `intermediate_graph_degree` | Width $G_0$ of each candidate row at build time. |
| `graph_degree` | Width $G$ of each saved row. More links cost index memory and can add scoring work. |
| `itopk_size` | Capacity $M$ of the retained list. More retained nodes give the search more routes to try. This is the main search-quality knob. |
| `search_width` | Up to $p$ parents to expand in a traversal round. Larger values expose more work in a round and can score more candidates. |
| `max_iterations` | Upper limit on the number of search rounds. |
| `k` | Number of results to return. |

The paper reported higher two-hop coverage after graph optimization and similar recall and throughput for rank-based vs. distance-based pruning, with faster graph construction on its evaluation setup. In the published SIFT1M B300 comparison at roughly 99.5% recall@10, CAGRA delivered about 880k QPS at batch 1,024 against about 245k for cuVS IVF-Flat. The batch-1 values were 3.8k and 4.3k QPS, respectively. Recall@10 here is the average fraction of the exact top 10 IDs recovered per query. [CAGRA paper, §III-C](https://arxiv.org/html/2308.15136v2#S3.SS3) · [Published B300 benchmark](https://github.com/shreyansh26/faiss-cuvs-benchmarks#2-batch-size-dependence-and-backend-crossovers)

## How CAGRA and HNSW can work together

HNSW (Hierarchical Navigable Small World) builds a hierarchy. Sparse upper layers guide a query toward a region. **Layer 0** is the deepest layer and contains every indexed vector. The wider exploration at layer 0 is controlled by HNSW's `ef` or `efSearch`. CAGRA's GPU search uses one flat graph, sampled seeds, and parallel rounds.

cuVS can also build the CAGRA graph on GPU and reuse those links for layer 0 of an HNSW index. In the cuVS conversion API, hierarchy options allow upper layers to be built on CPU or GPU, or omitted. CPU serving then follows the HNSW search procedure over the converted index. The shared layer-0 structure is what lets GPU construction and CPU serving work together. [HNSW paper](https://arxiv.org/abs/1603.09320) · [cuVS HNSW conversion API](https://docs.nvidia.com/cuvs/api-reference/python-api-neighbors-hnsw)

Related notes — [PQ and IVF-PQ](pq.md) · [RAFT, RMM, and CAGRA workspace allocation](raft-rmm-memory-pool.md). Discussion — [Compare CAGRA and HNSW · 8xB300](codex://threads/01a23832-b99b-7740-8b9b-5215de985365?hostId=remote-ssh-discovered%3A8xB300).
