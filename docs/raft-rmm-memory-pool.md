# RAFT and RMM — Why a GPU search reuses scratch memory

A search kernel can finish in half a millisecond while the request spends several milliseconds on the CPU and GPU combined. In the B300 IVF-PQ profile, repeated GPU memory allocation was a large part of that gap. Switching the search workspace to a reusable pool removed the direct CUDA allocation/free calls from the traced batches. CAGRA has a path that can benefit from the same reuse when its search allocates global scratch. The measured benefit depends on the buffers that path uses. [B300 profile summary](https://github.com/shreyansh26/faiss-cuvs-benchmarks#1-gpu-allocator-overhead-and-raft-workspace-pooling)

## Who owns what

| Layer | Job in this stack |
| --- | --- |
| **Faiss** | Presents the GPU index and search APIs in this benchmark. Its cuVS-backed path delegates the index operation to cuVS. Classic GPU Faiss has its own temporary-memory stack. |
| **cuVS** | Implements vector search algorithms such as CAGRA and IVF-PQ. It decides which kernels to launch and which buffers they need. |
| **RAFT** | Reusable Accelerated Functions and Tools. It provides GPU primitives and a resource handle that gives an algorithm access to its CUDA stream, library handles, and workspace allocators. |
| **RMM** | RAPIDS Memory Manager. Its memory resources implement allocation policies, such as direct device allocation or allocation from a reusable pool. |
| **CUDA** | Provides streams, kernel launches, and device allocation APIs. A direct RMM resource can call `cudaMalloc` and `cudaFree`. |

RAFT is the RAPIDS library of reusable accelerated functions and tools. In this example, think of its handle as the algorithm's execution context. **The allocator is a policy in that context.** The algorithm asks for a temporary device buffer and receives a pointer. RMM decides how to obtain the memory behind that pointer. [RAFT project](https://github.com/rapidsai/raft) · [cuVS resources](https://docs.nvidia.com/cuvs/user-guide/api-guides/core-types/resources) · [cuVS memory management](https://docs.nvidia.com/cuvs/user-guide/api-guides/core-types/memory-management) · [Faiss scratch memory](https://github.com/facebookresearch/faiss/wiki/Faiss-on-the-GPU#scratch-memory)

```mermaid
flowchart LR
    F["Faiss GPU search"] --> C["cuVS algorithm"]
    C --> R["RAFT handle: stream and workspaces"]
    R --> W["RMM workspace allocator"]
    W -->|"direct resource"| D["CUDA device allocation"]
    W -->|"pool resource"| P["Reuse a device-memory sub-block"]
    P -->|"grow when necessary"| D
```

## What changes when a pool is warm

Consider one batch that needs a visited table and a temporary results buffer. With a direct resource, the host can request device memory from CUDA for each buffer. It also returns each buffer to CUDA when its lifetime ends. Direct allocation/free has host-side overhead and can cause synchronization. In particular, releasing a conventional device allocation can wait for pending GPU work. The next search repeats these operations if it allocates fresh scratch.

With a pool, RMM acquires a larger block of device memory from an upstream resource. A scratch allocation can then take a smaller region from that block. When the relevant stream is done with a region, the pool can reuse it. If the next batch fits into memory the pool already holds and can reuse, it can get its scratch without another direct device allocation. A pool can still call upstream when it grows. [RMM pool implementation](https://github.com/rapidsai/rmm/blob/main/cpp/include/rmm/mr/pool_memory_resource.hpp) · [CUDA stream-ordered allocator guide](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/stream-ordered-memory-allocation.html)

```mermaid
sequenceDiagram
    participant H as Host search call
    participant P as Warm RMM pool
    participant G as CUDA stream
    H->>P: Request scratch for batch A
    P-->>H: Return sub-block
    H->>G: Launch work that uses the sub-block
    H->>P: Release scratch in stream order
    Note over P,G: Reuse follows completion of prior accesses
    H->>P: Request scratch for batch B
    P-->>H: Reuse the sub-block when ordered safely
    H->>G: Launch work for batch B
```

On the same stream, CUDA ordering can make reuse safe without a host wait between batches. Across streams, reuse needs a completion dependency, such as an event. Pool bookkeeping and necessary stream ordering still take work. A CUDA driver pool accessed with `cudaMallocAsync` and `cudaFreeAsync` is another pooling design. This benchmark used an RMM suballocator over a direct CUDA resource. [RMM pool implementation](https://github.com/rapidsai/rmm/blob/main/cpp/include/rmm/mr/pool_memory_resource.hpp) · [CUDA stream and lifetime rules](https://docs.nvidia.com/cuda/cuda-programming-guide/04-special-topics/stream-ordered-memory-allocation.html)

## Why setting the current RMM resource was only part of the fix

A per-device default is the allocator a component can look up when it needs one. A workspace registered on an existing RAFT handle can already refer to a specific resource. Changing the current RMM resource alone can leave that existing workspace allocation path in place. In the profile, that change by itself left 20 direct allocation/free pairs per timed batch.

The benchmark helper does three things on the selected GPU:

1. Get the RAFT handle from Faiss's `StandardGpuResources` and read the regular workspace limit.
2. Install a process-local RMM pool as the current resource for that device. The helper reserves 256 MiB initially and allows the pool to grow.
3. Point both RAFT's regular workspace and its large workspace at that pool. The helper retains the regular workspace's existing limit. That limit and the pool's initial reservation describe different things.

The runner builds the index and synchronizes the build first. Then it calls the helper before the recall and timing searches. That made pooling the default **search** policy in the runner and kept the build out of the allocator comparison. For a new serving process with control of resource creation, cuVS documents setting up a pool early and keeping it alive until its allocations and queued work are finished. Each GPU needs its own configuration. In production, the initial reservation and any growth budget depend on peak concurrent scratch and the memory needed by the resident index. [Benchmark pool helper](https://github.com/shreyansh26/faiss-cuvs-benchmarks/blob/main/cpp/rmm_pool.cpp) · [Benchmark runner](https://github.com/shreyansh26/faiss-cuvs-benchmarks/blob/main/benchmark.py) · [cuVS memory management](https://docs.nvidia.com/cuvs/user-guide/api-guides/core-types/memory-management)

## What a pool can save in CAGRA

Start with the CUDA memory lifetimes in a [CAGRA search](cagra.md).

| Lifetime | Examples | What the search pool can do |
| --- | --- | --- |
| Across requests | Graph adjacency and attached vectors | These bytes remain occupied while the index is live. The benchmark installed its search pool after allocating them. |
| During a search call | Device-global visited hash storage when needed, intermediate IDs and distances, and final merge scratch in the multi-CTA path | Reuse compatible global allocations across calls if they are routed through the pooled resource. |
| During a thread block | Registers and shared memory for local traversal state | These are on-chip resources reserved by CUDA for the block. The RMM pool serves device-global allocations. |

For example, multiple CTAs, meaning CUDA thread blocks, can work on the same query. They write intermediate results so the merge can read them. The device-global arrays and merge scratch need memory for that call. A warm pool can supply it with fewer direct CUDA allocation/free calls. The same query can still launch the same kernels, score the same neighbors, and read or write the same scratch data. If a path already reuses its buffers or spends most of its time in graph traversal, the savings can be small. [cuVS single-CTA search source](https://github.com/NVIDIA/cuvs/blob/main/cpp/src/neighbors/detail/cagra/search_single_cta.cuh) · [cuVS multi-CTA search source](https://github.com/NVIDIA/cuvs/blob/main/cpp/src/neighbors/detail/cagra/search_multi_cta.cuh)

For a serial benchmark with one request at a time, let $B$ be the number of queries per batch and $T$ the end-to-end batch time in seconds. Throughput is $B/T$ queries per second. If a pool removes $\Delta T$ seconds of exposed allocation and wait time, with other costs held fixed, the predicted speedup is

$$
\text{speedup}=\frac{B/(T-\Delta T)}{B/T}
=\frac{T}{T-\Delta T}.
$$

Only time on the critical path counts toward $\Delta T$. A CUDA API call can overlap kernels. The duration of that call alone cannot tell you how much batch time pooling will save.

## What the B300 results show

The controlled test held the built **cuVS IVF-PQ** index and the query batch sequence fixed within each pair. The batch size was 1,024 and `nprobe` was 32.

| IVF-PQ allocator path | Mean batch time across two timing runs | Approximate QPS | Direct allocation and free calls per traced batch |
| --- | ---: | ---: | --- |
| Original cuVS path | 3.13–3.24 ms | 316k–327k | 21 allocations and 21 frees |
| RMM current resource plus both RAFT workspaces pointed at the pool | 0.87–0.93 ms | 1.10M–1.18M | 0 allocations and 0 frees |

The main similarity kernel stayed about 0.50 ms in the traces. Recall@10 was identical within each timing pair. This makes the allocation path a direct explanation for the measured IVF-PQ gain. The timings and call counts came from separate untraced and traced runs, respectively. [Published profile summary](https://github.com/shreyansh26/faiss-cuvs-benchmarks#1-gpu-allocator-overhead-and-raft-workspace-pooling) · [B300 same-index A/B discussion](codex://threads/01a2353b-3bbc-7612-a74e-586d36c44023?hostId=remote-ssh-discovered%3A8xB300)

For **CAGRA**, pooled search passed the smoke test. In a separate comparison of two full sweeps, one of four CAGRA batch settings had higher QPS, median QPS changed by −7%, and batch 1,024 went from about 1.09M to 1.00M QPS. Classic results also shifted between those sweeps. The pool retained 256 MiB more device memory in the pooled run's post-search snapshot. Those runs show the memory cost and topology of the change, but leave the CAGRA-specific speed effect unresolved. A same-index CAGRA trace would show whether the selected path removes calls and how much idle time those calls previously caused. [B300 full-sweep comparison](codex://threads/01a2353b-3bbc-7612-a74e-586d36c44023?hostId=remote-ssh-discovered%3A8xB300)

Related notes — [CAGRA graph and search](cagra.md) · [PQ and IVF-PQ](pq.md).
