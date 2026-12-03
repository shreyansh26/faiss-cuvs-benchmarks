# GPU Vector Search on an NVIDIA B300

Benchmarks and notes comparing classic GPU Faiss against NVIDIA cuVS-backed Faiss (plus a Faiss CPU RaBitQ baseline) on SIFT1M (1M 128-d vectors, 10k queries, L2, top-10) on a single NVIDIA B300.

This started as a way to see how much cuVS actually buys you over classic GPU Faiss, and turned into a set of practical lessons on GPU allocators, batching, compression ceilings, and how easily naive ANN benchmarks mislead you.

**[Interactive plots](https://shreyansh26.github.io/faiss-cuvs-benchmarks/plots/)** · [benchmark.py](benchmark.py) · [benchmark.csv](benchmark.csv)

## Technical notes

[CAGRA](docs/cagra.md) · [RaBitQ and IVF-RaBitQ](docs/rabitq.md) · [Product quantization and IVF-PQ](docs/pq.md) · [RAFT and RMM memory pooling](docs/raft-rmm-memory-pool.md)

## Results

All numbers below come from the latest complete B300 run (`2026-12-02T19:15:42Z`, Faiss 1.16.0, libcuvs 26.10.00, pooled RMM workspaces, `LUT16` for cuVS IVF-RaBitQ). Memory is the incremental GPU footprint added by the index (`gpu_after_build_mib - gpu_before_build_mib`).

### Snapshot at batch 1,024

| Index | Backend | Setting | Build (s) | Index GPU Δ (MiB) | Recall@10 | QPS | Batch p95 (ms) |
|---|---|---|---:|---:|---:|---:|---:|
| **CAGRA** | cuVS | `itopk=96, max_iter=72` | 73.27 | 810 | **99.52%** | **879,853** | **1.48** |
| **IVF-Flat** | cuVS | `nprobe=64` | 0.63 | 790 | 99.47% | 245,264 | 4.83 |
| **IVF-Flat** | Classic GPU | `nprobe=64` | 1.91 | 812 | 99.51% | 111,887 | 9.40 |
| **Flat** (exact) | Classic GPU | exact | 0.09 | 494 | 99.94% | 98,513 | 10.50 |
| **Flat** (exact) | cuVS | exact | 0.07 | 494 | 99.93% | 45,476 | 22.68 |
| **IVF-PQ** (16×8) | cuVS | `nprobe=64` | 1.84 | 104 | 56.53% | 760,603 | 1.44 |
| **IVF-PQ** (16×8) | Classic GPU | `nprobe=64` | 4.12 | 36 | 56.77% | 449,466 | 2.56 |
| **IVF-RaBitQ** (1-bit) | cuVS (`LUT16`) | `nprobe=64` | 1.74 | 214 | 52.97% | 731,818 | 1.57 |
| **IVF-RaBitQ** (1-bit) | Faiss CPU (4T) | `nprobe=64` | 3.10 | — | 34.71% | 2,009 | 559.25 |

> At ~99.5% Recall@10 and batch 1,024, **cuVS CAGRA delivers 3.59× the throughput of cuVS IVF-Flat** (and **7.86× classic IVF-Flat**) with **69% lower p95 batch latency** — at the cost of a 116× longer build time.

### Throughput & tail latency vs. recall@10

Use the [interactive page](https://shreyansh26.github.io/faiss-cuvs-benchmarks/plots/) to zoom into 99–100% recall, hover exact settings, or toggle RaBitQ off to tighten the axes.

#### Batch size 256

![Throughput and p95 latency vs. recall@10 for all nine series at batch size 256](docs/plots/batch-256.svg)

#### Batch size 1,024

![Throughput and p95 latency vs. recall@10 for all nine series at batch size 1,024](docs/plots/batch-1024.svg)

<details>
<summary>Batch size 1</summary>

![Throughput and p95 latency vs. recall@10 for all nine series at batch size 1](docs/plots/batch-1.svg)

</details>

<details>
<summary>Batch size 32</summary>

![Throughput and p95 latency vs. recall@10 for all nine series at batch size 32](docs/plots/batch-32.svg)

</details>

## Key learnings

### 1. GPU allocator overhead and RAFT workspace pooling

My first B300 runs showed cuVS IVF-PQ running **2× to 6.8× slower** than classic GPU Faiss — the exact opposite of what you'd expect.

An `nsys` trace ([work/ivfpq-profile/](work/ivfpq-profile/)) immediately explained why: across 100 searches (~267 ms wall time), cuVS was spending **~196 ms in 2,100 `cudaMalloc` / `cudaFree` calls**. Even setting the global RMM pool wasn't enough, because Faiss's RAFT handle still had to route both its regular and large workspaces through that pool ([cpp/rmm_pool.cpp](cpp/rmm_pool.cpp)). Once both workspaces were pooled, `cudaMalloc`/`cudaFree` disappeared from the search path and same-index cuVS IVF-PQ jumped **~3.5×** (from ~320k to 1.10–1.18M QPS at batch 1,024, `nprobe=32`), beating classic Faiss cleanly.

**Takeaway:** A surprising GPU benchmark is often allocator or synchronization plumbing, not kernel speed. Don't publish or draw conclusions until you've looked at a profiler trace.

### 2. Batch-size dependence and backend crossovers

- **CAGRA vs. IVF-Flat (~99.5% recall):** At batch 1, host-to-device transfers and launch overhead set a ~0.28–0.29 ms p95 floor, so cuVS IVF-Flat (4.3k QPS) actually edges out CAGRA (3.8k QPS). CAGRA pulls slightly ahead at batch 32 (1.23×), then runs away at batch 256 (3.29×, 588k vs. 179k QPS) and batch 1,024 (3.59×, 880k vs. 245k QPS).
- **Exact Flat flips completely:** cuVS Flat is **4.1–4.5× faster** than classic Flat at batch 1 and 32 (~1.0 ms vs. ~4.0–4.4 ms), crosses over near batch 256, and **loses by 2.2×** at batch 1,024 (45k vs. 99k QPS).
- **CPU can beat a B300 on tiny single-query work:** 4-thread Faiss CPU `IVF-RaBitQ` (`nprobe=1`, batch 1) hits 0.037 ms p50 vs. 0.360 ms on GPU because there's no PCIe copy or kernel launch tax. By batch 1,024 (`nprobe=64`), GPU is **364× faster** (732k vs. 2.0k QPS).

**Takeaway:** Never extrapolate batch-1 latency to batched serving (or vice versa). Benchmark at the batch size your system actually serves.

### 3. Build-time vs. query-time trade-offs in graph indexes

CAGRA gives you ~880k QPS at 99.5% recall with roughly the same GPU index footprint as IVF-Flat (~810 vs. ~790 MiB delta), because it traverses a 64-degree proximity graph instead of scanning inverted lists. The price is upfront construction: **73.3 s** (building an internal IVF-PQ index + pruning the graph) vs. **0.63 s** for cuVS IVF-Flat. If your index is mostly static and heavily queried in batches, CAGRA is a clear win; if you rebuild frequently, IVF-Flat is hard to beat.

### 4. Recall limits of lossy compression (IVF-PQ and 1-bit RaBitQ)

IVF-PQ (16×8) and 1-bit IVF-RaBitQ compress each 512-byte vector down to 16 bytes, cutting index GPU memory by 4–20× (~36–214 MiB vs. ~790–812 MiB) and pushing multi-million QPS at low `nprobe` (cuVS IVF-PQ hits **3.38M QPS** at batch 1,024, `nprobe=1`). However, when returning top-10 directly from compressed codes, recall flattens out well before 100%: going from `nprobe=32` to `nprobe=64` barely moves recall (**~56.5%** for IVF-PQ, **~53.0%** for cuVS 1-bit IVF-RaBitQ, and **~35%** for Faiss CPU). At that point, quantization error — not missed clusters — is the bottleneck. Reaching 95–99%+ recall with these indexes requires retrieving a larger candidate set and re-scoring it against uncompressed `float32` vectors.

### 5. Impact of search-mode and kernel selection parameters

- Switching cuVS IVF-RaBitQ from `QUANT4` to `LUT16` (both runs are kept in [benchmark.csv](benchmark.csv)) gave **1.55×–2.00× higher QPS** on batched queries at the exact same ~53% recall.
- For CAGRA, cuVS's `AUTO` search mode dispatches a different kernel at batch 1,024, so keeping recall at ~99.5% required raising `max_iterations` from `26` (batches 1–256) to `72` (batch 1,024).

## Benchmarking mindset

A few habits baked into [benchmark.py](benchmark.py) to keep results honest:

- **Compare at matched measured recall, never matched `nprobe`.** Even with the same `nlist=1024` and `nprobe`, classic Faiss, cuVS, and Faiss CPU train different centroids/quantizers and land at different recalls.
- **Measure recall at the exact batch size you time.** GPU libraries switch kernels based on batch size; padding/overlapping the last slice ensures recall reflects the same kernel that gets timed.
- **One fresh process per `(backend, index)`.** Prevents CUDA contexts, RMM pools, and fragmented memory from leaking across measurements.
- **Time host-to-host and track p95.** Queries start on CPU and results come back to CPU; transfers, syncs, and allocator stalls show up in p95 long before they move mean QPS.

## Reproduce

Requires Linux x86-64, Bash, `uv`, `curl`, a C++20 compiler (`g++`), and an NVIDIA B300.

```bash
# 1. Build the locked Conda/uv environment and compile C++ helpers (cpp/)
./setup-env.sh

# 2. Download SIFT1M (~525 MB) and verify checksum
curl -fL --retry 2 https://ann-benchmarks.com/sift-128-euclidean.hdf5 -o sift-128-euclidean.hdf5
echo 'dd6f0a6ed6b7ebb8934680f861a33ed01ff33991eaee4fd60914d854a0ca5984  sift-128-euclidean.hdf5' | sha256sum -c -

# 3. Run the benchmark on one B300 (replace 7 with your GPU index)
CUDA_VISIBLE_DEVICES=7 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 \
    uv run --locked python benchmark.py

# 4. Regenerate SVGs and interactive HTML in docs/plots/ (requires Chrome/Chromium)
uv run plot_benchmark.py
```

Full index settings and CSV schema are in [benchmark.py](benchmark.py) and [benchmark.csv](benchmark.csv).
