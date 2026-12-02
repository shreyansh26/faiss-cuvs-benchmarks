# GPU vector search on one NVIDIA B300

This benchmark compares classic GPU Faiss and cuVS-backed Faiss on SIFT1M. Both backends use the same Faiss binary, the same one million 128-dimensional vectors, and the same 10,000 queries. The runner measures the cost of building each index and the latency, throughput, recall@10, and GPU memory of searching it. [Benchmark code](benchmark.py) · [Single-B300 results with pooled cuVS](benchmark.csv)

## Quick start

Run the commands from the project root on Linux x86-64 with Bash, `uv`, `curl`, a C++20 compiler (`g++` by default), and an NVIDIA B300 visible to `nvidia-smi`. The recorded run used driver 580.159.03 and uv 0.11.26.

**1. Create the locked environment.**

```bash
./setup-env.sh
```

The benchmark runs through **uv**. The setup script downloads micromamba locally to install the Conda build of GPU Faiss with cuVS and its native libraries in `.native/`. It compiles the allocator and cuVS IVF-RaBitQ helpers against that prefix, creates `.venv/` with the prefix’s Python, runs `uv sync --locked`, and checks that Faiss has cuVS enabled. You can rerun the script in an existing checkout. [Setup script](setup-env.sh)

| Project files | What they pin |
|---|---|
| [.python-version](.python-version) and [native-linux-64.lock](native-linux-64.lock) | Python 3.12.16 and the exact Linux builds of Faiss 1.16.0, libcuvs 26.10.00, and their native dependencies, with SHA-256 hashes. |
| [pyproject.toml](pyproject.toml) and [uv.lock](uv.lock) | The Python dependencies, including NumPy, h5py, and the nvitop monitoring tools. |

**2. Download SIFT1M once and verify the checksum.** The HDF5 file is about 525 MB.

```bash
if [ ! -f sift-128-euclidean.hdf5 ]; then
    curl -fL --retry 2 https://ann-benchmarks.com/sift-128-euclidean.hdf5 -o sift-128-euclidean.hdf5
fi
echo 'dd6f0a6ed6b7ebb8934680f861a33ed01ff33991eaee4fd60914d854a0ca5984  sift-128-euclidean.hdf5' | sha256sum -c -
```

**3. Select one B300 and run the benchmark.** Replace `7` with the device number for your B300.

```bash
nvidia-smi -L
CUDA_VISIBLE_DEVICES=7 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 \
    uv run --locked python benchmark.py
```

A completed run appends **112 rows** to `benchmark.csv`, including 32 rows each for IVF-PQ and one-bit IVF-RaBitQ. All rows from a run share one UTC timestamp. Each backend/index pair gets a fresh process and one index build, which serves every search configuration for that pair. [Benchmark results](benchmark.csv)

After each cuVS build and before the first search, the runner installs a process-local RMM pool per GPU and routes both RAFT workspaces through it. Each pool initially reserves 256 MiB and can grow as needed. The after-search memory column includes retained pool memory. [Allocator helper](rmm_pool.cpp)

## What gets compared

Each index searches for the ten nearest vectors by squared L2 distance. Query batches contain 1, 32, 256, or 1,024 vectors.

| Index | Backends | Build and search settings |
|---|---|---|
| Flat | Classic, cuVS | Exact search over the full database. |
| IVF-Flat | Classic, cuVS | 1,024 lists. Search 1, 8, 32, or 64 lists per query. cuVS also runs at 66 probes for the comparison near 99.5% recall. |
| IVF-PQ | Classic, cuVS | 1,024 lists and 16 subquantizers with 8 bits each. Same probe sweep through 64. |
| IVF-RaBitQ | Faiss CPU, cuVS | 1,024 lists, one bit per dimension, and the same probe sweep through 64. cuVS searches use `LUT16`. |
| CAGRA | cuVS | Graph search with 64 outgoing links per stored vector. Search depth 96, with an iteration cap of 26 for batches up to 256 and 72 for batch 1,024. |

Faiss-based IVF indexes train on the same 100,000 base vectors, sampled without replacement with seed 2026. Native cuVS IVF-RaBitQ builds from the full dataset and selects its own training sample. The CPU benchmark uses Faiss `IVF1024,RaBitQ` with the OpenMP thread count set in the command above. cuVS IVF-RaBitQ search timings include copying queries to the GPU and results back to the host.

**How CAGRA uses IVF-PQ.** During construction, each of the one million stored vectors takes a turn as a query. IVF-PQ finds other vectors likely to be close to it. Their IDs are candidate links for the graph. The builder forms an initial graph with 128 outgoing links per vector, then optimizes it to 64. When a new query arrives, CAGRA follows those links to find its nearest matches. The benchmark counts the IVF-PQ work in CAGRA’s build time and measures graph search for its retrieval QPS. The search settings were calibrated on the SIFT1M queries for approximately 99.5% recall@10. [NVIDIA CAGRA guide](https://docs.nvidia.com/cuvs/user-guide/api-guides/indexing-guide/cagra)

## Search throughput and latency

Each figure compares all nine backend/index combinations in the latest complete SIFT1M run at generation time. Both plots use measured recall@10 on the horizontal axis. Throughput and p95 batch latency use log scales with the same limits across batch sizes. At batch 1, batch latency is single-query latency.

[Explore the interactive plots on GitHub Pages](https://shreyansh26.github.io/faiss-cuvs-benchmarks/)

### Batch size 1

![Throughput and p95 latency vs. recall@10 for all nine series at batch size 1](docs/batch-1.svg)

### Batch size 1,024

![Throughput and p95 latency vs. recall@10 for all nine series at batch size 1,024](docs/batch-1024.svg)

<details>
<summary>Batch size 32</summary>

![Throughput and p95 latency vs. recall@10 for all nine series at batch size 32](docs/batch-32.svg)

</details>

<details>
<summary>Batch size 256</summary>

![Throughput and p95 latency vs. recall@10 for all nine series at batch size 256](docs/batch-256.svg)

</details>

With Chrome or Chromium installed, run `uv run plot_benchmark.py` to regenerate all four SVGs and the interactive page in `docs/` from [benchmark.csv](benchmark.csv). Open `docs/index.html` in a browser for local exploration.

## Results at matched recall

For a comparison near 99.5% recall, select classic IVF-Flat at 64 probes, cuVS IVF-Flat at 66 probes, and CAGRA at the same batch size from a single completed run. Check each row’s `recall_at_10` before comparing throughput.

At batch **1,024**, CAGRA delivered **1,001,700 queries/s** at 99.511% recall. cuVS IVF-Flat delivered 242,567 queries/s at 99.504% recall. These measurements are from the B300 device 7 run with `run_started_utc` beginning `2026-12-02T18:42:58`. [Raw measurements](benchmark.csv)

| Backend and index | Build (s) | Recall@10 | Queries/s | Batch p50 (ms) | GPU after search (MiB) |
|---|---:|---:|---:|---:|---:|
| Classic IVF-Flat, 64 probes | 2.70 | 99.506% | 109,084 | 9.17 | 3,030 |
| cuVS IVF-Flat, 66 probes | 0.65 | 99.504% | 242,567 | 4.21 | 3,264 |
| cuVS CAGRA | 81.63 | 99.511% | 1,001,700 | 1.00 | 3,316 |

Batch size matters. In two earlier runs, single-query median latency overlapped for CAGRA (0.292–0.312 ms) and cuVS IVF-Flat (0.285–0.318 ms). At batch 1,024, CAGRA delivered 5.06–5.22× the throughput of cuVS IVF-Flat in those runs. [First comparison](archive/b300-cagra-ivf.csv) · [Independent repeat](archive/b300-cagra-ivf-repeat.csv)

## Reading the CSV

Compare rows at the same batch size and similar **measured recall**. A row represents one search setting. Build measurements repeat across all rows that use the same index build.

The cuVS IVF-RaBitQ rows with `run_started_utc` beginning `2026-12-02T18:55:38` used `QUANT4`. The full rerun beginning `2026-12-02T19:15:42` used `LUT16`. [Benchmark results](benchmark.csv)

| Columns | Interpretation |
|---|---|
| `run_started_utc`, `dataset`, `faiss_version`, `gpu_model`, `gpu_uuid`, `cuda_visible_devices` | Identify the run, software, and physical GPU. |
| `backend`, `index`, `batch_size`, `nprobe`, `itopk_size`, `max_iterations` | Identify the search configuration. Empty settings do not apply to that index. |
| `index_creation_s` | Wall-clock seconds to construct and populate the index, including training or graph construction, base-vector transfer, and final GPU synchronization. Timing starts after data loading and GPU resource initialization. |
| `retrieval_qps`, `batch_latency_p50_ms`, `batch_latency_p95_ms` | Five warm-up calls precede 100 measured calls with deterministic query offsets. QPS is total queried vectors divided by total search-call time. Latencies are milliseconds per batch, from host inputs to host results, including transfers. |
| `recall_at_10` | Fraction from 0 to 1 of the ten reference IDs recovered, measured separately over all 10,000 queries at the row’s batch size. Ties at the tenth distance can give exact search a slightly different valid ID. |
| `gpu_before_build_mib`, `gpu_after_build_mib`, `gpu_after_search_mib` | Resident GPU memory for the benchmark PID, sampled after resource initialization, after the synchronized build, and after the timed searches. Values include CUDA context and retained buffers. Transient peaks can be higher. GPU fields are empty on `faiss-cpu` rows. |

For the build’s incremental GPU footprint, subtract `gpu_before_build_mib` from `gpu_after_build_mib`. For example, the CAGRA build above went from 2,218 to 3,028 MiB, an increase of 810 MiB. Its process held 3,316 MiB after the batch-1,024 searches.

Earlier one- and two-GPU sweeps are available in the archive. The two-GPU runs replicated the full index and split each query batch across devices. Those CSVs used a separate timing format and did not record memory. [Archived measurements](archive/)
