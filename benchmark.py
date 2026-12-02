"""Benchmark classic and cuVS-backed GPU Faiss on SIFT1M and append one B300 run to benchmark.csv."""

import argparse
import csv
import ctypes
import fcntl
import io
import multiprocessing
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

import faiss
import h5py
import numpy as np


def make_index(kind, cuvs, resource):
    if kind == "cagra":
        config = faiss.GpuIndexCagraConfig()
    elif kind == "flat":
        config = faiss.GpuIndexFlatConfig()
    elif kind == "ivf-flat":
        config = faiss.GpuIndexIVFFlatConfig()
    else:
        config = faiss.GpuIndexIVFPQConfig()
    config.device = 0
    config.use_cuvs = cuvs
    assert faiss.should_use_cuvs(config) == cuvs
    if kind == "cagra":
        return faiss.GpuIndexCagra(resource, 128, faiss.METRIC_L2, config)
    if kind == "flat":
        return faiss.GpuIndexFlatL2(resource, 128, config)
    config.interleavedLayout = cuvs
    if kind == "ivf-flat":
        return faiss.GpuIndexIVFFlat(resource, 128, 1024, faiss.METRIC_L2, config)
    return faiss.GpuIndexIVFPQ(resource, 128, 1024, 16, 8, faiss.METRIC_L2, config)


def recall_at_10(index, queries, truth, batch, params):
    hits = 0
    for offset in range(0, len(queries), batch):
        # Keep the last call full-sized so auto kernel selection sees the same batch.
        start = min(offset, max(0, len(queries) - batch))
        _, found = index.search(queries[start:start + batch], 10, params=params)
        found = found[offset - start:]
        expected = truth[offset:offset + len(found)]
        hits += (expected[:, :, None] == found[:, None, :]).any(axis=2).sum()
    return hits / truth.size


def gpu_process_memory():
    report = subprocess.check_output([
        "nvidia-smi", "--query-compute-apps=pid,gpu_uuid,gpu_name,used_gpu_memory",
        "--format=csv,noheader,nounits",
    ], text=True)
    rows = [row for row in csv.reader(report.splitlines(), skipinitialspace=True)
            if int(row[0]) == os.getpid()]
    if len(rows) != 1 or "B300" not in rows[0][2]:
        raise RuntimeError(f"Expected this process on one B300, found {rows}")
    _, uuid, model, mib = rows[0]
    return uuid, model, int(mib)


def configure_cuvs_pool(resource):
    path = Path(__file__).resolve().parent / ".native/lib/libbenchmark_rmm_pool.so"
    try:
        pool = ctypes.CDLL(str(path), mode=ctypes.RTLD_GLOBAL)
    except OSError as error:
        raise RuntimeError("Cannot load the cuVS workspace pool. Run ./setup-env.sh.") from error
    pool.install_rmm_pool.argtypes = [ctypes.c_void_p, ctypes.c_int]
    if pool.install_rmm_pool(int(resource.this), 0):
        raise RuntimeError("Cannot initialize the cuVS workspace pool on CUDA device 0")


def measure_one(pair):
    kind, cuvs = pair
    resource, base, train, queries, truth = load_inputs()
    uuid, model, before_mib = gpu_process_memory()
    start = perf_counter()
    index = make_index(kind, cuvs, resource)
    if kind == "cagra":
        dataset = faiss.Dataset.makeDevicePadded(resource, faiss.Dataset.viewHost(base), 0)
        index.train(dataset)
        assert index.isSearchReady()
    else:
        if kind != "flat":
            index.train(train)
        index.add(base)
    resource.getResources().syncDefaultStream(0)
    build_s = perf_counter() - start
    after_build_mib = gpu_process_memory()[2]
    assert index.ntotal == len(base)
    if cuvs:
        configure_cuvs_pool(resource)

    probes = [None]
    if kind.startswith("ivf-"):
        probes = [1, 8, 32, 64]
        if kind == "ivf-flat" and cuvs:
            probes.append(66)
    params = faiss.SearchParametersCagra() if kind == "cagra" else None
    if params is not None:
        params.itopk_size = 96
    rows = []
    for nprobe in probes:
        if nprobe is not None:
            faiss.GpuParameterSpace().set_index_parameter(index, "nprobe", nprobe)
            assert index.nprobe == nprobe

        for batch in (1, 32, 256, 1024):
            if params is not None:
                # Auto selects a different search kernel for the large batch.
                params.max_iterations = 72 if batch == 1024 else 26
            recall = recall_at_10(index, queries, truth, batch, params)
            if kind == "flat":
                assert recall > 0.99, recall
            if kind == "cagra" and abs(recall - 0.995) > 0.001:
                raise ValueError(f"{kind}, batch {batch}: recall {recall:.5f} outside target band")
            starts = np.random.default_rng(2026).integers(0, len(queries) - batch + 1, size=105)
            samples = []
            for call, offset in enumerate(starts):
                q = queries[offset:offset + batch]
                start = perf_counter()
                index.search(q, 10, params=params)  # Host results are ready on return.
                elapsed = perf_counter() - start
                if call >= 5:
                    samples.append(elapsed)
            p50, p95 = np.percentile(samples, [50, 95]) * 1000
            rows.append([
                os.environ["CUDA_VISIBLE_DEVICES"], "cuvs" if cuvs else "classic",
                kind, nprobe, batch, build_s, recall, batch * len(samples) / sum(samples), p50, p95,
                params.itopk_size if params else None, params.max_iterations if params else None,
                uuid, model, before_mib, after_build_mib, gpu_process_memory()[2],
            ])
    print(f"Finished {kind} (use_cuvs={cuvs}), build {build_s:.2f}s", flush=True)
    return rows


def load_inputs():
    with h5py.File("sift-128-euclidean.hdf5") as data:
        base = data["train"][:]
        queries = data["test"][:]
        truth = data["neighbors"][:, :10]
    assert base.shape == (1_000_000, 128) and queries.shape == (10_000, 128)
    train = base[np.random.default_rng(2026).choice(len(base), 100_000, replace=False)]
    resource = faiss.StandardGpuResources()
    resource.getResources().initializeForDevice(0)
    return resource, base, train, queries, truth


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    if not os.getenv("CUDA_VISIBLE_DEVICES") or faiss.get_num_gpus() != 1:
        parser.error("select exactly one B300 with CUDA_VISIBLE_DEVICES")
    if "NVIDIA_CUVS" not in faiss.get_compile_options():
        parser.error("install a cuVS-enabled Faiss build")

    run_started_utc = datetime.now(timezone.utc).isoformat(timespec="microseconds")
    pairs = [(kind, cuvs) for kind in ("flat", "ivf-flat", "ivf-pq") for cuvs in (False, True)]
    pairs.append(("cagra", True))
    columns = [
        "run_started_utc", "dataset", "faiss_version", "cuda_visible_devices", "backend", "index",
        "nprobe", "batch_size", "index_creation_s", "recall_at_10", "retrieval_qps",
        "batch_latency_p50_ms", "batch_latency_p95_ms", "itopk_size", "max_iterations",
        "gpu_uuid", "gpu_model", "gpu_before_build_mib", "gpu_after_build_mib",
        "gpu_after_search_mib",
    ]
    data = io.StringIO(newline="")
    writer = csv.writer(data, lineterminator="\n")
    # Each index build gets a fresh CUDA process and allocator.
    with multiprocessing.get_context("spawn").Pool(1, maxtasksperchild=1) as pool:
        for rows in pool.imap(measure_one, pairs):
            for row in rows:
                writer.writerow([run_started_utc, "SIFT1M", faiss.__version__, *row])
    path = Path(__file__).with_name("benchmark.csv")
    with path.open("a+", newline="") as output:
        fcntl.flock(output, fcntl.LOCK_EX)
        output.seek(0)
        header = next(csv.reader(output), None)
        if header is None:
            csv.writer(output, lineterminator="\n").writerow(columns)
        elif header != columns:
            raise ValueError(f"Unexpected CSV header in {path}")
        output.write(data.getvalue())
        output.flush()
    print(f"Appended {run_started_utc} to {path}", flush=True)


if __name__ == "__main__":
    main()
