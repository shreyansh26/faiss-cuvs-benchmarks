"""Benchmark classic and cuVS-backed GPU Faiss on ANN-Benchmarks SIFT1M."""

import argparse
import csv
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


def make_index(kind, cuvs, device, resource):
    if kind == "cagra":
        config = faiss.GpuIndexCagraConfig()
    elif kind == "flat":
        config = faiss.GpuIndexFlatConfig()
    elif kind == "ivf-flat":
        config = faiss.GpuIndexIVFFlatConfig()
    else:
        config = faiss.GpuIndexIVFPQConfig()
    config.device = device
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


def measure(kind, cuvs, resources, base, train, queries, truth, matched=False, history=False):
    if history:
        uuid, model, before_mib = gpu_process_memory()
    start = perf_counter()
    indexes = [make_index(kind, cuvs, d, r) for d, r in enumerate(resources)]
    if len(indexes) == 1:
        index = indexes[0]
    else:
        index = faiss.IndexReplicas(128, True)
        for child in indexes:
            index.addIndex(child)

    if not history:
        start = perf_counter()  # Historical CSVs time training and population only.
    if kind == "cagra":
        dataset = faiss.Dataset.makeDevicePadded(resources[0], faiss.Dataset.viewHost(base), 0)
        index.train(dataset)
        assert index.isSearchReady()
    else:
        if kind != "flat":
            index.train(train)
        index.add(base)
    for device, resource in enumerate(resources):
        resource.getResources().syncDefaultStream(device)
    build_s = perf_counter() - start
    if history:
        after_build_mib = gpu_process_memory()[2]
    assert all(child.ntotal == len(base) for child in indexes)

    probes = [None]
    if kind.startswith("ivf-"):
        probes = [1, 8, 32, 64]
        if matched:
            probes = [66 if cuvs else 64]
        elif history and kind == "ivf-flat" and cuvs:
            probes.append(66)
    for nprobe in probes:
        if nprobe is not None:
            faiss.GpuParameterSpace().set_index_parameter(index, "nprobe", nprobe)
            assert all(child.nprobe == nprobe for child in indexes)
        params = faiss.SearchParametersCagra() if kind == "cagra" else None
        if not (matched or history):
            recall = recall_at_10(index, queries, truth, 256, params)
            assert kind != "flat" or recall > 0.99, recall

        for batch in (1, 32, 256, 1024):
            if matched or history:
                if params is not None:
                    params.itopk_size = 96
                    # Auto selects a different search kernel for the large batch.
                    params.max_iterations = 72 if batch == 1024 else 26
                recall = recall_at_10(index, queries, truth, batch, params)
                if kind == "flat":
                    assert recall > 0.99, recall
                if (matched or kind == "cagra") and abs(recall - 0.995) > 0.001:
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
            row = [os.environ["CUDA_VISIBLE_DEVICES"], "cuvs" if cuvs else "classic",
                   kind, nprobe, batch, build_s, recall, batch * len(samples) / sum(samples),
                   p50, p95]
            if matched or history:
                row.extend([params.itopk_size, params.max_iterations] if params else [None, None])
            if history:
                row.extend([uuid, model, before_mib, after_build_mib, gpu_process_memory()[2]])
            yield row
    print(f"Finished {kind} (use_cuvs={cuvs}), build {build_s:.2f}s", flush=True)


def load_inputs():
    with h5py.File("sift-128-euclidean.hdf5") as data:
        base = data["train"][:]
        queries = data["test"][:]
        truth = data["neighbors"][:, :10]
    assert base.shape == (1_000_000, 128) and queries.shape == (10_000, 128)
    train = base[np.random.default_rng(2026).choice(len(base), 100_000, replace=False)]
    resources = [faiss.StandardGpuResources() for _ in range(faiss.get_num_gpus())]
    for device, resource in enumerate(resources):
        resource.getResources().initializeForDevice(device)
    return resources, base, train, queries, truth


def measure_one(pair):
    return list(measure(*pair, *load_inputs(), history=True))


def append_run():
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
    writer = csv.writer(data)
    # A fresh CUDA process for each build keeps allocator caches out of the next baseline.
    with multiprocessing.get_context("spawn").Pool(1, maxtasksperchild=1) as pool:
        for rows in pool.imap(measure_one, pairs):
            for row in rows:
                writer.writerow([run_started_utc, "SIFT1M", faiss.__version__, *row])
    path = Path(__file__).with_name("b300-results.csv")
    with path.open("a+", newline="") as output:
        fcntl.flock(output, fcntl.LOCK_EX)
        output.seek(0)
        header = next(csv.reader(output), None)
        if header is None:
            csv.writer(output).writerow(columns)
        elif header != columns:
            raise ValueError(f"Unexpected CSV header in {path}")
        output.write(data.getvalue())
        output.flush()
    print(f"Appended {run_started_utc} to {path}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", nargs="?", help="optional new legacy CSV; default: append a full B300 run")
    parser.add_argument("--matched-recall", action="store_true",
                        help="compare CAGRA and both IVF-Flat backends near 99.5%% recall on one GPU")
    args = parser.parse_args()
    if not os.getenv("CUDA_VISIBLE_DEVICES") or not faiss.get_num_gpus():
        parser.error("select available GPUs with CUDA_VISIBLE_DEVICES")
    if "NVIDIA_CUVS" not in faiss.get_compile_options():
        parser.error("install a cuVS-enabled Faiss build")
    if args.matched_recall and faiss.get_num_gpus() != 1:
        parser.error("--matched-recall requires one visible GPU")
    if args.output is None:
        if faiss.get_num_gpus() != 1 or args.matched_recall:
            parser.error("the maintained CSV requires one visible B300 and no other options")
        append_run()
        return

    inputs = load_inputs()
    with open(args.output, "x", newline="", buffering=1) as output:
        writer = csv.writer(output)
        writer.writerow(["devices", "backend", "index", "nprobe", "batch", "build_s",
                         "recall_at_10", "qps", "p50_ms", "p95_ms"]
                        + (["itopk_size", "max_iterations"] if args.matched_recall else []))
        if args.matched_recall:
            for kind, cuvs in [("ivf-flat", False), ("ivf-flat", True), ("cagra", True)]:
                writer.writerows(measure(kind, cuvs, *inputs, matched=True))
            return
        for kind in ("flat", "ivf-flat", "ivf-pq"):
            for cuvs in ((True, False) if kind == "ivf-flat" else (False, True)):
                writer.writerows(measure(kind, cuvs, *inputs))


if __name__ == "__main__":
    main()
