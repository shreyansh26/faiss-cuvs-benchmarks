"""Reproduce one benchmark configuration, optionally capturing search calls."""
import argparse
import ctypes
import sys
from pathlib import Path
from time import perf_counter

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from benchmark import faiss, load_inputs, make_index, np, recall_at_10


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=("classic", "cuvs"))
    parser.add_argument("--capture", action="store_true")
    pool_mode = parser.add_mutually_exclusive_group()
    pool_mode.add_argument("--rmm-pool", action="store_true")
    pool_mode.add_argument("--compare-pool", action="store_true")
    parser.add_argument("--calls", type=int, default=100)
    args = parser.parse_args()
    if args.calls < 1:
        parser.error("--calls must be positive")

    if args.compare_pool and (args.capture or args.backend != "cuvs"):
        parser.error("--compare-pool requires cuvs and timing without capture")

    resources, base, train, queries, truth = load_inputs()
    assert len(resources) == 1
    index = make_index("ivf-pq", args.backend == "cuvs", 0, resources[0])
    index.train(train)
    index.add(base)
    resources[0].getResources().syncDefaultStream(0)
    faiss.GpuParameterSpace().set_index_parameter(index, "nprobe", 32)
    assert index.ntotal == len(base) and index.nprobe == 32

    if not args.rmm_pool:
        recall_without_pool = measure_search(index, queries, truth, args, pooled=False)
    if args.rmm_pool or args.compare_pool:
        pool = ctypes.CDLL(str(Path(__file__).with_name("rmm_pool.so")), mode=ctypes.RTLD_GLOBAL)
        pool.install_rmm_pool.argtypes = [ctypes.c_void_p]
        assert pool.install_rmm_pool(int(resources[0].this)) == 0
        recall_with_pool = measure_search(index, queries, truth, args, pooled=True)
        if args.compare_pool:
            assert recall_with_pool == recall_without_pool, (recall_without_pool, recall_with_pool)


def measure_search(index, queries, truth, args, pooled):
    batch = 1024
    recall = recall_at_10(index, queries, truth, batch, None)
    starts = np.random.default_rng(2026).integers(0, len(queries) - batch + 1, size=5 + args.calls)
    for offset in starts[:5]:
        index.search(queries[offset:offset + batch], 10)

    if args.capture:
        runtime = ctypes.CDLL(str(Path(__file__).resolve().parents[2] / ".native/lib/libcudart.so"))
        assert runtime.cudaProfilerStart() == 0
    samples = []
    for offset in starts[5:]:
        query = queries[offset:offset + batch]
        start = perf_counter()
        index.search(query, 10)
        samples.append(perf_counter() - start)
    if args.capture:
        assert runtime.cudaProfilerStop() == 0

    p50, p95 = np.percentile(samples, [50, 95]) * 1000
    qps = batch * len(samples) / sum(samples)
    print(f"{args.backend} rmm_pool={pooled} calls={len(samples)} recall@10={recall:.5f} "
          f"qps={qps:.0f} mean_ms={np.mean(samples) * 1000:.4f} p50_ms={p50:.4f} p95_ms={p95:.4f}")
    return recall


if __name__ == "__main__":
    main()
