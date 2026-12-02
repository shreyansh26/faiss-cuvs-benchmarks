#include <cstdio>
#include <exception>
#include <stdexcept>
#include <cuvs/neighbors/ivf_rabitq.hpp>
#include <faiss/gpu/StandardGpuResources.h>
#include <raft/util/cuda_rt_essentials.hpp>
#include <rmm/device_uvector.hpp>

namespace rabitq = cuvs::neighbors::ivf_rabitq;

extern "C" rabitq::index<int64_t>* build_rabitq(
    faiss::gpu::StandardGpuResources* resource, const float* base, int64_t rows, int64_t dim) {
    try {
        auto& handle = resource->getRaftHandle(0);
        rabitq::index_params params;
        params.n_lists = 1024;
        params.bits_per_dim = 1;
        auto dataset = raft::make_host_matrix_view(base, rows, dim);
        auto index = rabitq::build(handle, params, dataset);
        handle.sync_stream();
        if (index.size() != rows) {
            throw std::runtime_error("IVF-RaBitQ did not index the entire dataset");
        }
        return new rabitq::index<int64_t>(std::move(index));
    } catch (const std::exception& error) {
        std::fprintf(stderr, "cuVS IVF-RaBitQ build: %s\n", error.what());
        return nullptr;
    }
}

extern "C" int search_rabitq(
    faiss::gpu::StandardGpuResources* resource, rabitq::index<int64_t>* index,
    int nprobe, const float* queries, int64_t rows, int64_t k, float* distances, int64_t* ids) {
    try {
        auto& handle = resource->getRaftHandle(0);
        auto stream = handle.get_stream();
        const auto dim = static_cast<int64_t>(index->dim());
        rmm::device_uvector<float> query_buf(rows * dim, stream);
        rmm::device_uvector<float> distance_buf(rows * k, stream);
        rmm::device_uvector<int64_t> id_buf(rows * k, stream);
        RAFT_CUDA_TRY(cudaMemcpyAsync(query_buf.data(), queries, query_buf.size() * sizeof(float),
                                     cudaMemcpyHostToDevice, stream.get()));
        rabitq::search_params params;
        params.n_probes = nprobe;
        params.mode = rabitq::search_mode::LUT16;
        rabitq::search(handle, params, *index,
                       raft::make_device_matrix_view<const float>(query_buf.data(), rows, dim),
                       raft::make_device_matrix_view(id_buf.data(), rows, k),
                       raft::make_device_matrix_view(distance_buf.data(), rows, k));
        RAFT_CUDA_TRY(cudaMemcpyAsync(distances, distance_buf.data(), distance_buf.size() * sizeof(float),
                                     cudaMemcpyDeviceToHost, stream.get()));
        RAFT_CUDA_TRY(cudaMemcpyAsync(ids, id_buf.data(), id_buf.size() * sizeof(int64_t),
                                     cudaMemcpyDeviceToHost, stream.get()));
        handle.sync_stream();
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "cuVS IVF-RaBitQ search: %s\n", error.what());
        return 1;
    }
}

extern "C" void free_rabitq(rabitq::index<int64_t>* index) {
    delete index;
}
