#include <cstdio>
#include <exception>
#include <faiss/gpu/StandardGpuResources.h>
#include <faiss/gpu/utils/DeviceUtils.h>
#include <raft/core/resource/device_memory_resource.hpp>
#include <rmm/mr/cuda_memory_resource.hpp>
#include <rmm/mr/per_device_resource.hpp>
#include <rmm/mr/pool_memory_resource.hpp>

extern "C" int install_rmm_pool(faiss::gpu::StandardGpuResources* gpu_resources, int device) {
    try {
        const faiss::gpu::DeviceScope scope(device);
        auto& handle = gpu_resources->getRaftHandle(device);
        const auto limit = raft::resource::get_workspace_total_bytes(handle);
        rmm::mr::set_current_device_resource(
            rmm::mr::pool_memory_resource{rmm::mr::cuda_memory_resource{}, 256ULL << 20});
        raft::resource::set_workspace_to_global_resource(handle, limit);
        raft::resource::set_large_workspace_resource(
            handle, raft::mr::device_resource{rmm::mr::get_current_device_resource_ref()});
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
