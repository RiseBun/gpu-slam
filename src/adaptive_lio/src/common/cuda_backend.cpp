#include "common/cuda_backend.hpp"

#include <atomic>

namespace adaptive_lio
{
namespace cuda_backend
{

#ifdef ADAPTIVE_LIO_USE_CUDA
bool cudaRuntimeAvailableImpl();
bool cudaVoxelDownsampleImpl(const PointXYZI *input, std::size_t input_size,
                             std::vector<PointXYZI> &output, float leaf_size);
bool cudaVoxelDownsampleIndicesImpl(const PointXYZI *input, std::size_t input_size,
                                    std::vector<int> &indices, float leaf_size);
bool cudaTransformPointsImpl(TransformPoint *points, std::size_t point_size,
                             const TransformParams &params);
#endif

namespace
{
std::atomic<bool> g_prefer_cuda{false};
std::atomic<bool> g_voxel_downsample{false};
std::atomic<bool> g_point_transform{false};
} // namespace

void configure(bool prefer_cuda, bool voxel_downsample, bool point_transform)
{
    g_prefer_cuda.store(prefer_cuda);
    g_voxel_downsample.store(voxel_downsample);
    g_point_transform.store(point_transform);
}

bool compiledWithCuda()
{
#ifdef ADAPTIVE_LIO_USE_CUDA
    return true;
#else
    return false;
#endif
}

bool runtimeAvailable()
{
#ifdef ADAPTIVE_LIO_USE_CUDA
    return cudaRuntimeAvailableImpl();
#else
    return false;
#endif
}

bool useVoxelDownsample()
{
    return g_prefer_cuda.load() && g_voxel_downsample.load() && runtimeAvailable();
}

bool usePointTransform()
{
    return g_prefer_cuda.load() && g_point_transform.load() && runtimeAvailable();
}

bool voxelDownsample(const std::vector<PointXYZI> &input,
                     std::vector<PointXYZI> &output,
                     float leaf_size)
{
    if (!useVoxelDownsample() || input.empty() || leaf_size <= 0.0f)
        return false;

#ifdef ADAPTIVE_LIO_USE_CUDA
    return cudaVoxelDownsampleImpl(input.data(), input.size(), output, leaf_size);
#else
    (void)input;
    (void)output;
    (void)leaf_size;
    return false;
#endif
}

bool voxelDownsampleIndices(const std::vector<PointXYZI> &input,
                            std::vector<int> &indices,
                            float leaf_size)
{
    if (!useVoxelDownsample() || input.empty() || leaf_size <= 0.0f)
        return false;

#ifdef ADAPTIVE_LIO_USE_CUDA
    return cudaVoxelDownsampleIndicesImpl(input.data(), input.size(), indices, leaf_size);
#else
    (void)input;
    (void)indices;
    (void)leaf_size;
    return false;
#endif
}

bool transformPoints(std::vector<TransformPoint> &points,
                     const TransformParams &params)
{
    if (!usePointTransform() || points.empty())
        return false;

#ifdef ADAPTIVE_LIO_USE_CUDA
    return cudaTransformPointsImpl(points.data(), points.size(), params);
#else
    (void)points;
    (void)params;
    return false;
#endif
}

} // namespace cuda_backend
} // namespace adaptive_lio
