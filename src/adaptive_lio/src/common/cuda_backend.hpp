#ifndef ADAPTIVE_LIO_CUDA_BACKEND_HPP_
#define ADAPTIVE_LIO_CUDA_BACKEND_HPP_

#include <cstddef>
#include <vector>

namespace adaptive_lio
{
namespace cuda_backend
{

struct PointXYZI
{
    float x = 0.0f;
    float y = 0.0f;
    float z = 0.0f;
    float intensity = 0.0f;
};

struct TransformPoint
{
    double raw_x = 0.0;
    double raw_y = 0.0;
    double raw_z = 0.0;
    double alpha_time = 0.0;
    double point_x = 0.0;
    double point_y = 0.0;
    double point_z = 0.0;
};

struct TransformParams
{
    double begin_q_w = 1.0;
    double begin_q_x = 0.0;
    double begin_q_y = 0.0;
    double begin_q_z = 0.0;

    double end_q_w = 1.0;
    double end_q_x = 0.0;
    double end_q_y = 0.0;
    double end_q_z = 0.0;

    double begin_t[3] = {0.0, 0.0, 0.0};
    double end_t[3] = {0.0, 0.0, 0.0};
    double r_imu_lidar[9] = {1.0, 0.0, 0.0,
                             0.0, 1.0, 0.0,
                             0.0, 0.0, 1.0};
    double t_imu_lidar[3] = {0.0, 0.0, 0.0};
    bool use_ct = false;
};

void configure(bool prefer_cuda, bool voxel_downsample, bool point_transform);
bool compiledWithCuda();
bool runtimeAvailable();
bool useVoxelDownsample();
bool usePointTransform();

bool voxelDownsample(const std::vector<PointXYZI> &input,
                     std::vector<PointXYZI> &output,
                     float leaf_size);

bool voxelDownsampleIndices(const std::vector<PointXYZI> &input,
                            std::vector<int> &indices,
                            float leaf_size);

bool transformPoints(std::vector<TransformPoint> &points,
                     const TransformParams &params);

} // namespace cuda_backend
} // namespace adaptive_lio

#endif // ADAPTIVE_LIO_CUDA_BACKEND_HPP_
