#include "common/cuda_backend.hpp"

#include <cuda_runtime.h>
#include <thrust/device_vector.h>
#include <thrust/host_vector.h>
#include <thrust/sort.h>

#include <cmath>
#include <cstdint>
#include <vector>

namespace adaptive_lio
{
namespace cuda_backend
{
namespace
{

struct KeyPoint
{
    long long x;
    long long y;
    long long z;
    int index;
    PointXYZI point;
};

struct KeyLess
{
    __host__ __device__ bool operator()(const KeyPoint &a, const KeyPoint &b) const
    {
        if (a.x != b.x)
            return a.x < b.x;
        if (a.y != b.y)
            return a.y < b.y;
        return a.z < b.z;
    }
};

__host__ __device__ inline bool sameVoxel(const KeyPoint &a, const KeyPoint &b)
{
    return a.x == b.x && a.y == b.y && a.z == b.z;
}

__global__ void makeVoxelKeysKernel(const PointXYZI *input, KeyPoint *keyed,
                                    int count, float inv_leaf)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count)
        return;

    PointXYZI pt = input[idx];
    if (!isfinite(pt.x) || !isfinite(pt.y) || !isfinite(pt.z))
    {
        keyed[idx].x = 9223372036854775807LL;
        keyed[idx].y = 9223372036854775807LL;
        keyed[idx].z = 9223372036854775807LL;
        keyed[idx].index = idx;
        keyed[idx].point = {NAN, NAN, NAN, 0.0f};
        return;
    }

    keyed[idx].x = static_cast<long long>(floorf(pt.x * inv_leaf));
    keyed[idx].y = static_cast<long long>(floorf(pt.y * inv_leaf));
    keyed[idx].z = static_cast<long long>(floorf(pt.z * inv_leaf));
    keyed[idx].index = idx;
    keyed[idx].point = pt;
}

__device__ inline void normalizeQuat(double &w, double &x, double &y, double &z)
{
    double n = sqrt(w * w + x * x + y * y + z * z);
    if (n <= 0.0)
    {
        w = 1.0;
        x = 0.0;
        y = 0.0;
        z = 0.0;
        return;
    }
    w /= n;
    x /= n;
    y /= n;
    z /= n;
}

__device__ inline void slerpQuat(const TransformParams &params, double alpha,
                                 double &w, double &x, double &y, double &z)
{
    double bw = params.begin_q_w;
    double bx = params.begin_q_x;
    double by = params.begin_q_y;
    double bz = params.begin_q_z;
    double ew = params.end_q_w;
    double ex = params.end_q_x;
    double ey = params.end_q_y;
    double ez = params.end_q_z;

    double dot = bw * ew + bx * ex + by * ey + bz * ez;
    if (dot < 0.0)
    {
        dot = -dot;
        ew = -ew;
        ex = -ex;
        ey = -ey;
        ez = -ez;
    }

    if (dot > 0.9995)
    {
        w = bw + alpha * (ew - bw);
        x = bx + alpha * (ex - bx);
        y = by + alpha * (ey - by);
        z = bz + alpha * (ez - bz);
        normalizeQuat(w, x, y, z);
        return;
    }

    double theta_0 = acos(dot);
    double theta = theta_0 * alpha;
    double sin_theta = sin(theta);
    double sin_theta_0 = sin(theta_0);
    double s0 = cos(theta) - dot * sin_theta / sin_theta_0;
    double s1 = sin_theta / sin_theta_0;

    w = s0 * bw + s1 * ew;
    x = s0 * bx + s1 * ex;
    y = s0 * by + s1 * ey;
    z = s0 * bz + s1 * ez;
    normalizeQuat(w, x, y, z);
}

__device__ inline void rotateByQuat(double w, double x, double y, double z,
                                    double vx, double vy, double vz,
                                    double &rx, double &ry, double &rz)
{
    double tx = 2.0 * (y * vz - z * vy);
    double ty = 2.0 * (z * vx - x * vz);
    double tz = 2.0 * (x * vy - y * vx);
    rx = vx + w * tx + (y * tz - z * ty);
    ry = vy + w * ty + (z * tx - x * tz);
    rz = vz + w * tz + (x * ty - y * tx);
}

__global__ void transformPointsKernel(TransformPoint *points, int count,
                                      TransformParams params)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count)
        return;

    TransformPoint &pt = points[idx];

    double lx = params.r_imu_lidar[0] * pt.raw_x + params.r_imu_lidar[1] * pt.raw_y +
                params.r_imu_lidar[2] * pt.raw_z + params.t_imu_lidar[0];
    double ly = params.r_imu_lidar[3] * pt.raw_x + params.r_imu_lidar[4] * pt.raw_y +
                params.r_imu_lidar[5] * pt.raw_z + params.t_imu_lidar[1];
    double lz = params.r_imu_lidar[6] * pt.raw_x + params.r_imu_lidar[7] * pt.raw_y +
                params.r_imu_lidar[8] * pt.raw_z + params.t_imu_lidar[2];

    double qw = params.end_q_w;
    double qx = params.end_q_x;
    double qy = params.end_q_y;
    double qz = params.end_q_z;
    double tx = params.end_t[0];
    double ty = params.end_t[1];
    double tz = params.end_t[2];

    if (params.use_ct)
    {
        double alpha = pt.alpha_time;
        slerpQuat(params, alpha, qw, qx, qy, qz);
        tx = (1.0 - alpha) * params.begin_t[0] + alpha * params.end_t[0];
        ty = (1.0 - alpha) * params.begin_t[1] + alpha * params.end_t[1];
        tz = (1.0 - alpha) * params.begin_t[2] + alpha * params.end_t[2];
    }

    double wx, wy, wz;
    rotateByQuat(qw, qx, qy, qz, lx, ly, lz, wx, wy, wz);
    pt.point_x = wx + tx;
    pt.point_y = wy + ty;
    pt.point_z = wz + tz;
}

} // namespace

bool cudaRuntimeAvailableImpl()
{
    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    return err == cudaSuccess && count > 0;
}

bool cudaVoxelDownsampleImpl(const PointXYZI *input, std::size_t input_size,
                             std::vector<PointXYZI> &output, float leaf_size)
{
    if (!input || input_size == 0 || leaf_size <= 0.0f)
        return false;

    try
    {
        thrust::device_vector<PointXYZI> d_input(input, input + input_size);
        thrust::device_vector<KeyPoint> d_keyed(input_size);

        const int threads = 256;
        const int blocks = static_cast<int>((input_size + threads - 1) / threads);
        makeVoxelKeysKernel<<<blocks, threads>>>(
            thrust::raw_pointer_cast(d_input.data()),
            thrust::raw_pointer_cast(d_keyed.data()),
            static_cast<int>(input_size), 1.0f / leaf_size);
        if (cudaGetLastError() != cudaSuccess)
            return false;
        cudaDeviceSynchronize();

        thrust::sort(d_keyed.begin(), d_keyed.end(), KeyLess());
        thrust::host_vector<KeyPoint> h_keyed = d_keyed;

        output.clear();
        output.reserve(input_size / 4);

        bool have_key = false;
        KeyPoint last_key{};
        for (const auto &item : h_keyed)
        {
            if (!std::isfinite(item.point.x) || !std::isfinite(item.point.y) || !std::isfinite(item.point.z))
                continue;
            if (!have_key || !sameVoxel(item, last_key))
            {
                output.push_back(item.point);
                last_key = item;
                have_key = true;
            }
        }
        return true;
    }
    catch (...)
    {
        output.clear();
        return false;
    }
}

bool cudaVoxelDownsampleIndicesImpl(const PointXYZI *input, std::size_t input_size,
                                    std::vector<int> &indices, float leaf_size)
{
    if (!input || input_size == 0 || leaf_size <= 0.0f)
        return false;

    try
    {
        thrust::device_vector<PointXYZI> d_input(input, input + input_size);
        thrust::device_vector<KeyPoint> d_keyed(input_size);

        const int threads = 256;
        const int blocks = static_cast<int>((input_size + threads - 1) / threads);
        makeVoxelKeysKernel<<<blocks, threads>>>(
            thrust::raw_pointer_cast(d_input.data()),
            thrust::raw_pointer_cast(d_keyed.data()),
            static_cast<int>(input_size), 1.0f / leaf_size);
        if (cudaGetLastError() != cudaSuccess)
            return false;
        cudaDeviceSynchronize();

        thrust::sort(d_keyed.begin(), d_keyed.end(), KeyLess());
        thrust::host_vector<KeyPoint> h_keyed = d_keyed;

        indices.clear();
        indices.reserve(input_size / 4);

        bool have_key = false;
        KeyPoint last_key{};
        for (const auto &item : h_keyed)
        {
            if (!std::isfinite(item.point.x) || !std::isfinite(item.point.y) || !std::isfinite(item.point.z))
                continue;
            if (!have_key || !sameVoxel(item, last_key))
            {
                indices.push_back(item.index);
                last_key = item;
                have_key = true;
            }
        }
        return true;
    }
    catch (...)
    {
        indices.clear();
        return false;
    }
}

bool cudaTransformPointsImpl(TransformPoint *points, std::size_t point_size,
                             const TransformParams &params)
{
    if (!points || point_size == 0)
        return false;

    try
    {
        thrust::device_vector<TransformPoint> d_points(points, points + point_size);
        const int threads = 256;
        const int blocks = static_cast<int>((point_size + threads - 1) / threads);
        transformPointsKernel<<<blocks, threads>>>(
            thrust::raw_pointer_cast(d_points.data()),
            static_cast<int>(point_size), params);
        if (cudaGetLastError() != cudaSuccess)
            return false;
        cudaDeviceSynchronize();
        thrust::copy(d_points.begin(), d_points.end(), points);
        return true;
    }
    catch (...)
    {
        return false;
    }
}

} // namespace cuda_backend
} // namespace adaptive_lio
