// torch
#include <ATen/Dispatch.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

// kintera
#include "nasa9_frozen.hpp"

namespace kintera {

template <typename T>
__global__ void nasa9_frozen_kernel(Nasa9Frozen kind, int64_t n, int nsp,
                                    T* out, T const* ivol, T const* temp,
                                    T const* pres, T const* inv_mu,
                                    double const* rows, double const* fz) {
  int64_t i = blockIdx.x * (int64_t)blockDim.x + threadIdx.x;
  if (i >= n) return;
  out[i] = nasa9_frozen_cell(kind, ivol + i * nsp, temp[i], pres[i], nsp,
                             inv_mu, rows, fz);
}

void call_nasa9_frozen_cuda(Nasa9FrozenArgs const& a) {
  c10::cuda::CUDAGuard guard(a.out.device());
  int64_t n = a.out.numel();
  if (n == 0) return;
  int nsp = a.ivol.size(-1);
  constexpr int threads = 128;
  int64_t blocks = (n + threads - 1) / threads;
  auto stream = at::cuda::getCurrentCUDAStream();
  AT_DISPATCH_FLOATING_TYPES(a.out.scalar_type(), "nasa9_frozen_cuda", [&] {
    auto temp = a.temp.data_ptr<scalar_t>();
    nasa9_frozen_kernel<scalar_t><<<blocks, threads, 0, stream>>>(
        a.kind, n, nsp, a.out.data_ptr<scalar_t>(),
        a.ivol.data_ptr<scalar_t>(), temp,
        a.pres.defined() ? a.pres.data_ptr<scalar_t>() : temp,
        a.inv_mu.data_ptr<scalar_t>(), a.rows.data_ptr<double>(),
        a.fz.data_ptr<double>());
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

}  // namespace kintera

namespace at::native {

REGISTER_CUDA_DISPATCH(call_nasa9_frozen, &kintera::call_nasa9_frozen_cuda);

}  // namespace at::native
