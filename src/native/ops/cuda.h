#ifndef TENSOR_OPS_CUDA_H
#define TENSOR_OPS_CUDA_H

#include <napi.h>

// Forward declaration
class Tensor;

namespace TensorOps {
  Napi::Value Cuda(Tensor* self, const Napi::CallbackInfo& info);
}

#endif
