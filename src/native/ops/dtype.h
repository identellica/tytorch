#ifndef TENSOR_OPS_DTYPE_H
#define TENSOR_OPS_DTYPE_H

#include <napi.h>

// Forward declaration
class Tensor;

namespace TensorOps {
  Napi::Value Dtype(Tensor* self, const Napi::CallbackInfo& info);
}

#endif
