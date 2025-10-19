#ifndef TENSOR_OPS_TRANSPOSE_H
#define TENSOR_OPS_TRANSPOSE_H

#include <napi.h>

// Forward declaration
class Tensor;

namespace TensorOps {
  Napi::Value Transpose(Tensor* self, const Napi::CallbackInfo& info);
}

#endif
