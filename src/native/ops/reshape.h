#ifndef TENSOR_OPS_RESHAPE_H
#define TENSOR_OPS_RESHAPE_H

#include <napi.h>

// Forward declaration
class Tensor;

namespace TensorOps {
  Napi::Value Reshape(Tensor* self, const Napi::CallbackInfo& info);
}

#endif
