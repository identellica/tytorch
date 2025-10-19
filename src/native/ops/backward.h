#ifndef TENSOR_OPS_BACKWARD_H
#define TENSOR_OPS_BACKWARD_H

#include <napi.h>

// Forward declaration
class Tensor;

namespace TensorOps {
  Napi::Value Backward(Tensor* self, const Napi::CallbackInfo& info);
}

#endif
