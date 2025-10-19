#ifndef TENSOR_OPS_DOUBLE_H
#define TENSOR_OPS_DOUBLE_H

#include <napi.h>

// Forward declaration
class Tensor;

namespace TensorOps {
  Napi::Value Double(Tensor* self, const Napi::CallbackInfo& info);
}

#endif
