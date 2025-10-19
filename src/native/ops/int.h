#ifndef TENSOR_OPS_INT_H
#define TENSOR_OPS_INT_H

#include <napi.h>

// Forward declaration
class Tensor;

namespace TensorOps {
  Napi::Value Int(Tensor* self, const Napi::CallbackInfo& info);
}

#endif
