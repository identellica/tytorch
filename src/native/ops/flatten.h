#ifndef TENSOR_OPS_FLATTEN_H
#define TENSOR_OPS_FLATTEN_H

#include <napi.h>

// Forward declaration
class Tensor;

namespace TensorOps {
  Napi::Value Flatten(Tensor* self, const Napi::CallbackInfo& info);
}

#endif
