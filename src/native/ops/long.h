#ifndef TENSOR_OPS_LONG_H
#define TENSOR_OPS_LONG_H

#include <napi.h>

// Forward declaration
class Tensor;

namespace TensorOps {
  Napi::Value Long(Tensor* self, const Napi::CallbackInfo& info);
}

#endif
