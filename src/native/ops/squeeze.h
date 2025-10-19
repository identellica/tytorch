#ifndef TENSOR_OPS_SQUEEZE_H
#define TENSOR_OPS_SQUEEZE_H

#include <napi.h>

// Forward declaration
class Tensor;

namespace TensorOps {
  Napi::Value Squeeze(Tensor* self, const Napi::CallbackInfo& info);
}

#endif
