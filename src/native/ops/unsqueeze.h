#ifndef TENSOR_OPS_UNSQUEEZE_H
#define TENSOR_OPS_UNSQUEEZE_H

#include <napi.h>

// Forward declaration
class Tensor;

namespace TensorOps {
  Napi::Value Unsqueeze(Tensor* self, const Napi::CallbackInfo& info);
}

#endif
