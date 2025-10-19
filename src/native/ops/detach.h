#ifndef TENSOR_OPS_DETACH_H
#define TENSOR_OPS_DETACH_H

#include <napi.h>

// Forward declaration
class Tensor;

namespace TensorOps {
  Napi::Value Detach(Tensor* self, const Napi::CallbackInfo& info);
}

#endif
