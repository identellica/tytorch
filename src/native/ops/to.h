#ifndef TENSOR_OPS_TO_H
#define TENSOR_OPS_TO_H

#include <napi.h>

// Forward declaration
class Tensor;

namespace TensorOps {
  Napi::Value To(Tensor* self, const Napi::CallbackInfo& info);
}

#endif
