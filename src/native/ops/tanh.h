#ifndef TENSOR_OPS_TANH_H
#define TENSOR_OPS_TANH_H

#include <napi.h>

// Forward declaration
class Tensor;

namespace TensorOps {
  Napi::Value Tanh(Tensor* self, const Napi::CallbackInfo& info);
}

#endif
