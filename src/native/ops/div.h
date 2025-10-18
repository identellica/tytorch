#ifndef TENSOR_OPS_DIV_H
#define TENSOR_OPS_DIV_H

#include <napi.h>

// Forward declaration
class Tensor;

namespace TensorOps {
  Napi::Value Div(Tensor* self, const Napi::CallbackInfo& info);
}

#endif
