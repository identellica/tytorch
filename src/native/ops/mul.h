#ifndef TENSOR_OPS_MUL_H
#define TENSOR_OPS_MUL_H

#include <napi.h>

// Forward declaration
class Tensor;

namespace TensorOps {
  Napi::Value Mul(Tensor* self, const Napi::CallbackInfo& info);
}

#endif
