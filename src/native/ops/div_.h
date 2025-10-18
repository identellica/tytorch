#ifndef TENSOR_OPS_DIV_INPLACE_H
#define TENSOR_OPS_DIV_INPLACE_H

#include <napi.h>

// Forward declaration
class Tensor;

namespace TensorOps {
  Napi::Value DivInplace(Tensor* self, const Napi::CallbackInfo& info);
}

#endif
