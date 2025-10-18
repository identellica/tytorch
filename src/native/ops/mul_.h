#ifndef TENSOR_OPS_MUL_INPLACE_H
#define TENSOR_OPS_MUL_INPLACE_H

#include <napi.h>

// Forward declaration
class Tensor;

namespace TensorOps {
  Napi::Value MulInplace(Tensor* self, const Napi::CallbackInfo& info);
}

#endif
