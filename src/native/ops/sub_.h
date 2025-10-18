#ifndef TENSOR_OPS_SUB_INPLACE_H
#define TENSOR_OPS_SUB_INPLACE_H

#include <napi.h>

// Forward declaration
class Tensor;

namespace TensorOps {
  Napi::Value SubInplace(Tensor* self, const Napi::CallbackInfo& info);
}

#endif
