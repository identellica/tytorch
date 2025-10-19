#ifndef TENSOR_OPS_ZERO_GRAD_H
#define TENSOR_OPS_ZERO_GRAD_H

#include <napi.h>

// Forward declaration
class Tensor;

namespace TensorOps {
  Napi::Value ZeroGrad(Tensor* self, const Napi::CallbackInfo& info);
}

#endif
