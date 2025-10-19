#ifndef TENSOR_OPS_GRAD_H
#define TENSOR_OPS_GRAD_H

#include <napi.h>

// Forward declaration
class Tensor;

namespace TensorOps {
  Napi::Value GetGrad(Tensor* self, const Napi::CallbackInfo& info);
}

#endif
