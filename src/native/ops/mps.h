#ifndef TENSOR_OPS_MPS_H
#define TENSOR_OPS_MPS_H

#include <napi.h>

// Forward declaration
class Tensor;

namespace TensorOps {
  Napi::Value Mps(Tensor* self, const Napi::CallbackInfo& info);
}

#endif
