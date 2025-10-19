#ifndef TENSOR_OPS_PERMUTE_H
#define TENSOR_OPS_PERMUTE_H

#include <napi.h>

// Forward declaration
class Tensor;

namespace TensorOps {
  Napi::Value Permute(Tensor* self, const Napi::CallbackInfo& info);
}

#endif
