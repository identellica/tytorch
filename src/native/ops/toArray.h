#ifndef TENSOR_OPS_TOARRAY_H
#define TENSOR_OPS_TOARRAY_H

#include <napi.h>

// Forward declaration
class Tensor;

namespace TensorOps {
  Napi::Value ToArray(Tensor* self, const Napi::CallbackInfo& info);
}

#endif
