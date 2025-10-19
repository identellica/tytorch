#ifndef TENSOR_OPS_FLOAT_H
#define TENSOR_OPS_FLOAT_H

#include <napi.h>

// Forward declaration
class Tensor;

namespace TensorOps {
  Napi::Value Float(Tensor* self, const Napi::CallbackInfo& info);
}

#endif
