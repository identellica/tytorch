#ifndef TENSOR_OPS_MEAN_H
#define TENSOR_OPS_MEAN_H

#include <napi.h>

// Forward declaration
class Tensor;

namespace TensorOps {
  Napi::Value Mean(Tensor* self, const Napi::CallbackInfo& info);
}

#endif
