#ifndef TENSOR_OPS_SHAPE_H
#define TENSOR_OPS_SHAPE_H

#include <napi.h>

// Forward declaration
class Tensor;

namespace TensorOps {
  Napi::Value Shape(Tensor* self, const Napi::CallbackInfo& info);
}

#endif
