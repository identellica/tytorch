#ifndef TENSOR_OPS_RELU_H
#define TENSOR_OPS_RELU_H

#include <napi.h>

// Forward declaration
class Tensor;

namespace TensorOps {
  Napi::Value Relu(Tensor* self, const Napi::CallbackInfo& info);
}

#endif
