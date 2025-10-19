#ifndef TENSOR_OPS_SIGMOID_H
#define TENSOR_OPS_SIGMOID_H

#include <napi.h>

// Forward declaration
class Tensor;

namespace TensorOps {
  Napi::Value Sigmoid(Tensor* self, const Napi::CallbackInfo& info);
}

#endif
