#ifndef TENSOR_OPS_SOFTMAX_H
#define TENSOR_OPS_SOFTMAX_H

#include <napi.h>

class Tensor;

namespace TensorOps {
  Napi::Value Softmax(Tensor* self, const Napi::CallbackInfo& info);
}

#endif
