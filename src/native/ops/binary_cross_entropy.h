#ifndef TENSOR_OPS_BINARY_CROSS_ENTROPY_H
#define TENSOR_OPS_BINARY_CROSS_ENTROPY_H

#include <napi.h>

class Tensor;

namespace TensorOps {
  Napi::Value BinaryCrossEntropy(Tensor* self, const Napi::CallbackInfo& info);
}

#endif
