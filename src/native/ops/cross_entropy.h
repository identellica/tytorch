#ifndef TENSOR_OPS_CROSS_ENTROPY_H
#define TENSOR_OPS_CROSS_ENTROPY_H

#include <napi.h>

class Tensor;

namespace TensorOps {
  Napi::Value CrossEntropy(Tensor* self, const Napi::CallbackInfo& info);
}

#endif
