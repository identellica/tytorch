#ifndef TENSOR_OPS_DEVICE_H
#define TENSOR_OPS_DEVICE_H

#include <napi.h>

// Forward declaration
class Tensor;

namespace TensorOps {
  Napi::Value Device(Tensor* self, const Napi::CallbackInfo& info);
}

#endif
