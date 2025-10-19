#ifndef TENSOR_OPS_NO_GRAD_H
#define TENSOR_OPS_NO_GRAD_H

#include <napi.h>

namespace TensorOps {
  // Execute a callback function with gradient tracking disabled
  Napi::Value NoGrad(const Napi::CallbackInfo& info);
}

#endif
