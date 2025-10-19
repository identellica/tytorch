#ifndef TENSOR_OPS_NLL_LOSS_H
#define TENSOR_OPS_NLL_LOSS_H

#include <napi.h>

class Tensor;

namespace TensorOps {
  Napi::Value NllLoss(Tensor* self, const Napi::CallbackInfo& info);
}

#endif
