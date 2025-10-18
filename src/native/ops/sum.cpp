#include "sum.h"
#include "../tensor.h"
#include "../utils.h"
#include <torch/torch.h>

namespace TensorOps {

Napi::Value Sum(Tensor* self, const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  torch::Tensor result = self->tensor.sum();
  return Tensor::NewInstance(env, result);
}

}  // namespace TensorOps
