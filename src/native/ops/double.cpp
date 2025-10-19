#include "double.h"
#include "../tensor.h"
#include "../utils.h"
#include <torch/torch.h>

namespace TensorOps {

Napi::Value Double(Tensor* self, const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  torch::Tensor result = self->tensor.to(torch::kFloat64);
  return Tensor::NewInstance(env, result);
}

}  // namespace TensorOps
