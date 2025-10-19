#include "cpu.h"
#include "../tensor.h"
#include "../utils.h"
#include <torch/torch.h>

namespace TensorOps {

Napi::Value Cpu(Tensor* self, const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  torch::Tensor result = self->tensor.cpu();
  return Tensor::NewInstance(env, result);
}

}  // namespace TensorOps
