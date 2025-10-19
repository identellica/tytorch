#include "relu.h"
#include "../tensor.h"
#include <torch/torch.h>

namespace TensorOps {

Napi::Value Relu(Tensor* self, const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();

  try {
    // Apply ReLU activation: max(0, x)
    torch::Tensor result = torch::relu(self->tensor);
    return Tensor::NewInstance(env, result);
  } catch (const std::exception& e) {
    Napi::Error::New(env, e.what()).ThrowAsJavaScriptException();
    return env.Undefined();
  }
}

}  // namespace TensorOps
