#include "tensor.h"
#include <sstream>

Napi::FunctionReference Tensor::constructor;

Napi::Object Tensor::Init(Napi::Env env, Napi::Object exports) {
  Napi::Function func = DefineClass(env, "Tensor", {
    InstanceMethod("add", &Tensor::Add),
    InstanceMethod("sub", &Tensor::Sub),
    InstanceMethod("mul", &Tensor::Mul),
    InstanceMethod("div", &Tensor::Div),
    InstanceMethod("matmul", &Tensor::Matmul),
    InstanceMethod("sum", &Tensor::Sum),
    InstanceMethod("mean", &Tensor::Mean),
    InstanceMethod("toString", &Tensor::ToString),
    InstanceMethod("toArray", &Tensor::ToArray),
    InstanceMethod("shape", &Tensor::Shape),
    InstanceMethod("dtype", &Tensor::Dtype),
    InstanceMethod("device", &Tensor::Device),
    InstanceMethod("cpu", &Tensor::Cpu),
    InstanceMethod("cuda", &Tensor::Cuda),
  });

  constructor = Napi::Persistent(func);
  constructor.SuppressDestruct();

  exports.Set("Tensor", func);
  return exports;
}

Napi::Value Tensor::NewInstance(Napi::Env env, torch::Tensor tensor) {
  Napi::Object obj = constructor.New({});
  Tensor* t = Napi::ObjectWrap<Tensor>::Unwrap(obj);
  t->tensor = tensor;
  return obj;
}

Tensor::Tensor(const Napi::CallbackInfo& info) : Napi::ObjectWrap<Tensor>(info) {
  Napi::Env env = info.Env();

  // Constructor for creating tensor from array
  if (info.Length() > 0 && info[0].IsArray()) {
    Napi::Array arr = info[0].As<Napi::Array>();
    std::vector<float> data;

    for (uint32_t i = 0; i < arr.Length(); i++) {
      Napi::Value val = arr[i];
      if (val.IsNumber()) {
        data.push_back(val.As<Napi::Number>().FloatValue());
      }
    }

    this->tensor = torch::from_blob(data.data(), {static_cast<int64_t>(data.size())}, torch::kFloat32).clone();
  } else {
    // Default: empty tensor
    this->tensor = torch::Tensor();
  }
}

Napi::Value Tensor::Add(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();

  if (info.Length() < 1 || !info[0].IsObject()) {
    Napi::TypeError::New(env, "Expected Tensor argument").ThrowAsJavaScriptException();
    return env.Null();
  }

  Tensor* other = Napi::ObjectWrap<Tensor>::Unwrap(info[0].As<Napi::Object>());
  torch::Tensor result = this->tensor + other->tensor;

  return Tensor::NewInstance(env, result);
}

Napi::Value Tensor::Sub(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();

  if (info.Length() < 1 || !info[0].IsObject()) {
    Napi::TypeError::New(env, "Expected Tensor argument").ThrowAsJavaScriptException();
    return env.Null();
  }

  Tensor* other = Napi::ObjectWrap<Tensor>::Unwrap(info[0].As<Napi::Object>());
  torch::Tensor result = this->tensor - other->tensor;

  return Tensor::NewInstance(env, result);
}

Napi::Value Tensor::Mul(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();

  if (info.Length() < 1 || !info[0].IsObject()) {
    Napi::TypeError::New(env, "Expected Tensor argument").ThrowAsJavaScriptException();
    return env.Null();
  }

  Tensor* other = Napi::ObjectWrap<Tensor>::Unwrap(info[0].As<Napi::Object>());
  torch::Tensor result = this->tensor * other->tensor;

  return Tensor::NewInstance(env, result);
}

Napi::Value Tensor::Div(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();

  if (info.Length() < 1 || !info[0].IsObject()) {
    Napi::TypeError::New(env, "Expected Tensor argument").ThrowAsJavaScriptException();
    return env.Null();
  }

  Tensor* other = Napi::ObjectWrap<Tensor>::Unwrap(info[0].As<Napi::Object>());
  torch::Tensor result = this->tensor / other->tensor;

  return Tensor::NewInstance(env, result);
}

Napi::Value Tensor::Matmul(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();

  if (info.Length() < 1 || !info[0].IsObject()) {
    Napi::TypeError::New(env, "Expected Tensor argument").ThrowAsJavaScriptException();
    return env.Null();
  }

  Tensor* other = Napi::ObjectWrap<Tensor>::Unwrap(info[0].As<Napi::Object>());
  torch::Tensor result = this->tensor.matmul(other->tensor);

  return Tensor::NewInstance(env, result);
}

Napi::Value Tensor::Sum(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  torch::Tensor result = this->tensor.sum();
  return Tensor::NewInstance(env, result);
}

Napi::Value Tensor::Mean(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  torch::Tensor result = this->tensor.mean();
  return Tensor::NewInstance(env, result);
}

Napi::Value Tensor::ToString(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();

  std::ostringstream oss;
  oss << this->tensor;

  return Napi::String::New(env, oss.str());
}

Napi::Value Tensor::ToArray(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();

  // Flatten and convert to array
  torch::Tensor flat = this->tensor.flatten().cpu();

  Napi::Array arr = Napi::Array::New(env, flat.numel());

  auto accessor = flat.accessor<float, 1>();
  for (int64_t i = 0; i < flat.numel(); i++) {
    arr[i] = Napi::Number::New(env, accessor[i]);
  }

  return arr;
}

Napi::Value Tensor::Shape(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();

  auto sizes = this->tensor.sizes();
  Napi::Array arr = Napi::Array::New(env, sizes.size());

  for (size_t i = 0; i < sizes.size(); i++) {
    arr[i] = Napi::Number::New(env, sizes[i]);
  }

  return arr;
}

Napi::Value Tensor::Dtype(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();

  std::string dtype_str;
  auto dtype = this->tensor.dtype();

  if (dtype == torch::kFloat32) dtype_str = "float32";
  else if (dtype == torch::kFloat64) dtype_str = "float64";
  else if (dtype == torch::kInt32) dtype_str = "int32";
  else if (dtype == torch::kInt64) dtype_str = "int64";
  else dtype_str = "unknown";

  return Napi::String::New(env, dtype_str);
}

Napi::Value Tensor::Device(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();

  std::string device_str;
  if (this->tensor.is_cuda()) {
    device_str = "cuda:" + std::to_string(this->tensor.get_device());
  } else {
    device_str = "cpu";
  }

  return Napi::String::New(env, device_str);
}

Napi::Value Tensor::Cpu(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  torch::Tensor result = this->tensor.cpu();
  return Tensor::NewInstance(env, result);
}

Napi::Value Tensor::Cuda(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();

  if (!torch::cuda::is_available()) {
    Napi::Error::New(env, "CUDA is not available").ThrowAsJavaScriptException();
    return env.Null();
  }

  torch::Tensor result = this->tensor.cuda();
  return Tensor::NewInstance(env, result);
}
