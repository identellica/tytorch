#include "tensor.h"
#include <sstream>

Napi::FunctionReference Tensor::constructor;

// Helper: Parse dtype string to torch::ScalarType
torch::ScalarType Tensor::ParseDtype(const std::string& dtype_str) {
  if (dtype_str == "float32" || dtype_str == "f32" || dtype_str == "float") return torch::kFloat32;
  if (dtype_str == "float64" || dtype_str == "f64" || dtype_str == "double") return torch::kFloat64;
  if (dtype_str == "int32" || dtype_str == "i32" || dtype_str == "int") return torch::kInt32;
  if (dtype_str == "int64" || dtype_str == "i64" || dtype_str == "long") return torch::kInt64;
  if (dtype_str == "int16" || dtype_str == "i16" || dtype_str == "short") return torch::kInt16;
  if (dtype_str == "int8" || dtype_str == "i8") return torch::kInt8;
  if (dtype_str == "uint8" || dtype_str == "u8") return torch::kUInt8;
  if (dtype_str == "bool") return torch::kBool;
  return torch::kFloat32; // default
}

// Helper: Parse device string to torch::Device
torch::Device Tensor::ParseDevice(const std::string& device_str) {
  if (device_str == "cpu") return torch::kCPU;
  if (device_str == "cuda" || device_str == "cuda:0") return torch::Device(torch::kCUDA, 0);
  if (device_str.rfind("cuda:", 0) == 0) {
    int device_id = std::stoi(device_str.substr(5));
    return torch::Device(torch::kCUDA, device_id);
  }
  if (device_str == "mps" || device_str == "mps:0") return torch::Device(torch::kMPS, 0);
  return torch::kCPU; // default
}

Napi::Object Tensor::Init(Napi::Env env, Napi::Object exports) {
  Napi::Function func = DefineClass(env, "Tensor", {
    // Arithmetic operations
    InstanceMethod("add", &Tensor::Add),
    InstanceMethod("sub", &Tensor::Sub),
    InstanceMethod("mul", &Tensor::Mul),
    InstanceMethod("div", &Tensor::Div),

    // In-place operations
    InstanceMethod("add_", &Tensor::AddInplace),
    InstanceMethod("sub_", &Tensor::SubInplace),
    InstanceMethod("mul_", &Tensor::MulInplace),
    InstanceMethod("div_", &Tensor::DivInplace),

    // Matrix operations
    InstanceMethod("matmul", &Tensor::Matmul),

    // Reductions
    InstanceMethod("sum", &Tensor::Sum),
    InstanceMethod("mean", &Tensor::Mean),

    // Conversions
    InstanceMethod("toString", &Tensor::ToString),
    InstanceMethod("toArray", &Tensor::ToArray),
    InstanceMethod("to", &Tensor::To),

    // Properties
    InstanceMethod("shape", &Tensor::Shape),
    InstanceMethod("dtype", &Tensor::Dtype),
    InstanceMethod("device", &Tensor::Device),

    // Device management
    InstanceMethod("cpu", &Tensor::Cpu),
    InstanceMethod("cuda", &Tensor::Cuda),
    InstanceMethod("mps", &Tensor::Mps),

    // Dtype shortcuts
    InstanceMethod("float", &Tensor::Float),
    InstanceMethod("double", &Tensor::Double),
    InstanceMethod("int", &Tensor::Int),
    InstanceMethod("long", &Tensor::Long),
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

  // Constructor for creating tensor from array with options
  if (info.Length() > 0 && info[0].IsArray()) {
    Napi::Array arr = info[0].As<Napi::Array>();
    std::vector<float> data;

    for (uint32_t i = 0; i < arr.Length(); i++) {
      Napi::Value val = arr[i];
      if (val.IsNumber()) {
        data.push_back(val.As<Napi::Number>().FloatValue());
      }
    }

    // Create tensor with default options
    torch::TensorOptions options = torch::TensorOptions().dtype(torch::kFloat32);

    // Parse options if provided
    if (info.Length() > 1 && info[1].IsObject()) {
      Napi::Object opts = info[1].As<Napi::Object>();

      // Device option
      if (opts.Has("device")) {
        Napi::Value device_val = opts.Get("device");
        if (device_val.IsString()) {
          std::string device_str = device_val.As<Napi::String>().Utf8Value();
          options = options.device(ParseDevice(device_str));
        }
      }

      // Dtype option
      if (opts.Has("dtype")) {
        Napi::Value dtype_val = opts.Get("dtype");
        if (dtype_val.IsString()) {
          std::string dtype_str = dtype_val.As<Napi::String>().Utf8Value();
          options = options.dtype(ParseDtype(dtype_str));
        }
      }
    }

    this->tensor = torch::from_blob(data.data(), {static_cast<int64_t>(data.size())}, torch::kFloat32).clone().to(options);
  } else {
    // Default: empty tensor
    this->tensor = torch::Tensor();
  }
}

// Arithmetic operations with scalar and tensor support
Napi::Value Tensor::Add(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();

  if (info.Length() < 1) {
    Napi::TypeError::New(env, "Expected at least one argument").ThrowAsJavaScriptException();
    return env.Null();
  }

  torch::Tensor result;

  // Check if argument is a number (scalar) or Tensor
  if (info[0].IsNumber()) {
    double scalar = info[0].As<Napi::Number>().DoubleValue();
    result = this->tensor + scalar;
  } else if (info[0].IsObject()) {
    Tensor* other = Napi::ObjectWrap<Tensor>::Unwrap(info[0].As<Napi::Object>());
    result = this->tensor + other->tensor;
  } else {
    Napi::TypeError::New(env, "Expected Tensor or number").ThrowAsJavaScriptException();
    return env.Null();
  }

  return Tensor::NewInstance(env, result);
}

Napi::Value Tensor::Sub(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();

  if (info.Length() < 1) {
    Napi::TypeError::New(env, "Expected at least one argument").ThrowAsJavaScriptException();
    return env.Null();
  }

  torch::Tensor result;

  if (info[0].IsNumber()) {
    double scalar = info[0].As<Napi::Number>().DoubleValue();
    result = this->tensor - scalar;
  } else if (info[0].IsObject()) {
    Tensor* other = Napi::ObjectWrap<Tensor>::Unwrap(info[0].As<Napi::Object>());
    result = this->tensor - other->tensor;
  } else {
    Napi::TypeError::New(env, "Expected Tensor or number").ThrowAsJavaScriptException();
    return env.Null();
  }

  return Tensor::NewInstance(env, result);
}

Napi::Value Tensor::Mul(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();

  if (info.Length() < 1) {
    Napi::TypeError::New(env, "Expected at least one argument").ThrowAsJavaScriptException();
    return env.Null();
  }

  torch::Tensor result;

  if (info[0].IsNumber()) {
    double scalar = info[0].As<Napi::Number>().DoubleValue();
    result = this->tensor * scalar;
  } else if (info[0].IsObject()) {
    Tensor* other = Napi::ObjectWrap<Tensor>::Unwrap(info[0].As<Napi::Object>());
    result = this->tensor * other->tensor;
  } else {
    Napi::TypeError::New(env, "Expected Tensor or number").ThrowAsJavaScriptException();
    return env.Null();
  }

  return Tensor::NewInstance(env, result);
}

Napi::Value Tensor::Div(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();

  if (info.Length() < 1) {
    Napi::TypeError::New(env, "Expected at least one argument").ThrowAsJavaScriptException();
    return env.Null();
  }

  torch::Tensor result;

  if (info[0].IsNumber()) {
    double scalar = info[0].As<Napi::Number>().DoubleValue();
    result = this->tensor / scalar;
  } else if (info[0].IsObject()) {
    Tensor* other = Napi::ObjectWrap<Tensor>::Unwrap(info[0].As<Napi::Object>());
    result = this->tensor / other->tensor;
  } else {
    Napi::TypeError::New(env, "Expected Tensor or number").ThrowAsJavaScriptException();
    return env.Null();
  }

  return Tensor::NewInstance(env, result);
}

// In-place operations
Napi::Value Tensor::AddInplace(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();

  if (info.Length() < 1) {
    Napi::TypeError::New(env, "Expected at least one argument").ThrowAsJavaScriptException();
    return env.Null();
  }

  if (info[0].IsNumber()) {
    double scalar = info[0].As<Napi::Number>().DoubleValue();
    this->tensor.add_(scalar);
  } else if (info[0].IsObject()) {
    Tensor* other = Napi::ObjectWrap<Tensor>::Unwrap(info[0].As<Napi::Object>());
    this->tensor.add_(other->tensor);
  } else {
    Napi::TypeError::New(env, "Expected Tensor or number").ThrowAsJavaScriptException();
    return env.Null();
  }

  return info.This();
}

Napi::Value Tensor::SubInplace(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();

  if (info.Length() < 1) {
    Napi::TypeError::New(env, "Expected at least one argument").ThrowAsJavaScriptException();
    return env.Null();
  }

  if (info[0].IsNumber()) {
    double scalar = info[0].As<Napi::Number>().DoubleValue();
    this->tensor.sub_(scalar);
  } else if (info[0].IsObject()) {
    Tensor* other = Napi::ObjectWrap<Tensor>::Unwrap(info[0].As<Napi::Object>());
    this->tensor.sub_(other->tensor);
  } else {
    Napi::TypeError::New(env, "Expected Tensor or number").ThrowAsJavaScriptException();
    return env.Null();
  }

  return info.This();
}

Napi::Value Tensor::MulInplace(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();

  if (info.Length() < 1) {
    Napi::TypeError::New(env, "Expected at least one argument").ThrowAsJavaScriptException();
    return env.Null();
  }

  if (info[0].IsNumber()) {
    double scalar = info[0].As<Napi::Number>().DoubleValue();
    this->tensor.mul_(scalar);
  } else if (info[0].IsObject()) {
    Tensor* other = Napi::ObjectWrap<Tensor>::Unwrap(info[0].As<Napi::Object>());
    this->tensor.mul_(other->tensor);
  } else {
    Napi::TypeError::New(env, "Expected Tensor or number").ThrowAsJavaScriptException();
    return env.Null();
  }

  return info.This();
}

Napi::Value Tensor::DivInplace(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();

  if (info.Length() < 1) {
    Napi::TypeError::New(env, "Expected at least one argument").ThrowAsJavaScriptException();
    return env.Null();
  }

  if (info[0].IsNumber()) {
    double scalar = info[0].As<Napi::Number>().DoubleValue();
    this->tensor.div_(scalar);
  } else if (info[0].IsObject()) {
    Tensor* other = Napi::ObjectWrap<Tensor>::Unwrap(info[0].As<Napi::Object>());
    this->tensor.div_(other->tensor);
  } else {
    Napi::TypeError::New(env, "Expected Tensor or number").ThrowAsJavaScriptException();
    return env.Null();
  }

  return info.This();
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

// Conversion: .to() method
Napi::Value Tensor::To(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();

  if (info.Length() < 1) {
    Napi::TypeError::New(env, "Expected device string or options object").ThrowAsJavaScriptException();
    return env.Null();
  }

  torch::TensorOptions options;
  bool has_options = false;

  // Case 1: .to("cuda") or .to("mps")
  if (info[0].IsString()) {
    std::string device_str = info[0].As<Napi::String>().Utf8Value();
    options = torch::TensorOptions().device(ParseDevice(device_str));
    has_options = true;

    // Case 2: .to("cuda", "float64")
    if (info.Length() > 1 && info[1].IsString()) {
      std::string dtype_str = info[1].As<Napi::String>().Utf8Value();
      options = options.dtype(ParseDtype(dtype_str));
    }
  }
  // Case 3: .to({ device: "cuda", dtype: "float64" })
  else if (info[0].IsObject()) {
    Napi::Object opts = info[0].As<Napi::Object>();

    if (opts.Has("device")) {
      Napi::Value device_val = opts.Get("device");
      if (device_val.IsString()) {
        std::string device_str = device_val.As<Napi::String>().Utf8Value();
        options = torch::TensorOptions().device(ParseDevice(device_str));
        has_options = true;
      }
    }

    if (opts.Has("dtype")) {
      Napi::Value dtype_val = opts.Get("dtype");
      if (dtype_val.IsString()) {
        std::string dtype_str = dtype_val.As<Napi::String>().Utf8Value();
        if (has_options) {
          options = options.dtype(ParseDtype(dtype_str));
        } else {
          options = torch::TensorOptions().dtype(ParseDtype(dtype_str));
          has_options = true;
        }
      }
    }
  }

  if (!has_options) {
    Napi::TypeError::New(env, "Invalid arguments to .to()").ThrowAsJavaScriptException();
    return env.Null();
  }

  torch::Tensor result = this->tensor.to(options);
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
  torch::Tensor flat = this->tensor.flatten().cpu().contiguous();

  Napi::Array arr = Napi::Array::New(env, flat.numel());

  auto dtype = flat.scalar_type();

  if (dtype == torch::kFloat32) {
    auto accessor = flat.accessor<float, 1>();
    for (int64_t i = 0; i < flat.numel(); i++) {
      arr[i] = Napi::Number::New(env, accessor[i]);
    }
  } else if (dtype == torch::kFloat64) {
    auto accessor = flat.accessor<double, 1>();
    for (int64_t i = 0; i < flat.numel(); i++) {
      arr[i] = Napi::Number::New(env, accessor[i]);
    }
  } else if (dtype == torch::kInt32) {
    auto accessor = flat.accessor<int32_t, 1>();
    for (int64_t i = 0; i < flat.numel(); i++) {
      arr[i] = Napi::Number::New(env, accessor[i]);
    }
  } else if (dtype == torch::kInt64) {
    auto accessor = flat.accessor<int64_t, 1>();
    for (int64_t i = 0; i < flat.numel(); i++) {
      arr[i] = Napi::Number::New(env, accessor[i]);
    }
  } else {
    // Fallback: convert to float32
    flat = flat.to(torch::kFloat32);
    auto accessor = flat.accessor<float, 1>();
    for (int64_t i = 0; i < flat.numel(); i++) {
      arr[i] = Napi::Number::New(env, accessor[i]);
    }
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
  else if (dtype == torch::kInt16) dtype_str = "int16";
  else if (dtype == torch::kInt8) dtype_str = "int8";
  else if (dtype == torch::kUInt8) dtype_str = "uint8";
  else if (dtype == torch::kBool) dtype_str = "bool";
  else dtype_str = "unknown";

  return Napi::String::New(env, dtype_str);
}

Napi::Value Tensor::Device(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();

  std::string device_str;
  if (this->tensor.is_cuda()) {
    device_str = "cuda:" + std::to_string(this->tensor.get_device());
  } else if (this->tensor.is_mps()) {
    device_str = "mps";
  } else {
    device_str = "cpu";
  }

  return Napi::String::New(env, device_str);
}

// Device management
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

Napi::Value Tensor::Mps(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();

  if (!torch::mps::is_available()) {
    Napi::Error::New(env, "MPS is not available").ThrowAsJavaScriptException();
    return env.Null();
  }

  torch::Tensor result = this->tensor.to(torch::kMPS);
  return Tensor::NewInstance(env, result);
}

// Dtype shortcuts
Napi::Value Tensor::Float(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  torch::Tensor result = this->tensor.to(torch::kFloat32);
  return Tensor::NewInstance(env, result);
}

Napi::Value Tensor::Double(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  torch::Tensor result = this->tensor.to(torch::kFloat64);
  return Tensor::NewInstance(env, result);
}

Napi::Value Tensor::Int(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  torch::Tensor result = this->tensor.to(torch::kInt32);
  return Tensor::NewInstance(env, result);
}

Napi::Value Tensor::Long(const Napi::CallbackInfo& info) {
  Napi::Env env = info.Env();
  torch::Tensor result = this->tensor.to(torch::kInt64);
  return Tensor::NewInstance(env, result);
}
