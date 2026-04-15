#include <napi.h>

#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "tinytensor.h"

namespace {

tt_context* g_ctx = nullptr;

void EnsureContext() {
  if (!g_ctx) {
    tt_context_create(&g_ctx);
  }
}

void ThrowIfError(Napi::Env env, tt_status st, const char* where) {
  if (st != TT_STATUS_OK) {
    std::string msg = std::string(where) + ": " + (g_ctx ? tt_last_error(g_ctx) : "unknown error");
    throw Napi::Error::New(env, msg);
  }
}

std::vector<int64_t> ParseShape(const Napi::Value& value) {
  if (!value.IsArray()) throw std::runtime_error("shape must be an array");
  Napi::Array arr = value.As<Napi::Array>();
  std::vector<int64_t> shape(arr.Length());
  for (uint32_t i = 0; i < arr.Length(); ++i) {
    shape[i] = arr.Get(i).As<Napi::Number>().Int64Value();
  }
  return shape;
}

class TensorWrap : public Napi::ObjectWrap<TensorWrap> {
 public:
  static Napi::Object Init(Napi::Env env, Napi::Object exports) {
    Napi::Function func = DefineClass(
        env, "Tensor",
        {
            StaticMethod("zeros", &TensorWrap::Zeros),
            StaticMethod("ones", &TensorWrap::Ones),
            StaticMethod("full", &TensorWrap::Full),
            StaticMethod("rand", &TensorWrap::Rand),
            InstanceMethod("add", &TensorWrap::Add),
            InstanceMethod("sub", &TensorWrap::Sub),
            InstanceMethod("mul", &TensorWrap::Mul),
            InstanceMethod("div", &TensorWrap::Div),
            InstanceMethod("addScalar", &TensorWrap::AddScalar),
            InstanceMethod("mulScalar", &TensorWrap::MulScalar),
            InstanceMethod("sum", &TensorWrap::Sum),
            InstanceMethod("mean", &TensorWrap::Mean),
            InstanceMethod("matmul", &TensorWrap::Matmul),
            InstanceMethod("to", &TensorWrap::To),
            InstanceMethod("toArray", &TensorWrap::ToArray),
            InstanceAccessor("shape", &TensorWrap::ShapeGetter, nullptr),
            InstanceAccessor("device", &TensorWrap::DeviceGetter, nullptr),
        });
    constructor = Napi::Persistent(func);
    constructor.SuppressDestruct();
    exports.Set("Tensor", func);
    exports.Set("Device", DeviceObject(env));
    return exports;
  }

  explicit TensorWrap(const Napi::CallbackInfo& info) : Napi::ObjectWrap<TensorWrap>(info) {
    if (info.Length() == 1 && info[0].IsExternal()) {
      tensor_ = info[0].As<Napi::External<tt_tensor>>().Data();
    } else {
      throw Napi::Error::New(info.Env(), "Tensor cannot be constructed directly");
    }
  }

  ~TensorWrap() override {
    if (tensor_) {
      tt_tensor_destroy(tensor_);
      tensor_ = nullptr;
    }
  }

 private:
  static Napi::FunctionReference constructor;
  tt_tensor* tensor_ = nullptr;

  static Napi::Object DeviceObject(Napi::Env env) {
    Napi::Object obj = Napi::Object::New(env);
    obj.Set("CPU", Napi::Number::New(env, TT_DEVICE_CPU));
    obj.Set("CUDA", Napi::Number::New(env, TT_DEVICE_CUDA));
    return obj;
  }

  static Napi::Object NewFromTensor(Napi::Env env, tt_tensor* t) {
    return constructor.New({Napi::External<tt_tensor>::New(env, t)});
  }

  static Napi::Value Zeros(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    EnsureContext();
    auto shape = ParseShape(info[0]);
    int device = (info.Length() > 1) ? info[1].As<Napi::Number>().Int32Value() : TT_DEVICE_CPU;
    tt_tensor* t = nullptr;
    ThrowIfError(env, tt_tensor_zeros(g_ctx, (int)shape.size(), shape.data(), (tt_device)device, &t), "zeros");
    return NewFromTensor(env, t);
  }

  static Napi::Value Ones(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    EnsureContext();
    auto shape = ParseShape(info[0]);
    int device = (info.Length() > 1) ? info[1].As<Napi::Number>().Int32Value() : TT_DEVICE_CPU;
    tt_tensor* t = nullptr;
    ThrowIfError(env, tt_tensor_ones(g_ctx, (int)shape.size(), shape.data(), (tt_device)device, &t), "ones");
    return NewFromTensor(env, t);
  }

  static Napi::Value Full(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    EnsureContext();
    auto shape = ParseShape(info[0]);
    float v = info[1].As<Napi::Number>().FloatValue();
    int device = (info.Length() > 2) ? info[2].As<Napi::Number>().Int32Value() : TT_DEVICE_CPU;
    tt_tensor* t = nullptr;
    ThrowIfError(env, tt_tensor_full(g_ctx, (int)shape.size(), shape.data(), v, (tt_device)device, &t), "full");
    return NewFromTensor(env, t);
  }

  static Napi::Value Rand(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    EnsureContext();
    auto shape = ParseShape(info[0]);
    int device = (info.Length() > 1) ? info[1].As<Napi::Number>().Int32Value() : TT_DEVICE_CPU;
    uint64_t seed = (info.Length() > 2) ? (uint64_t)info[2].As<Napi::Number>().Int64Value() : 0;
    tt_tensor* t = nullptr;
    ThrowIfError(env, tt_tensor_rand(g_ctx, (int)shape.size(), shape.data(), (tt_device)device, seed, &t), "rand");
    return NewFromTensor(env, t);
  }

  Napi::Value Binary(const Napi::CallbackInfo& info, tt_status (*fn)(tt_context*, const tt_tensor*, const tt_tensor*, tt_tensor**),
                     const char* where) {
    Napi::Env env = info.Env();
    EnsureContext();
    auto* rhs = Napi::ObjectWrap<TensorWrap>::Unwrap(info[0].As<Napi::Object>());
    tt_tensor* out = nullptr;
    ThrowIfError(env, fn(g_ctx, tensor_, rhs->tensor_, &out), where);
    return NewFromTensor(env, out);
  }

  Napi::Value Add(const Napi::CallbackInfo& info) { return Binary(info, tt_add, "add"); }
  Napi::Value Sub(const Napi::CallbackInfo& info) { return Binary(info, tt_sub, "sub"); }
  Napi::Value Mul(const Napi::CallbackInfo& info) { return Binary(info, tt_mul, "mul"); }
  Napi::Value Div(const Napi::CallbackInfo& info) { return Binary(info, tt_div, "div"); }

  Napi::Value AddScalar(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    tt_tensor* out = nullptr;
    ThrowIfError(env, tt_add_scalar(g_ctx, tensor_, info[0].As<Napi::Number>().FloatValue(), &out), "addScalar");
    return NewFromTensor(env, out);
  }
  Napi::Value MulScalar(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    tt_tensor* out = nullptr;
    ThrowIfError(env, tt_mul_scalar(g_ctx, tensor_, info[0].As<Napi::Number>().FloatValue(), &out), "mulScalar");
    return NewFromTensor(env, out);
  }

  Napi::Value Sum(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    float v = 0.0f;
    ThrowIfError(env, tt_sum(g_ctx, tensor_, &v), "sum");
    return Napi::Number::New(env, v);
  }
  Napi::Value Mean(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    float v = 0.0f;
    ThrowIfError(env, tt_mean(g_ctx, tensor_, &v), "mean");
    return Napi::Number::New(env, v);
  }
  Napi::Value Matmul(const Napi::CallbackInfo& info) { return Binary(info, tt_matmul, "matmul"); }

  Napi::Value To(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    int device = info[0].As<Napi::Number>().Int32Value();
    tt_tensor* out = nullptr;
    ThrowIfError(env, tt_tensor_to_device(g_ctx, tensor_, (tt_device)device, &out), "to");
    return NewFromTensor(env, out);
  }

  Napi::Value ToArray(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    int64_t n = tt_tensor_numel(tensor_);
    std::vector<float> host((size_t)n);
    ThrowIfError(env, tt_tensor_copy_to_host(g_ctx, tensor_, host.data(), (size_t)n), "toArray");
    Napi::Array arr = Napi::Array::New(env, (uint32_t)n);
    for (uint32_t i = 0; i < (uint32_t)n; ++i) arr.Set(i, Napi::Number::New(env, host[i]));
    return arr;
  }

  Napi::Value ShapeGetter(const Napi::CallbackInfo& info) {
    Napi::Env env = info.Env();
    int ndim = tt_tensor_ndim(tensor_);
    const int64_t* shape = tt_tensor_shape(tensor_);
    Napi::Array arr = Napi::Array::New(env, (uint32_t)ndim);
    for (uint32_t i = 0; i < (uint32_t)ndim; ++i) arr.Set(i, Napi::Number::New(env, (double)shape[i]));
    return arr;
  }

  Napi::Value DeviceGetter(const Napi::CallbackInfo& info) {
    return Napi::Number::New(info.Env(), tt_tensor_device(tensor_));
  }
};

Napi::FunctionReference TensorWrap::constructor;

}  // namespace

Napi::Object InitModule(Napi::Env env, Napi::Object exports) {
  return TensorWrap::Init(env, exports);
}

NODE_API_MODULE(tinytensor_node, InitModule)
