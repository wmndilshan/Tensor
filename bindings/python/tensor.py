import ctypes
import os
from ctypes import POINTER, byref, c_float, c_int, c_int64, c_size_t, c_uint64, c_void_p

try:
    import numpy as np
except Exception:
    np = None

DEVICE_CPU = 0
DEVICE_CUDA = 1


def _load_lib(path=None):
    if path:
        return ctypes.CDLL(path)
    candidates = [
        os.environ.get("TENSOR_LIB_PATH"),
        os.path.join("build", "libtinytensor_cuda.so"),
        os.path.join("build", "libtinytensor_cpu.so"),
        "libtinytensor_cuda.so",
        "libtinytensor_cpu.so",
    ]
    for p in candidates:
        if p and os.path.exists(p):
            return ctypes.CDLL(p)
    raise RuntimeError("Could not find TinyTensor library. Set TENSOR_LIB_PATH.")


_lib = _load_lib()
_ctx = c_void_p()
if _lib.tt_context_create(byref(_ctx)) != 0:
    raise RuntimeError("Failed to create TinyTensor context")

_lib.tt_context_create.argtypes = [POINTER(c_void_p)]
_lib.tt_context_destroy.argtypes = [c_void_p]
_lib.tt_last_error.argtypes = [c_void_p]
_lib.tt_last_error.restype = ctypes.c_char_p
_lib.tt_tensor_destroy.argtypes = [c_void_p]
_lib.tt_tensor_zeros.argtypes = [c_void_p, c_int, POINTER(c_int64), c_int, POINTER(c_void_p)]
_lib.tt_tensor_ones.argtypes = [c_void_p, c_int, POINTER(c_int64), c_int, POINTER(c_void_p)]
_lib.tt_tensor_full.argtypes = [c_void_p, c_int, POINTER(c_int64), c_float, c_int, POINTER(c_void_p)]
_lib.tt_tensor_rand.argtypes = [c_void_p, c_int, POINTER(c_int64), c_int, c_uint64, POINTER(c_void_p)]
_lib.tt_tensor_to_device.argtypes = [c_void_p, c_void_p, c_int, POINTER(c_void_p)]
_lib.tt_tensor_copy_from_host.argtypes = [c_void_p, c_void_p, POINTER(c_float), c_size_t]
_lib.tt_tensor_copy_to_host.argtypes = [c_void_p, c_void_p, POINTER(c_float), c_size_t]
_lib.tt_add.argtypes = [c_void_p, c_void_p, c_void_p, POINTER(c_void_p)]
_lib.tt_sub.argtypes = [c_void_p, c_void_p, c_void_p, POINTER(c_void_p)]
_lib.tt_mul.argtypes = [c_void_p, c_void_p, c_void_p, POINTER(c_void_p)]
_lib.tt_div.argtypes = [c_void_p, c_void_p, c_void_p, POINTER(c_void_p)]
_lib.tt_add_scalar.argtypes = [c_void_p, c_void_p, c_float, POINTER(c_void_p)]
_lib.tt_mul_scalar.argtypes = [c_void_p, c_void_p, c_float, POINTER(c_void_p)]
_lib.tt_matmul.argtypes = [c_void_p, c_void_p, c_void_p, POINTER(c_void_p)]
_lib.tt_sum.argtypes = [c_void_p, c_void_p, POINTER(c_float)]
_lib.tt_mean.argtypes = [c_void_p, c_void_p, POINTER(c_float)]
_lib.tt_tensor_ndim.argtypes = [c_void_p]
_lib.tt_tensor_shape.restype = POINTER(c_int64)
_lib.tt_tensor_shape.argtypes = [c_void_p]
_lib.tt_tensor_numel.restype = c_int64
_lib.tt_tensor_numel.argtypes = [c_void_p]
_lib.tt_tensor_ndim.restype = c_int
_lib.tt_tensor_device.restype = c_int
_lib.tt_tensor_device.argtypes = [c_void_p]


def _check(code, where):
    if code != 0:
        msg = _lib.tt_last_error(_ctx).decode("utf-8")
        raise RuntimeError(f"{where} failed: {msg}")


def _device_code(device):
    return DEVICE_CPU if device.lower() == "cpu" else DEVICE_CUDA


def _shape_arg(shape):
    values = tuple(int(x) for x in shape)
    arr = (c_int64 * len(values))()
    for i, v in enumerate(values):
        arr[i] = v
    return values, arr


class Tensor:
    def __init__(self, handle):
        self._h = c_void_p(handle)

    @classmethod
    def zeros(cls, shape, device="cpu"):
        _, shp = _shape_arg(shape)
        out = c_void_p()
        _check(_lib.tt_tensor_zeros(_ctx, len(shape), shp, _device_code(device), byref(out)), "tt_tensor_zeros")
        return cls(out.value)

    @classmethod
    def ones(cls, shape, device="cpu"):
        _, shp = _shape_arg(shape)
        out = c_void_p()
        _check(_lib.tt_tensor_ones(_ctx, len(shape), shp, _device_code(device), byref(out)), "tt_tensor_ones")
        return cls(out.value)

    @classmethod
    def full(cls, shape, fill_value, device="cpu"):
        _, shp = _shape_arg(shape)
        out = c_void_p()
        _check(_lib.tt_tensor_full(_ctx, len(shape), shp, c_float(fill_value), _device_code(device), byref(out)),
               "tt_tensor_full")
        return cls(out.value)

    @classmethod
    def rand(cls, shape, device="cpu", seed=0):
        _, shp = _shape_arg(shape)
        out = c_void_p()
        _check(_lib.tt_tensor_rand(_ctx, len(shape), shp, _device_code(device), c_uint64(seed), byref(out)),
               "tt_tensor_rand")
        return cls(out.value)

    @classmethod
    def from_numpy(cls, arr, device="cpu"):
        if np is None:
            raise RuntimeError("NumPy is required for from_numpy")
        arr = np.asarray(arr, dtype=np.float32, order="C")
        t = cls.zeros(arr.shape, device=device)
        flat = arr.reshape(-1)
        ptr = flat.ctypes.data_as(POINTER(c_float))
        _check(_lib.tt_tensor_copy_from_host(_ctx, t._h, ptr, c_size_t(flat.size)), "tt_tensor_copy_from_host")
        return t

    def __del__(self):
        if hasattr(self, "_h") and self._h:
            _lib.tt_tensor_destroy(self._h)
            self._h = None

    @property
    def shape(self):
        ndim = _lib.tt_tensor_ndim(self._h)
        shp = _lib.tt_tensor_shape(self._h)
        return tuple(int(shp[i]) for i in range(ndim))

    @property
    def device(self):
        return "cpu" if _lib.tt_tensor_device(self._h) == DEVICE_CPU else "cuda"

    def _binary(self, other, fn, name):
        out = c_void_p()
        _check(fn(_ctx, self._h, other._h, byref(out)), name)
        return Tensor(out.value)

    def add(self, other): return self._binary(other, _lib.tt_add, "tt_add")
    def sub(self, other): return self._binary(other, _lib.tt_sub, "tt_sub")
    def mul(self, other): return self._binary(other, _lib.tt_mul, "tt_mul")
    def div(self, other): return self._binary(other, _lib.tt_div, "tt_div")

    def add_scalar(self, scalar):
        out = c_void_p()
        _check(_lib.tt_add_scalar(_ctx, self._h, c_float(scalar), byref(out)), "tt_add_scalar")
        return Tensor(out.value)

    def mul_scalar(self, scalar):
        out = c_void_p()
        _check(_lib.tt_mul_scalar(_ctx, self._h, c_float(scalar), byref(out)), "tt_mul_scalar")
        return Tensor(out.value)

    def matmul(self, other):
        out = c_void_p()
        _check(_lib.tt_matmul(_ctx, self._h, other._h, byref(out)), "tt_matmul")
        return Tensor(out.value)

    def sum(self):
        out = c_float()
        _check(_lib.tt_sum(_ctx, self._h, byref(out)), "tt_sum")
        return float(out.value)

    def mean(self):
        out = c_float()
        _check(_lib.tt_mean(_ctx, self._h, byref(out)), "tt_mean")
        return float(out.value)

    def to(self, device):
        out = c_void_p()
        _check(_lib.tt_tensor_to_device(_ctx, self._h, _device_code(device), byref(out)), "tt_tensor_to_device")
        return Tensor(out.value)

    def tolist(self):
        n = int(_lib.tt_tensor_numel(self._h))
        data = (c_float * n)()
        _check(_lib.tt_tensor_copy_to_host(_ctx, self._h, data, c_size_t(n)), "tt_tensor_copy_to_host")
        return [float(x) for x in data]

    def numpy(self):
        if np is None:
            raise RuntimeError("NumPy is not installed")
        n = int(_lib.tt_tensor_numel(self._h))
        data = (c_float * n)()
        _check(_lib.tt_tensor_copy_to_host(_ctx, self._h, data, c_size_t(n)), "tt_tensor_copy_to_host")
        arr = np.ctypeslib.as_array(data).reshape(self.shape)
        return arr.copy()
