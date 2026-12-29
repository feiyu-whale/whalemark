#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""hwrand.py — 硬件真随机源（RDSEED 优先 → RDRAND → /dev/urandom 兜底）

用法：
  from hwrand import seed64, seed32, fill
  numpy: rng = np.random.default_rng(seed64())
"""
import ctypes
import os

_LIB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "libhwrand.so")
_lib = None
try:
    _lib = ctypes.CDLL(_LIB)
    _lib.hw_fill.argtypes = [ctypes.c_char_p, ctypes.c_long]
    _lib.hw_fill.restype = ctypes.c_int
    _lib.hw_probe.restype = ctypes.c_int
except OSError:
    _lib = None


def available():
    """返回 1=RDSEED, 2=仅RDRAND, 0=硬件不可用"""
    return _lib.hw_probe() if _lib else 0


def fill(n):
    """n 字节硬件随机；失败回退 os.urandom"""
    if _lib:
        buf = ctypes.create_string_buffer(n)
        if _lib.hw_fill(buf, n) == 0:
            return buf.raw
    return os.urandom(n)


def seed64():
    return int.from_bytes(fill(8), "little")


def seed32():
    return int.from_bytes(fill(4), "little") & 0x7FFFFFFF
