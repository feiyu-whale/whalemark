#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""sync_tmpl.py - 模板同步模块（B 方案）

思路: 在 stego 图上叠一个固定的、低对比度的二维正弦模板。
解码前先用 FFT 找模板的基频峰 -> 恢复平移/旋转/缩放 -> 仿射把图摆正
-> 再送 resnet50 解码。模板对攻击者是公开的，但它给出对齐线索。
"""
import math
import numpy as np
import torch

TWO_PI = 2.0 * math.pi


def _grid(res):
    y, x = np.meshgrid(np.arange(res), np.arange(res), indexing='ij')
    return x + 0.5, y + 0.5


def make_template(res, fx=6.0, fy=6.0, amp=1.0):
    x, y = _grid(res)
    t = np.cos(TWO_PI * fx * x / res + TWO_PI * fy * y / res) \
        + np.cos(TWO_PI * fx * x / res - TWO_PI * fy * y / res)
    t = (t * 0.5 * amp).astype(np.float32)
    return torch.from_numpy(t)[None, None]


def embed(stego, tmpl, alpha=0.012):
    t = tmpl.to(stego.dtype) * alpha
    return (stego + t).clamp(-1.0, 1.0)


def find_sync(vec, res, fx, fy):
    """vec: (res,res) float 灰度 -> (dx, dy, scale, angle_deg) 或 None"""
    if vec.shape != (res, res):
        return None
    F = np.fft.fftshift(np.fft.fft2(vec))
    mag = np.abs(F)
    c = res // 2

    def peak(cx, cy, rad=3):
        x0, x1 = max(0, cx - rad), min(res, cx + rad + 1)
        y0, y1 = max(0, cy - rad), min(res, cy + rad + 1)
        sub = mag[y0:y1, x0:x1]
        i = np.unravel_index(np.argmax(sub), sub.shape)
        return y0 + i[0], x0 + i[1], float(sub[i])

    px1, py1, m1 = peak(c + int(round(fx)), c + int(round(fy)))
    px2, py2, m2 = peak(c + int(round(fx)), c - int(round(fy)))
    if m1 <= 0 or m2 <= 0:
        return None

    nx1, ny1 = c + int(round(fx)), c + int(round(fy))
    nx2, ny2 = c + int(round(fx)), c - int(round(fy))

    dx = ((px1 - nx1) + (px2 - nx2)) * 0.5 / fx * res
    dy = ((py1 - ny1) + (py2 - ny2)) * 0.5 / fy * res

    ang_meas = math.degrees(math.atan2(py1 - py2, px1 - px2))
    ang_nom = math.degrees(math.atan2(ny1 - ny2, nx1 - nx2))
    angle = ang_meas - ang_nom

    def dist(a, b):
        return math.hypot(a[0] - c, a[1] - c)

    d_meas = (dist((px1, py1), c) + dist((px2, py2), c)) * 0.5
    d_nom = (dist((nx1, ny1), c) + dist((nx2, ny2), c)) * 0.5
    scale = (d_meas / d_nom) if d_nom > 0 else 1.0
    return dx, dy, scale, angle
