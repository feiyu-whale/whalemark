# -*- coding: utf-8 -*-
"""frag.py — 残缺假脸生成（可 import，无副作用）"""
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
import pareidolia as PD


def frag_face(w, h, seed=0, alpha=100, color=(120, 135, 165), mode='half'):
    """残缺脸：生成整脸后只保留一块不规则区域，边缘羽化+斑点腐蚀，似有似无。"""
    rng = np.random.default_rng(seed)
    face = PD.make_face_rgba(w, h, seed=seed, color=color, alpha=alpha,
                             symmetric=0.8, blur=1.6, tone=0.5)
    mask = Image.new('L', (w, h), 0)
    d = ImageDraw.Draw(mask)
    if mode == 'half':
        side = int(rng.integers(0, 4))
        if side == 0:
            d.rectangle([0, 0, w, int(h * 0.55)], fill=255)
        elif side == 1:
            d.rectangle([0, int(h * 0.45), w, h], fill=255)
        elif side == 2:
            d.rectangle([0, 0, int(w * 0.55), h], fill=255)
        else:
            d.rectangle([int(w * 0.45), 0, w, h], fill=255)
    elif mode == 'corner':
        cw, ch = int(w * rng.uniform(0.45, 0.7)), int(h * rng.uniform(0.4, 0.65))
        cx = int(rng.integers(0, max(1, w - cw)))
        cy = int(rng.integers(0, max(1, h - ch)))
        d.ellipse([cx, cy, cx + cw, cy + ch], fill=255)
    mask = mask.filter(ImageFilter.GaussianBlur(int(min(w, h) * 0.12)))
    patch = np.asarray(PD._vnoise(w, h, max(6, min(w, h) // 8), rng)) * 255
    m = np.asarray(mask, np.float32)
    m = np.clip(m * 0.6 + patch * 0.4 - 40, 0, 255)
    mask = Image.fromarray(m.astype(np.uint8))
    face.putalpha(Image.fromarray(
        (np.asarray(face.split()[3], np.float32) * np.asarray(mask, np.float32) / 255).astype(np.uint8)))
    return face
