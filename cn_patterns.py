#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""cn_patterns.py — 中华传统纹样生成器（纯 PIL 绘制，不依赖外部素材）

给水印图叠一层“视觉掩护”：人眼被纹样吸引，注意不到水印噪声。
提供几类常见传统纹样，可独立平铺/叠加：
  hui    回纹（几何回字形边框/地纹）
  yun    如意云纹
  shui   水波纹（鱼鳞浪）
  juan   卷草/缠枝纹
  long   龙鳞纹（鳞片+脊线，简化龙身）
  feng   凤羽纹（羽状放射）
用法：
  from cn_patterns import make_pattern
  layer = make_pattern(w, h, kind='yun', alpha=120, color=(200,170,110), seed=1)
返回 RGBA 图层。
"""
import math
import numpy as np
from PIL import Image, ImageDraw, ImageFilter


def _rgba(w, h, color, alpha):
    return Image.new("RGBA", (w, h), (int(color[0]), int(color[1]), int(color[2]), int(alpha)))


def pattern_hui(w, h, color, alpha, step=64, seed=0):
    """回纹：方形回字形连续纹（青铜器/瓷器常见的地纹边框）。"""
    im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    c = (int(color[0]), int(color[1]), int(color[2]), int(alpha))
    u = max(12, step // 4)
    for gy in range(0, h + step, step):
        for gx in range(0, w + step, step):
            # 每个单元画一个回字（螺旋方纹）
            x0, y0 = gx, gy
            wdt = 2
            pts = [
                (x0 + u, y0 + u), (x0 + step - u, y0 + u),
                (x0 + step - u, y0 + step - u), (x0 + u, y0 + step - u),
                (x0 + u, y0 + u + u),
                (x0 + step - u - u, y0 + u + u),
                (x0 + step - u - u, y0 + step - u - u),
                (x0 + u + u, y0 + step - u - u),
                (x0 + u + u, y0 + u + u + u * 0.6),
            ]
            d.line(pts, fill=c, width=wdt, joint="curve")
    return im


def pattern_yun(w, h, color, alpha, step=140, seed=0):
    """如意云纹：圆头云朵 + 卷尾。"""
    im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    c = (int(color[0]), int(color[1]), int(color[2]), int(alpha))
    rng = np.random.default_rng(seed)
    for gy in range(-step, h + step, step):
        for gx in range(-step, w + step, step):
            cx = gx + int(rng.integers(-step // 4, step // 4))
            cy = gy + int(rng.integers(-step // 4, step // 4))
            r = step // 3
            # 三个云头
            for k, (dx, dy, rr) in enumerate([(-r, 0, r), (0, -r // 2, int(r * 1.1)), (r, 0, r)]):
                d.ellipse([cx + dx - rr, cy + dy - rr, cx + dx + rr, cy + dy + rr], outline=c, width=2)
            # 卷尾
            d.arc([cx - r, cy + r // 2, cx + r, cy + r * 2], start=200, end=340, fill=c, width=2)
    return im


def pattern_shui(w, h, color, alpha, step=80, seed=0):
    """水波纹：鱼鳞式波浪。"""
    im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    c = (int(color[0]), int(color[1]), int(color[2]), int(alpha))
    for row, gy in enumerate(range(-step, h + step, step // 2)):
        off = (step // 2) if row % 2 else 0
        for gx in range(-step, w + step, step):
            d.arc([gx + off - step // 2, gy, gx + off + step // 2, gy + step], start=180, end=360,
                  fill=c, width=2)
    return im


def pattern_juan(w, h, color, alpha, step=120, seed=0):
    """卷草/缠枝纹：连续 S 形藤蔓 + 叶片。"""
    im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    c = (int(color[0]), int(color[1]), int(color[2]), int(alpha))
    rng = np.random.default_rng(seed)
    for gy in range(-step, h + step, step):
        x = -step
        y = gy
        pts = []
        while x < w + step:
            y = gy + int(math.sin(x / step * math.pi) * step // 3)
            pts.append((x, y))
            x += step // 6
        if len(pts) > 1:
            d.line(pts, fill=c, width=2, joint="curve")
        # 叶片
        for i in range(0, len(pts) - 1, 3):
            px, py = pts[i]
            rr = step // 6
            d.arc([px - rr, py - rr, px + rr, py + rr], start=int(rng.integers(0, 180)),
                  end=int(rng.integers(200, 360)), fill=c, width=2)
    return im


def pattern_long(w, h, color, alpha, step=90, seed=0):
    """龙鳞纹：鳞片扇形矩阵 + 脊线（简化龙身质感）。"""
    im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    c = (int(color[0]), int(color[1]), int(color[2]), int(alpha))
    r = step // 2
    for row, gy in enumerate(range(-step, h + step, r)):
        off = r if row % 2 else 0
        for gx in range(-step, w + step, step):
            cx = gx + off
            d.arc([cx - r, gy - r, cx + r, gy + r], start=30, end=150, fill=c, width=2)
            d.arc([cx - r, gy - r + 3, cx + r, gy + r + 3], start=30, end=150, fill=c, width=1)
    return im


def pattern_feng(w, h, color, alpha, step=160, seed=0):
    """凤羽纹：羽状放射弧线。"""
    im = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    c = (int(color[0]), int(color[1]), int(color[2]), int(alpha))
    rng = np.random.default_rng(seed)
    for gy in range(0, h + step, step):
        for gx in range(0, w + step, step):
            cx = gx + int(rng.integers(0, step // 3))
            cy = gy + int(rng.integers(0, step // 3))
            for k in range(5):
                rr = step // 4 + k * (step // 12)
                a0 = 200 + k * 8
                a1 = 340 - k * 8
                d.arc([cx - rr, cy - rr, cx + rr, cy + rr], start=a0, end=a1, fill=c, width=2)
            d.ellipse([cx - 3, cy - 3, cx + 3, cy + 3], fill=c)
    return im


KINDS = {
    "hui": pattern_hui, "yun": pattern_yun, "shui": pattern_shui,
    "juan": pattern_juan, "long": pattern_long, "feng": pattern_feng,
}


def make_pattern(w, h, kind="yun", alpha=120, color=(200, 170, 110), seed=0,
                 blur=0.0, rotate=0.0):
    """生成一类纹样图层（RGBA）。可叠多类：调用多次再 alpha_composite。"""
    fn = KINDS.get(kind, pattern_yun)
    im = fn(w, h, color, alpha, seed=seed)
    if rotate:
        im = im.rotate(rotate, resample=Image.BICUBIC, expand=False)
    if blur > 0:
        im = im.filter(ImageFilter.GaussianBlur(blur))
    return im


def make_composite(w, h, kinds=None, alpha=110, color=(200, 170, 110), seed=0):
    """叠多类纹样成一层（默认：回纹地纹 + 云纹主纹 + 水波 + 卷草）。"""
    if kinds is None:
        kinds = [("hui", 0.5), ("yun", 0.9), ("shui", 0.35), ("juan", 0.4)]
    out = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    for k, scale in kinds:
        a = int(alpha * scale)
        layer = make_pattern(w, h, kind=k, alpha=a, color=color, seed=seed + hash(k) % 1000)
        out = Image.alpha_composite(out, layer)
    return out
