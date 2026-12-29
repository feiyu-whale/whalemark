#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""attacks.py — 攻击场景组合库（2026-12-21 老爹定）

思路：不是每次随机抽一堆原子攻击，而是**先选一个真实场景档，再按档执行整套组合**。
这样模型学到的是「组合在一起的损伤」，而不是各打各的。

原子（atom）：
  几何 : persp 透视 / rot 旋转 / crop 裁切 / resample 重采样往返
  光学 : moire 摩尔纹 / blur 失焦 / motion 抖动 / vignette 暗角 / glare 反光
  色彩 : color 色温伽马对比度
  遮挡 : blend 叠深底 / glass 玻璃 / text 文字
  噪声 : noise 传感器噪声
  压缩 : jpeg 二次压缩

场景档（profile）：
  clean       干净出图（只 blend + jpeg）
  page        页面遮挡（blend + text + glass + jpeg）
  crop        裁剪攻击（crop + rot + blend + jpeg）
  photo_light 轻屏摄（小透视 + 小摩尔 + 色偏 + 轻模糊 + 噪声 + jpeg85）
  photo_mid   中屏摄（透视 + 摩尔 + 色偏 + 抖动 + 噪声 + jpeg70）
  photo_heavy 重屏摄（大透视 + 大摩尔 + 色偏 + 失焦 + 抖动 + 暗角 + 反光 + jpeg55）
  photo_crop  屏摄+裁剪
  photo_page  屏摄+页面遮挡
  combo_all   全叠加（最狠）
"""
import io
import math
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont


# ---------------- 几何 ----------------

def _perspective(im, strength, rng):
    """透视变形：相机不垂直屏幕。strength = 相对短边的比例。"""
    w, h = im.size
    s = strength * min(w, h)
    j = [(rng.uniform(-s, s), rng.uniform(-s, s)) for _ in range(4)]
    data = [
        j[0][0], j[0][1],
        j[1][0] + w, j[1][1],
        j[2][0] + w, j[2][1] + h,
        j[3][0], j[3][1] + h,
    ]
    return im.transform((w, h), Image.QUAD, data=data, resample=Image.BILINEAR)


def _rotate(im, rng, heavy=False):
    if rng.random() < 0.15:
        ang = float(rng.choice([90, 180, 270]))
    else:
        ang = float(rng.uniform(-25, 25)) if heavy else float(rng.uniform(-12, 12))
    im = im.rotate(ang, resample=rng.choice([Image.BILINEAR, Image.BICUBIC]), expand=False)
    if rng.random() < 0.5:
        im = im.rotate(float(rng.uniform(-4, 4)), resample=Image.BILINEAR, expand=False)
    return im


def _flip(im, rng):
    """水平/垂直/对角翻转（模拟镜像、转发翻转）"""
    r = rng.random()
    if r < 0.4:
        return im.transpose(Image.FLIP_LEFT_RIGHT)
    if r < 0.75:
        return im.transpose(Image.FLIP_TOP_BOTTOM)
    return im.transpose(Image.TRANSPOSE)


def _crop(im, rng, keep_lo=0.35, keep_hi=1.0):
    w, h = im.size
    keep = rng.uniform(keep_lo, keep_hi)
    cw = max(24, int(w * keep))
    ch = max(24, int(h * keep))
    x = int(rng.integers(0, max(1, w - cw + 1)))
    y = int(rng.integers(0, max(1, h - ch + 1)))
    return im.crop((x, y, x + cw, y + ch))


def _micro_scale(im, rng, lo=0.97, hi=1.03):
    """微缩放：模拟转发/截图/页面缩放造成的 1~3% 重采样（双线性）"""
    w, h = im.size
    s = float(rng.uniform(lo, hi))
    nw = max(8, int(round(w * s)))
    nh = max(8, int(round(h * s)))
    flt = rng.choice([Image.BILINEAR, Image.BICUBIC, Image.LANCZOS])
    return im.resize((nw, nh), flt).resize((w, h), Image.BILINEAR)


def _resample(im, rng):
    w, h = im.size
    for _ in range(int(rng.integers(1, 3))):
        s = rng.uniform(0.5, 2.0)
        flt = rng.choice([Image.BILINEAR, Image.BICUBIC, Image.LANCZOS])
        im = im.resize((max(24, int(round(w * s))), max(24, int(round(h * s)))), flt)
        im = im.resize((w, h), flt)
    return im


# ---------------- 光学 ----------------

def _moire(im, rng, amp_lo=0.06, amp_hi=0.26):
    """摩尔纹：两层不同频率正弦栅格，模拟像素栅格与传感器干涉。"""
    a = np.asarray(im, dtype=np.float32)
    h, w, _ = a.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    period = float(rng.uniform(1.8, 4.5))
    ang = float(rng.uniform(0, math.pi))
    ph = float(rng.uniform(0, 2 * math.pi))
    g1 = np.sin((xx * math.cos(ang) + yy * math.sin(ang)) * (2 * math.pi / period) + ph)
    g2 = np.sin((xx * math.sin(ang) - yy * math.cos(ang))
                * (2 * math.pi / (period * rng.uniform(1.2, 1.6))) + ph * 1.7)
    amp = float(rng.uniform(amp_lo, amp_hi)) * 127.5
    m = (0.6 * g1 + 0.4 * g2)[:, :, None] * amp
    return Image.fromarray((a + m).clip(0, 255).astype(np.uint8))


def _blur(im, rng, lo=0.3, hi=1.2):
    return im.filter(ImageFilter.GaussianBlur(radius=float(rng.uniform(lo, hi))))


def _motion(im, rng, len_lo=2, len_hi=9):
    """抖动模糊：水平方向拖影（拍照时手抖）"""
    n = int(rng.integers(len_lo, len_hi + 1))
    ang = float(rng.uniform(0, math.pi))
    a = np.asarray(im, dtype=np.float32)
    acc = np.zeros_like(a)
    h, w, _ = a.shape
    for i in range(n):
        d = i - n // 2
        dx = int(round(d * math.cos(ang)))
        dy = int(round(d * math.sin(ang)))
        acc += np.roll(np.roll(a, dy, axis=0), dx, axis=1)
    return Image.fromarray((acc / n).clip(0, 255).astype(np.uint8))


def _vignette(im, rng):
    """暗角：镜头边缘衰减"""
    a = np.asarray(im, dtype=np.float32)
    h, w, _ = a.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy = w / 2.0, h / 2.0
    r = np.sqrt(((xx - cx) / cx) ** 2 + ((yy - cy) / cy) ** 2)
    strength = float(rng.uniform(0.15, 0.45))
    mask = np.clip(1.0 - strength * np.clip(r - 0.35, 0, None) ** 1.4, 0, 1)
    return Image.fromarray((a * mask[:, :, None]).clip(0, 255).astype(np.uint8))


def _glare(im, rng):
    """屏幕反光：一块柔和亮斑（拍摄时环境光反射）"""
    a = np.asarray(im, dtype=np.float32)
    h, w, _ = a.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx = float(rng.uniform(0, w))
    cy = float(rng.uniform(0, h))
    rad = float(rng.uniform(0.25, 0.65)) * min(w, h)
    g = np.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (2 * rad * rad)))
    amp = float(rng.uniform(0.10, 0.35))
    add = (g[:, :, None] * amp * (255.0 - a))
    return Image.fromarray((a + add).clip(0, 255).astype(np.uint8))


# ---------------- 色彩 ----------------


def _sharpen(im, rng, lo=0.3, hi=1.2):
    # 平台/美图自动锐化（UnsharpMask）
    from PIL import ImageFilter as _IF
    return im.filter(_IF.UnsharpMask(radius=float(rng.uniform(1.0, 2.5)),
                                     percent=int(rng.uniform(60, 220)),
                                     threshold=int(rng.uniform(0, 6))))


def _contrast(im, rng, lo=0.85, hi=1.5):
    # 美图式对比度拉扯（逐通道线性拉伸）
    import numpy as np
    a = np.asarray(im, dtype=np.float32) / 255.0
    c = float(rng.uniform(lo, hi))
    a = (a - 0.5) * c + 0.5
    # 轻微偏移模拟亮度/黑位漂移
    a = a + float(rng.uniform(-0.05, 0.05))
    return Image.fromarray((a.clip(0, 1) * 255).astype(np.uint8))


def _saturate(im, rng, lo=0.8, hi=1.6):
    # 饱和度升降
    import numpy as np
    a = np.asarray(im, dtype=np.float32)
    g = (a[:, :, 0] * 0.299 + a[:, :, 1] * 0.587 + a[:, :, 2] * 0.114)[:, :, None]
    s = float(rng.uniform(lo, hi))
    a = g + (a - g) * s
    return Image.fromarray(a.clip(0, 255).astype(np.uint8))


def _vignette(im, rng, lo=0.3, hi=0.8):
    # 美图暗角（压边）
    import numpy as np
    w, h = im.size
    a = np.asarray(im, dtype=np.float32)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    cx, cy = w / 2.0, h / 2.0
    r = np.sqrt(((xx - cx) / max(cx, 1)) ** 2 + ((yy - cy) / max(cy, 1)) ** 2)
    k = float(rng.uniform(lo, hi))
    mask = 1.0 - k * (r ** 2).clip(0, 1)
    a = a * mask[:, :, None]
    return Image.fromarray(a.clip(0, 255).astype(np.uint8))

def _color(im, rng, g_lo=0.85, g_hi=1.35, wb_amp=0.10):
    """伽马 + 白平衡 + 对比度：屏幕色温 vs 相机白平衡"""
    a = np.asarray(im, dtype=np.float32) / 255.0
    a = np.power(np.clip(a, 0, 1), float(rng.uniform(g_lo, g_hi)))
    wb = 1.0 + rng.uniform(-wb_amp, wb_amp, 3).astype(np.float32)
    a = a * wb[None, None, :]
    c = float(rng.uniform(0.92, 1.12))
    a = (a - 0.5) * c + 0.5
    return Image.fromarray((a.clip(0, 1) * 255).astype(np.uint8))


# ---------------- 遮挡 ----------------

def _blend(im, rng, lo=0.40, hi=0.85):
    """叠深色底（页面背景是暗的，水印图在下面）"""
    w, h = im.size
    alpha = rng.uniform(lo, hi)
    base = rng.integers(4, 40)
    bg = Image.new("RGB", (w, h), (int(base), int(base + rng.integers(0, 6)),
                                   int(base + rng.integers(2, 12))))
    return Image.blend(bg, im, alpha)


def _glass(im, rng):
    w, h = im.size
    layer = im.convert("RGBA")
    gl = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(gl)
    gw = int(w * rng.uniform(0.4, 0.9)); gh = int(h * rng.uniform(0.4, 0.9))
    gx = int(rng.integers(0, max(1, w - gw))); gy = int(rng.integers(0, max(1, h - gh)))
    tone = int(rng.integers(180, 255))
    a = int(rng.uniform(0.30, 0.70) * 255)
    d.rectangle([gx, gy, gx + gw, gy + gh], fill=(tone, tone, min(255, tone + 5), a))
    d.line([(gx, gy + gh * 0.3), (gx + gw, gy + gh * 0.1)],
           fill=(255, 255, 255, int(a * 0.5)), width=max(2, gw // 30))
    return Image.alpha_composite(layer, gl).convert("RGB")


def _text(im, rng):
    w, h = im.size
    layer = im.convert("RGBA")
    txt = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(txt)
    col = (int(rng.integers(200, 255)),) * 3 + (int(rng.uniform(0.5, 0.95) * 255),)
    for _ in range(int(rng.integers(3, 9))):
        fs = int(rng.integers(max(10, h // 22), max(14, h // 8)))
        try:
            font = ImageFont.load_default(size=fs)
        except Exception:
            font = ImageFont.load_default()
        tx = int(rng.integers(0, max(1, w // 2)))
        ty = int(rng.integers(0, max(1, h - fs)))
        s = "".join(chr(int(rng.integers(0x4E00, 0x9FA5))) for _ in range(int(rng.integers(1, 5))))
        d.text((tx, ty), s, fill=col, font=font)
    return Image.alpha_composite(layer, txt).convert("RGB")


# ---------------- 噪声 / 压缩 ----------------

def _noise(im, rng, lo=3.0, hi=9.0):
    a = np.asarray(im, dtype=np.float32)
    sigma = float(rng.uniform(lo, hi))
    a = a + rng.normal(0, sigma, a.shape).astype(np.float32)
    return Image.fromarray(a.clip(0, 255).astype(np.uint8))


def _jpeg(im, quality):
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=int(quality))
    buf.seek(0)
    return Image.open(buf).convert("RGB")


# ---------------- 场景档 ----------------

def _p_clean(im, rng):
    im = _blend(im, rng, 0.5, 0.9)
    return _jpeg(im, rng.integers(70, 95))


def _p_page(im, rng):
    if rng.random() < 0.5:
        im = _glass(im, rng)
    im = _text(im, rng)
    im = _blend(im, rng, 0.45, 0.85)
    return _jpeg(im, rng.integers(55, 90))


def _p_crop(im, rng):
    im = _crop(im, rng)
    im = _rotate(im, rng)
    im = _blend(im, rng, 0.5, 0.9)
    return _jpeg(im, rng.integers(50, 90))


def _p_photo_light(im, rng):
    im = _perspective(im, rng.uniform(0.005, 0.02), rng)
    im = _moire(im, rng, 0.05, 0.14)
    im = _color(im, rng)
    im = _blur(im, rng, 0.3, 0.9)
    im = _noise(im, rng, 2.0, 5.0)
    return _jpeg(im, rng.integers(75, 92))


def _p_photo_mid(im, rng):
    im = _perspective(im, rng.uniform(0.015, 0.035), rng)
    im = _moire(im, rng, 0.10, 0.22)
    im = _color(im, rng)
    im = _blur(im, rng, 0.5, 1.3)
    im = _motion(im, rng)
    im = _noise(im, rng, 4.0, 8.0)
    return _jpeg(im, rng.integers(60, 80))


def _p_photo_heavy(im, rng):
    im = _perspective(im, rng.uniform(0.03, 0.055), rng)
    im = _moire(im, rng, 0.18, 0.30)
    im = _color(im, rng)
    im = _blur(im, rng, 0.6, 1.8)
    im = _motion(im, rng)
    im = _glare(im, rng)
    im = _vignette(im, rng)
    im = _noise(im, rng, 5.0, 10.0)
    return _jpeg(im, rng.integers(50, 70))


def _p_photo_crop(im, rng):
    im = _crop(im, rng)
    im = _perspective(im, rng.uniform(0.01, 0.03), rng)
    im = _moire(im, rng, 0.10, 0.20)
    im = _color(im, rng)
    im = _noise(im, rng, 3.0, 7.0)
    return _jpeg(im, rng.integers(55, 80))


def _p_photo_page(im, rng):
    im = _perspective(im, rng.uniform(0.01, 0.03), rng)
    im = _moire(im, rng, 0.10, 0.20)
    im = _color(im, rng)
    im = _text(im, rng)
    im = _blend(im, rng, 0.5, 0.85)
    return _jpeg(im, rng.integers(55, 80))


def _p_combo_all(im, rng):
    im = _perspective(im, rng.uniform(0.02, 0.05), rng)
    im = _moire(im, rng, 0.15, 0.28)
    im = _color(im, rng)
    im = _resample(im, rng)
    im = _crop(im, rng)
    im = _rotate(im, rng)
    im = _glass(im, rng)
    im = _text(im, rng)
    im = _blend(im, rng, 0.5, 0.85)
    im = _blur(im, rng, 0.4, 1.5)
    im = _noise(im, rng, 4.0, 9.0)
    return _jpeg(im, rng.integers(45, 70))


PROFILES = {
    "clean":       dict(w=0.06, fn=_p_clean),
    "page":        dict(w=0.12, fn=_p_page),
    "crop":        dict(w=0.10, fn=_p_crop),
    "photo_light": dict(w=0.15, fn=_p_photo_light),
    "photo_mid":   dict(w=0.18, fn=_p_photo_mid),
    "photo_heavy": dict(w=0.14, fn=_p_photo_heavy),
    "photo_crop":  dict(w=0.10, fn=_p_photo_crop),
    "photo_page":  dict(w=0.08, fn=_p_photo_page),
    "combo_all":   dict(w=0.07, fn=_p_combo_all),
}

NAMES = list(PROFILES.keys())
WEIGHTS = np.array([PROFILES[k]["w"] for k in NAMES], dtype=np.float64)
WEIGHTS = WEIGHTS / WEIGHTS.sum()


def apply_profile(im, name, rng):
    """按指定场景档攻击"""
    return PROFILES[name]["fn"](im, rng)


def random_attack(im, rng):
    """按权重随机抽一个场景档并执行，返回 (图, 档名)"""
    name = NAMES[int(rng.choice(len(NAMES), p=WEIGHTS))]
    return apply_profile(im, name, rng), name


if __name__ == "__main__":
    # 自测：每档跑一次，看都不断、尺寸都对
    im = Image.new("RGB", (256, 256), (20, 26, 40))
    d = ImageDraw.Draw(im)
    for i in range(0, 256, 16):
        d.line([(0, i), (256, i)], fill=(60, 70, 90), width=2)
    rng = np.random.default_rng(0)
    for n in NAMES:
        out = apply_profile(im, n, rng)
        print("%-13s -> %s %s  权重%.0f%%" % (n, out.size, out.mode, PROFILES[n]["w"] * 100))
    print("\n随机抽 12 次:")
    from collections import Counter
    c = Counter()
    for _ in range(12):
        _, nm = random_attack(im, rng)
        c[nm] += 1
    print(dict(c))


# ---------------- 随机交叉组合（单项 轻/重 + 随机挑选交叉） ----------------

def random_compose(im, rng, verbose=False):
    """每类攻击都有 轻/重 两档；随机挑若干类交叉叠加，返回 (图, 组合标签)。
    设计原则：
      - 每一项都可能出现，也可能不出现（随机交叉）
      - 出现时随机取 轻 或 重
      - 至少 1 项，最多 5 项
    """

    def sev(light, heavy):
        return light if rng.random() < 0.5 else heavy

    # 每一项都是 (名字, 以 sev 为 light/heavy 调用)
    ops = []

    def add(name, fn, p=0.5):
        if rng.random() < p:
            ops.append((name, fn))

    # 几何
    add("persp", lambda: _perspective(im, sev(rng.uniform(0.005, 0.02), rng.uniform(0.03, 0.055)), rng), 0.55)
    add("rot", lambda: _rotate(im, rng, heavy=sev(False, True)), 0.35)
    add("crop", lambda: _crop(im, rng, *((0.70, 1.0) if rng.random() < 0.5 else (0.35, 0.70))), 0.40)
    add("resamp", lambda: _resample(im, rng), 0.25)
    add("micscale", lambda: _micro_scale(im, rng, *((0.98, 1.02) if rng.random() < 0.5 else (0.95, 1.05))), 0.45)
    # 光学
    add("moire", lambda: _moire(im, rng, *((0.05, 0.14) if rng.random() < 0.5 else (0.18, 0.30))), 0.50)
    add("blur", lambda: _blur(im, rng, *((0.3, 0.9) if rng.random() < 0.5 else (0.6, 1.8))), 0.50)
    add("motion", lambda: _motion(im, rng, *((2, 5) if rng.random() < 0.5 else (5, 9))), 0.40)
    add("vign", lambda: _vignette(im, rng), 0.30)
    add("glare", lambda: _glare(im, rng), 0.30)
    # 色彩
    add("color", lambda: _color(im, rng, *((0.95, 1.15, 0.05) if rng.random() < 0.5 else (0.85, 1.35, 0.10))), 0.55)
    # 遮挡
    add("blend", lambda: _blend(im, rng, *((0.55, 0.90) if rng.random() < 0.5 else (0.40, 0.85))), 0.50)
    add("glass", lambda: _glass(im, rng), 0.25)
    add("text", lambda: _text(im, rng), 0.35)
    # 噪声 / 压缩
    add("noise", lambda: _noise(im, rng, *((2.0, 5.0) if rng.random() < 0.5 else (5.0, 10.0))), 0.55)
    add("jpeg", lambda: _jpeg(im, int(rng.integers(75, 95) if rng.random() < 0.5 else rng.integers(45, 70))), 0.85)

    if not ops:
        ops.append(("jpeg", lambda: _jpeg(im, int(rng.integers(45, 95)))))
    if len(ops) > 5:
        idx = rng.choice(len(ops), size=5, replace=False)
        ops = [ops[i] for i in sorted(idx)]

    out = im
    for _, fn in ops:
        out = fn()
    tag = "+".join(n for n, _ in ops)
    return out, tag


# ---------------- 几何为主的特训组合（2026-12-22 老爹定） ----------------
def random_compose_geo(im, rng):
    """几何攻击为主：crop / rot / persp 各占大头，同时混入擅长的非几何攻击保持不遗忘。
       返回 (图, 标签)。"""
    ops = []

    def add(name, fn, p):
        if rng.random() < p:
            ops.append((name, fn))

    # —— 几何主攻（必上或高概率）——
    add("crop",  lambda: _crop(im, rng, 0.40, 0.75), 0.85)
    add("rot",   lambda: _rotate(im, rng, heavy=True), 0.80)
    add("persp", lambda: _perspective(im, rng.uniform(0.02, 0.05), rng), 0.65)
    # 几何家族其它
    add("resamp",   lambda: _resample(im, rng), 0.35)
    add("micscale", lambda: _micro_scale(im, rng, 0.96, 1.04), 0.35)

    # —— 擅长的非几何：混着练，稳住旧知 ——
    add("blur",   lambda: _blur(im, rng, 0.3, 0.9), 0.30)
    add("motion", lambda: _motion(im, rng, 2, 5), 0.30)
    add("noise",  lambda: _noise(im, rng, 2.0, 5.0), 0.30)
    add("color",  lambda: _color(im, rng, 0.95, 1.15, 0.05), 0.35)
    add("moire",  lambda: _moire(im, rng, 0.05, 0.14), 0.25)
    add("blend",  lambda: _blend(im, rng, 0.55, 0.90), 0.25)
    add("glass",  lambda: _glass(im, rng), 0.20)
    add("text",   lambda: _text(im, rng), 0.20)
    add("glare",  lambda: _glare(im, rng), 0.15)
    add("vign",   lambda: _vignette(im, rng), 0.15)
    add("jpeg",   lambda: _jpeg(im, int(rng.integers(60, 90))), 0.50)

    if not ops:
        ops.append(("crop", lambda: _crop(im, rng, 0.6, 0.9)))

    out = im
    for _, fn in ops:
        out = fn()
    tag = "+".join(n for n, _ in ops)
    return out, tag



def _chat_compress(im, rng, kind):
    """聊天软件压缩：缩到短边<=1080 + JPEG q60-85（模拟微信/QQ 发图）"""
    w, h = im.size
    m = max(w, h)
    cap = 1080 if kind == "wx" else 1280
    if m > cap:
        f = cap / float(m)
        im = im.resize((max(1, int(w * f)), max(1, int(h * f))), Image.LANCZOS)
    q = int(rng.integers(60, 86))
    buf = io.BytesIO(); im.save(buf, "JPEG", quality=q); buf.seek(0)
    return Image.open(buf).convert("RGB")


def _screenshot(im, rng):
    """截图感：缩一档再放大回来 + 轻微模糊"""
    w, h = im.size
    f = float(rng.uniform(0.75, 0.95))
    small = im.resize((max(1, int(w * f)), max(1, int(h * f))), Image.BILINEAR)
    return small.resize((w, h), Image.BILINEAR)


def _downscale_up(im, rng):
    """强制缩放：缩到 0.5~0.8 再拉回原尺寸"""
    w, h = im.size
    f = float(rng.uniform(0.5, 0.8))
    small = im.resize((max(1, int(w * f)), max(1, int(h * f))), Image.BICUBIC)
    return small.resize((w, h), Image.BICUBIC)

def _shrink_jpeg(im, rng):
    """真实微信链路：缩到 0.45~0.85 再 JPEG q60-85（缩完不放大）
    —— 2026-12-24 拆因子实测：单独缩放无害、单独 JPEG 无害，
       「缩到 54px 后 JPEG q70」才要命（正确块 102 -> 9）。
    """
    w, h = im.size
    f = float(rng.uniform(0.45, 0.85))
    im = im.resize((max(1, int(w * f)), max(1, int(h * f))), Image.LANCZOS)
    q = int(rng.integers(60, 86))
    buf = io.BytesIO(); im.save(buf, "JPEG", quality=q); buf.seek(0)
    out = Image.open(buf).convert("RGB")
    return out.resize((w, h), Image.BICUBIC)


_ATK_BAG = set()
_ATK_ROUND = 0

def random_compose_geo2(im, rng):
    """几何分档特训（2026-12-22 晚老爹定）：
       - 旋转按角度分档：小(±5) / 中(±15) / 大(±30) / 整 90 的倍数
       - 加翻转（水平/垂直/对角）
       - crop / persp 并行
       - 非几何长项少量混入，防遗忘
    """
    ops = []

    # 【B1 2026-12-25 老爹定】攻击项也一轮用完再解禁：
    #   每个攻击名抽到一次就从本轮袋子里拿走，全部项都抽过一遍才重新装袋。
    #   目的：不让某个攻击被抽太多次、其他项完全没练到。
    global _ATK_BAG, _ATK_ROUND
    if not _ATK_BAG:
        _ATK_BAG = set()
        _ATK_ROUND += 1
    _BAG = _ATK_BAG

    def add(name, fn, p):
        if name in _BAG:
            return
        if rng.random() < p:
            _BAG.add(name)
            ops.append((name, fn))

    # —— 旋转：分档 + 90 倍数 ——
    def _rot_tier():
        r = rng.random()
        if r < 0.30:
            ang = float(rng.uniform(-5, 5))
        elif r < 0.55:
            ang = float(rng.uniform(-15, 15))
        elif r < 0.75:
            ang = float(rng.uniform(-30, 30))
        else:
            ang = float(rng.choice([90, 180, 270, -90, -180]))
        if abs(ang) >= 89:
            return im.rotate(ang, resample=Image.BILINEAR, expand=True)
        return im.rotate(ang, resample=rng.choice([Image.BILINEAR, Image.BICUBIC]), expand=False)

    add("rot",   lambda: _rot_tier(), 0.90)
    add("crop",  lambda: _crop(im, rng, 0.45, 0.85), 0.80)
    add("persp", lambda: _perspective(im, rng.uniform(0.005, 0.02), rng), 0.70)
    add("flip",  lambda: _flip(im, rng), 0.45)

    add("resamp",   lambda: _resample(im, rng), 0.30)
    add("micscale", lambda: _micro_scale(im, rng, 0.96, 1.04), 0.30)

    # 非几何长项：轻轻混入
    add("blur",   lambda: _blur(im, rng, 0.3, 0.9), 0.20)
    add("motion", lambda: _motion(im, rng, 2, 5), 0.20)
    add("noise",  lambda: _noise(im, rng, 2.0, 5.0), 0.20)
    add("color",  lambda: _color(im, rng, 0.95, 1.15, 0.05), 0.20)
    add("moire",  lambda: _moire(im, rng, 0.05, 0.14), 0.15)
    add("blend",  lambda: _blend(im, rng, 0.55, 0.90), 0.15)
    add("text",   lambda: _text(im, rng), 0.15)
    add("jpeg",   lambda: _jpeg(im, int(rng.integers(50, 95))), 0.70)
    add("sharpen", lambda: _sharpen(im, rng), 0.35)
    add("contrast", lambda: _contrast(im, rng), 0.30)
    add("saturate", lambda: _saturate(im, rng), 0.25)
    add("vignette", lambda: _vignette(im, rng), 0.20)

    # 2026-12-23 老爹定：真实链路噪声层（微信压缩/缩放/截图/JPEG）
    add("chat_wx",  lambda: _chat_compress(im, rng, "wx"), 0.30)
    add("chat_qq",  lambda: _chat_compress(im, rng, "qq"), 0.30)
    add("screen",   lambda: _screenshot(im, rng), 0.25)
    add("downscale", lambda: _downscale_up(im, rng), 0.30)
    add("shrink_jpeg", lambda: _shrink_jpeg(im, rng), 0.35)

    if not ops:
        ops.append(("rot", lambda: im.rotate(float(rng.uniform(-15, 15)), resample=Image.BILINEAR)))

    out = im
    for _, fn in ops:
        out = fn()
    tag = "+".join(n for n, _ in ops)
    return out, tag


def compose_selftest():
    im = Image.new("RGB", (256, 256), (30, 40, 60))
    rng = np.random.default_rng(3)
    seen = {}
    for _ in range(200):
        o, tag = random_compose(im, rng)
        seen[tag] = seen.get(tag, 0) + 1
        assert o.size == (256, 256)
    print("random_compose 200 次全部尺寸正常，组合种类 =", len(seen))
    for k in list(seen)[:8]:
        print("  ", k, seen[k])
