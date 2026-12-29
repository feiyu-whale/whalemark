#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""wm_service_v16.py — v16 整图 320 块水印服务（替换旧 v1 256 整图版）

与旧服务接口完全一致：
  GET  /gen?uid=123&ts=...&w=...&h=...  -> PNG（可选 fmt=jpg）
  POST /decode  (body=图片字节)          -> {"ok":true,"present":..,"uid":..,"ts":..}
  GET  /health
载荷：uid(32)+days(12)+时辰(4)+时辰副本(4)+奇偶(4)+uid5副本(5)=61 位
       再 +crc16+51 位副本 = 128 位 → RS(320,8) → 每块 BCH(31,16) → 32 位 → 96px 块
"""
import io
import os
import sys
import time
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import shard320_v2 as S
import bch31_16 as BCH
import cn_patterns as CP
import train_wm13 as T13
from trustmark.unet import Unet1, SecretDecoder

TORCH_THREADS = int(os.environ.get("WM_THREADS", "2"))
torch.set_num_threads(TORCH_THREADS)

CKPT = os.environ.get("WM_CKPT", "./ckpt/last.pt")
RES, SECRET_LEN, NDOWN, WIDTH = 96, 32, 3, 32
IMG_W, IMG_H = 1179, 2556

_lock = threading.Lock()
_model = None
_rng = np.random.default_rng()


def load_model():
    global _model
    if _model is None:
        enc = Unet1(resolution=RES, secret_len=SECRET_LEN, width=WIDTH,
                    ndown=NDOWN, nmiddle=1, activ="silu")
        dec = SecretDecoder(arch="resnet50", secret_len=SECRET_LEN, resolution=224)
        ck = torch.load(CKPT, map_location="cpu")
        enc.load_state_dict(ck["enc"]); dec.load_state_dict(ck["dec"])
        enc.eval(); dec.eval()
        _model = (enc, dec)
    return _model


def _mk_cover_tile():
    base = T13.make_base_batch(1, RES)
    tex = CP.make_composite(RES, RES, kinds=[("long", 1.0), ("yun", 0.4)],
                            alpha=120, color=(200, 170, 120),
                            seed=int(_rng.integers(0, 9999)))
    im = Image.fromarray(T13.to_uint8(base[0])).convert("RGBA")
    im = Image.alpha_composite(im, tex).convert("RGB")
    return im


def _w32_of(lg):
    w = 0
    for k in range(32):
        if lg[k].item() > 0:
            w |= 1 << (31 - k)
    return w


def embed(uid, ts, w=IMG_W, h=IMG_H):
    """生成一张 w×h 的带水印图（96px 块按网格铺满，可铺区域 cols×rows 块）"""
    enc, _ = load_model()
    ts = int(time.time()) if ts is None else int(ts)
    b128 = S.payload_to_128(int(uid), ts)
    sh = S.to_shards16(b128)                       # 320 个 16 位分片
    cols, rows = w // RES, h // RES
    canvas = Image.new("RGB", (w, h), (12, 15, 24))
    idx = 0
    for gy in range(rows):
        for gx in range(cols):
            if idx >= 320:
                break
            cov = _mk_cover_tile()
            cw = BCH.encode_block(int(sh[idx]))
            sec = torch.tensor([[float((cw >> (31 - j)) & 1) for j in range(32)]])
            ct = T13.to_tensor(cov, RES).unsqueeze(0)
            with torch.no_grad():
                stego = enc(ct, sec).clamp(-1, 1)
            canvas.paste(Image.fromarray(T13.to_uint8(stego[0])), (gx * RES, gy * RES))
            idx += 1
        if idx >= 320:
            break
    return canvas, S.pack(int(uid), ts)


def decode_img(img):
    """按 96 网格切块解码 → RS 还原 → (uid, ts) 或 None"""
    _, dec = load_model()
    img = img.convert("RGB")
    w, h = img.size
    cols, rows = w // RES, h // RES
    good = {}
    idx = 0
    for gy in range(rows):
        for gx in range(cols):
            if idx >= 320:
                break
            blk = img.crop((gx * RES, gy * RES, (gx + 1) * RES, (gy + 1) * RES))
            t = T13.to_tensor(blk, RES).unsqueeze(0)
            with torch.no_grad():
                lg = dec(t)[0]
            m, ok = BCH.decode_block(_w32_of(lg))
            if ok:
                good[idx] = m
            idx += 1
        if idx >= 320:
            break
    if len(good) < 8:
        return None
    back = S.from_shards(good)
    if back is None:
        return None
    return S.unpack(back[:61])


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *a):
        pass

    def _send(self, code, body, ctype="application/json"):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    CACHE = {}
    CACHE_ORDER = []
    CACHE_MAX = 20

    def do_GET(self):
        u = urlparse(self.path)
        q = parse_qs(u.query)
        if u.path == "/gen":
            try:
                uid = int(q.get("uid", ["0"])[0])
                ts = int(q.get("ts", ["0"])[0]) or None
                try:
                    gw = int(q.get("w", ["0"])[0]) or IMG_W
                    gh = int(q.get("h", ["0"])[0]) or IMG_H
                except Exception:
                    gw, gh = IMG_W, IMG_H
                ts_eff = int(ts) if ts else int(time.time())
                key = (uid, ts_eff // 7200, gw, gh)      # 时辰级缓存
                cached = Handler.CACHE.get(key)
                if cached is None:
                    with _lock:
                        img, _bits = embed(uid, ts, gw, gh)
                    buf = io.BytesIO()
                    img.save(buf, "PNG", optimize=False)
                    cached = buf.getvalue()
                    Handler.CACHE[key] = cached
                    Handler.CACHE_ORDER.append(key)
                    while len(Handler.CACHE_ORDER) > Handler.CACHE_MAX:
                        k0 = Handler.CACHE_ORDER.pop(0)
                        Handler.CACHE.pop(k0, None)
                if q.get("fmt", [""])[0] == "jpg":
                    b2 = io.BytesIO()
                    Image.open(io.BytesIO(cached)).save(b2, "JPEG", quality=88)
                    self._send(200, b2.getvalue(), "image/jpeg")
                else:
                    self._send(200, cached, "image/png")
            except Exception as e:
                self._send(500, json.dumps({"err": str(e)}).encode(), "application/json")
            return
        if u.path == "/health":
            self._send(200, b'{"ok":true,"v":"v16"}')
            return
        self._send(404, b'{"err":"not found"}')

    def do_POST(self):
        u = urlparse(self.path)
        if u.path == "/decode":
            try:
                n = int(self.headers.get("Content-Length", "0") or "0")
                raw = self.rfile.read(n) if n > 0 else b""
                img = Image.open(io.BytesIO(raw))
                res = decode_img(img)
                body = json.dumps({"ok": True, "present": res is not None,
                                   "uid": res[0] if res else None,
                                   "ts": res[1] if res else None}).encode()
                self._send(200, body, "application/json")
            except Exception as e:
                self._send(500, json.dumps({"ok": False, "err": str(e)}).encode(), "application/json")
            return
        self._send(404, b'{"err":"not found"}')


if __name__ == "__main__":
    port = int(os.environ.get("WM_PORT", "18080"))
    srv = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    print("wm_service_v16 on :%d threads=%d" % (port, TORCH_THREADS), flush=True)
    srv.serve_forever()
