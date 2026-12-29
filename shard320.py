#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""shard320.py — (320,4) 纠删分片（GF(2^16) 上的里德-所罗门）

老爹 2026-12-21 定案的尺寸：
  - 整图 5% 面积 = 150676 px²（1179x2556 手机截图）
  - 切成 16 块 → 每块 97px 见方
  - 按 96px 铺满整张画布 → 13 列 x 27 行 = 351 块（约 320 多块）
  - 每块只藏 32 位；**任意 4 块凑齐的 128 位可以还原完整信息**

结构：
  128 位 = 8 个 16 位符号
  lane0 = 符号 0..3，lane1 = 符号 4..7
  每块 = (lane0 的求值 << 16) | lane1 的求值   → 32 位
  求值点 x = 1..320

载荷：61 位(uid32+hours21+crc8) + 16 位 crc16 + 51 位随机填充 = 128 位
"""
import random

# ---------- GF(2^16) ----------
_POLY = 0x1100B          # 本原多项式
_N = 1 << 16
EXP = [0] * (2 * _N)
LOG = [0] * _N
_x = 1
for _i in range(_N - 1):
    EXP[_i] = _x
    LOG[_x] = _i
    _x <<= 1
    if _x & _N:
        _x ^= _POLY
EXP[_N - 1] = EXP[0]
for _i in range(_N, 2 * _N):
    EXP[_i] = EXP[_i - (_N - 1)]


def gmul(a, b):
    if a == 0 or b == 0:
        return 0
    return EXP[LOG[a] + LOG[b]]


def gdiv(a, b):
    if b == 0:
        raise ZeroDivisionError("GF(2^16) div by 0")
    if a == 0:
        return 0
    return EXP[(LOG[a] - LOG[b]) % (_N - 1)]


# ---------- (320,4) RS ----------
N_BLOCKS = 320
K_NEED = 4
XS = list(range(1, N_BLOCKS + 1))


def _eval(coeffs, x):
    r = 0
    for c in reversed(coeffs):
        r = gmul(r, x) ^ c
    return r


def rs_encode(symbols8):
    """8 个 16 位符号 -> 320 个 32 位分片"""
    assert len(symbols8) == 8
    lane0, lane1 = symbols8[:4], symbols8[4:]
    out = []
    for x in XS:
        out.append((_eval(lane0, x) << 16) | _eval(lane1, x))
    return out


def _interp(points):
    """拉格朗日插值，返回系数（低位在前）"""
    k = len(points)
    co = [0] * k
    for a in range(k):
        xa, ya = points[a]
        num = [1]
        den = 1
        for b in range(k):
            if b == a:
                continue
            xb = points[b][0]
            new = [0] * (len(num) + 1)
            for i, c in enumerate(num):
                new[i + 1] ^= c
                new[i] ^= gmul(c, xb)
            num = new
            den = gmul(den, xa ^ xb)
        sc = gdiv(ya, den)
        for i in range(len(num)):
            co[i] ^= gmul(num[i], sc)
    return co


def rs_decode(shard_map):
    """{块号: 32位整数}，取任意 4 块 -> 8 个 16 位符号"""
    idxs = sorted(shard_map.keys())[:K_NEED]
    if len(idxs) < K_NEED:
        raise ValueError("需要至少 4 块，只有 %d" % len(idxs))
    l0 = _interp([(XS[i], shard_map[i] >> 16) for i in idxs])
    l1 = _interp([(XS[i], shard_map[i] & 0xFFFF) for i in idxs])
    while len(l0) < K_NEED:
        l0.append(0)
    while len(l1) < K_NEED:
        l1.append(0)
    return l0 + l1


# ---------- 载荷（与现有 wm_service 一致） ----------
EPOCH = 1735689600


def _crc8(bits):
    crc = 0
    for ch in bits:
        crc ^= (int(ch) << 7)
        for _ in range(8):
            crc = ((crc << 1) ^ 0x07) & 0xFF if crc & 0x80 else (crc << 1) & 0xFF
    return format(crc, "08b")


def _crc16(bits):
    crc = 0xFFFF
    for ch in bits:
        crc ^= (int(ch) << 15)
        for _ in range(16):
            crc = ((crc << 1) ^ 0x1021) & 0xFFFF if crc & 0x8000 else (crc << 1) & 0xFFFF
    return format(crc, "016b")


def pack(uid, ts):
    hours = (int(ts) - EPOCH) // 3600
    u = format(int(uid) & 0xFFFFFFFF, "032b")
    h = format(hours & 0x1FFFFF, "021b")
    return u + h + _crc8(u + h)


def unpack(bits61):
    if len(bits61) != 61:
        return None
    u, h, c = bits61[:32], bits61[32:53], bits61[53:]
    if _crc8(u + h) != c:
        return None
    return int(u, 2), EPOCH + int(h, 2) * 3600


def payload_to_128(uid, ts, salt=None):
    p = pack(uid, ts)
    if salt is None:
        salt = random.getrandbits(51)
    bits = p + _crc16(p) + format(salt & ((1 << 51) - 1), "051b")
    assert len(bits) == 128
    return bits


def to_shards(bits128):
    """128 位 -> 320 个 32 位字符串"""
    syms = [int(bits128[i:i + 16], 2) for i in range(0, 128, 16)]
    vals = rs_encode(syms)
    return [format(v, "032b") for v in vals]


def from_shards(shard_map):
    """{块号: 32位字符串} -> 128 位；校验失败返回 None"""
    try:
        m = {i: int(s, 2) for i, s in shard_map.items()}
        syms = rs_decode(m)
    except Exception:
        return None
    bits = "".join(format(v, "016b") for v in syms)
    if _crc16(bits[:61]) != bits[61:77]:
        return None
    if unpack(bits[:61]) is None:
        return None
    return bits


if __name__ == "__main__":
    ok = tot = 0
    for _ in range(200):
        uid = random.randint(1, 99999)
        ts = 1766142000 + random.randint(0, 86400 * 30)
        b128 = payload_to_128(uid, ts)
        sh = to_shards(b128)
        assert len(sh) == 320 and all(len(s) == 32 for s in sh)
        pick = random.sample(range(320), 4)
        back = from_shards({i: sh[i] for i in pick})
        tot += 1
        # pack 把 ts 截断到整小时
        want = (uid, EPOCH + ((ts - EPOCH) // 3600) * 3600)
        ok += int(back is not None and unpack(back[:61]) == want)
    print("320块 任意4块还原: %d/%d" % (ok, tot))

    bad = 0
    for _ in range(60):
        uid, ts = 12345, 1766200000
        b128 = payload_to_128(uid, ts, salt=7)
        sh = to_shards(b128)
        pick = random.sample(range(320), 4)
        back = from_shards({i: sh[i] for i in pick})
        if back is None:
            bad += 1
    print("随机4块失败数: %d/60" % bad)
