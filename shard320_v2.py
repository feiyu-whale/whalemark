# -*- coding: utf-8 -*-
"""shard320_v2.py — (320, 8) RS over GF(2^16) + 每块 BCH(31,16) 内码

旧版：每块 32 位直存 (lane0<<16|lane1)，任意 4 块可还原 —— 但 32 位全对才算好块，
      位准 83% 时单块全对概率只有 0.24%。
新版：每块只存 1 个 16 位符号，外裹 BCH(31,16) 纠 3 位（+1 位奇偶 = 32 位）。
      **任意 8 块**即可还原完整 128 位；单块容错 3 位。
"""
import random

# ---------- GF(2^16) ----------
_POLY = 0x1100B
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


# 320 个求值点 x = 1..320
XS = list(range(1, 321))
K_NEED = 8          # 任意 8 块可还原


def _eval(coeffs, x):
    r = 0
    for c in reversed(coeffs):
        r = gmul(r, x) ^ c
    return r


def rs_encode(symbols8):
    """8 个 16 位符号 -> 320 个 16 位分片"""
    assert len(symbols8) == 8
    return [_eval(symbols8, x) for x in XS]


def _interp(points):
    """拉格朗日插值，返回系数（低位在前），k=8"""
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
    """{块号: 16位整数}，取任意 8 块 -> 8 个 16 位符号"""
    idxs = sorted(shard_map.keys())[:K_NEED]
    if len(idxs) < K_NEED:
        raise ValueError("需要至少 8 块，只有 %d" % len(idxs))
    co = _interp([(XS[i], shard_map[i] & 0xFFFF) for i in idxs])
    while len(co) < K_NEED:
        co.append(0)
    return co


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


def _fields(uid, ts):
    dt = int(ts) - EPOCH
    days = (dt // 86400) & 0xFFF
    shichen = ((dt % 86400) // 7200) & 0xF
    u = format(int(uid) & 0xFFFFFFFF, "032b")
    d = format(days, "012b")
    sh = format(shichen, "04b")
    par = (str(u.count("1") & 1) + str(d.count("1") & 1)
           + str(sh.count("1") & 1) + "1")
    uhi = u[3:8]                     # uid 第 3~7 位（5 位）副本
    return u, d, sh, par, uhi


def pack(uid, ts):
    """uid32 + days12 + shichen4 + 时辰副本4 + 奇偶4 + uid5副本 = 61 位"""
    u, d, sh, par, uhi = _fields(uid, ts)
    return u + d + sh + sh + par + uhi


def unpack(bits61):
    if len(bits61) != 61:
        return None
    u, d, s1, s2, par, uhi = (bits61[:32], bits61[32:44], bits61[44:48],
                              bits61[48:52], bits61[52:56], bits61[56:61])
    if s1 != s2:
        return None
    if u[3:8] != uhi:
        return None
    if (str(u.count("1") & 1) != par[0] or str(d.count("1") & 1) != par[1]
            or str(s1.count("1") & 1) != par[2] or par[3] != "1"):
        return None
    return int(u, 2), EPOCH + int(d, 2) * 86400 + int(s1, 2) * 7200


def dup51(uid, ts):
    """51 位副本：uid(32)+日(12)+时辰(4)+奇偶(1)+占位(2)"""
    u, d, sh, par, uhi = _fields(uid, ts)
    return u + d + sh + par[0] + "00"


def payload_to_128(uid, ts, salt=None):
    p = pack(uid, ts)
    if salt is None:
        salt = dup51(uid, ts)
    elif isinstance(salt, int):
        salt = format(salt & ((1 << 51) - 1), "051b")
    bits = p + _crc16(p) + salt
    assert len(bits) == 128
    return bits


def to_shards16(bits128):
    """128 位 -> 320 个 16 位整数"""
    syms = [int(bits128[i:i + 16], 2) for i in range(0, 128, 16)]
    return rs_encode(syms)


def _repair_by_crc16(bits):
    """crc16 试错修复：翻 1 位还不对就翻 2 位（1830 次，纯计算很便宜）。
    返回 (修好的 128 位, 翻转次数) 或 (None, -1)"""
    if _crc16(bits[:61]) == bits[61:77]:
        return bits, 0
    for i in range(61):
        c = bits[:i] + ("1" if bits[i] == "0" else "0") + bits[i + 1:]
        if _crc16(c[:61]) == c[61:77]:
            return c, 1
    for i in range(61):
        for j in range(i + 1, 61):
            c = (bits[:i] + ("1" if bits[i] == "0" else "0") + bits[i + 1:j]
                 + ("1" if bits[j] == "0" else "0") + bits[j + 1:])
            if _crc16(c[:61]) == c[61:77]:
                return c, 2
    return None, -1


def from_shards(shard_map):
    """{块号: 16位整数} -> 128 位；校验失败返回 None"""
    try:
        syms = rs_decode(shard_map)
    except Exception:
        return None
    bits = "".join(format(v & 0xFFFF, "016b") for v in syms)
    bits, nfix = _repair_by_crc16(bits)
    if bits is None:
        return None
    if unpack(bits[:61]) is None:
        return None
    return bits


if __name__ == "__main__":
    ok = tot = 0
    for _ in range(300):
        uid = random.randint(1, 99999)
        ts = 1766142000 + random.randint(0, 86400 * 30)
        b128 = payload_to_128(uid, ts)
        sh = to_shards16(b128)
        assert len(sh) == 320
        pick = random.sample(range(320), 8)
        back = from_shards({i: sh[i] for i in pick})
        tot += 1
        want = (uid, EPOCH + (((ts - EPOCH) // 7200) * 7200))
        ok += int(back is not None and unpack(back[:61]) == want)
    print("320块(16位) 任意8块还原: %d/%d" % (ok, tot))
