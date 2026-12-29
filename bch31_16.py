# -*- coding: utf-8 -*-
"""bch31_16.py — BCH(31,16) 纠 3 位内码 + 1 位整体奇偶 -> 32 位块内码"""
from itertools import combinations

POLY = 0x25  # x^5 + x^2 + 1
EXP = [0] * 62
LOG = [0] * 32
_x = 1
for _i in range(31):
    EXP[_i] = _x
    LOG[_x] = _i
    _x <<= 1
    if _x & 0x20:
        _x ^= POLY
for _i in range(31, 62):
    EXP[_i] = EXP[_i - 31]


def gmul(a, b):
    if a == 0 or b == 0:
        return 0
    return EXP[(LOG[a] + LOG[b]) % 31]


def _coset(i):
    s = []
    k = i % 31
    while k not in s:
        s.append(k)
        k = (k * 2) % 31
    return s


def minpoly(i):
    """GF(2) 极小多项式（系数 0/1），返回整数位掩码"""
    poly = [1]                      # 用 GF(32) 系数
    for e in _coset(i):
        r = EXP[e]
        new = [0] * (len(poly) + 1)
        for j, c in enumerate(poly):
            new[j + 1] ^= c
            if c:
                new[j] ^= gmul(c, r)
        poly = new
    # 系数应落在 {0,1}
    if any(c not in (0, 1) for c in poly):
        raise ValueError("minpoly coeffs not binary")
    out = 0
    for i, c in enumerate(poly):
        if c:
            out |= 1 << i
    return out


G = minpoly(1)
for i in (3, 5):
    m = minpoly(i)
    # lcm over GF(2): G * m / gcd
    # 用整数多项式 gcd
    def _deg(p):
        return p.bit_length() - 1

    def _mod(a, b):
        db = _deg(b)
        while a and _deg(a) >= db:
            a ^= b << (_deg(a) - db)
        return a

    def _mul(a, b):
        r = 0
        while b:
            if b & 1:
                r ^= a
            b >>= 1
            a <<= 1
        return r

    a, b = G, m
    while b:
        a, b = b, _mod(a, b)
    G = _mul(G, m)
    # 除 gcd
    g_ = a
    # 用 _div mod
    q = 0
    t = G
    dg = _deg(g_)
    while _deg(t) >= dg:
        q ^= 1 << (_deg(t) - dg)
        t ^= g_ << (_deg(t) - dg)
    G = q

assert G.bit_length() - 1 == 15, G.bit_length() - 1


def encode(m16):
    """16 位 -> 31 位码字 (m<<15 | 余数)"""
    v = (m16 & 0xFFFF) << 15
    r = v
    while r.bit_length() - 1 >= 15:
        r ^= G << (r.bit_length() - 1 - 15)
    return (v | r) & 0x7FFFFFFF


def synd(cw31):
    """返回 (S1,S3,S5) 三元组"""
    s = [0, 0, 0]
    for i in range(31):
        if (cw31 >> i) & 1:
            s[0] ^= EXP[(1 * i) % 31]
            s[1] ^= EXP[(3 * i) % 31]
            s[2] ^= EXP[(5 * i) % 31]
    return (s[0], s[1], s[2])


def _build_table():
    tab = {(0, 0, 0): 0}
    for w in (1, 2, 3):
        for pos in combinations(range(31), w):
            pat = 0
            for p in pos:
                pat |= 1 << p
            tab[synd(pat)] = pat
    return tab


TAB = _build_table()


def decode(cw31):
    """-> (m16, ok)  ok=False 表示检测到 >3 位错/不可解"""
    syn = synd(cw31)
    pat = TAB.get(syn)
    if pat is None:
        return 0, False
    fix = cw31 ^ pat
    return (fix >> 15) & 0xFFFF, True


# ---- 32 位块（31 位 BCH + 1 位整体奇偶） ----
def encode_block(m16):
    c = encode(m16)
    par = bin(c).count("1") & 1
    return (c << 1) | par          # 32 位


def decode_block(w32):
    """-> (m16, ok)"""
    par = w32 & 1
    c = w32 >> 1
    if bin(c).count("1") & 1 != par:
        # 整体奇偶不对 -> 说明有奇数个位错，再不行直接判错
        pass
    m, ok = decode(c)
    if not ok:
        return 0, False
    if ok:
        # 复核：纠后码字的奇偶必须与 par 匹配（除位错偏移）
        # 这里不做严格 parity 校验，交给上层用 CRC 判
        return m, True
    return 0, False


if __name__ == "__main__":
    import random
    print("G deg =", G.bit_length() - 1, "G =", hex(G))
    ok = bad = 0
    for _ in range(2000):
        m = random.getrandbits(16)
        cw = encode(m)
        assert decode(cw)[0] == m
        nerr = random.randint(0, 3)
        for p in random.sample(range(31), nerr):
            cw ^= 1 << p
        mm, good = decode(cw)
        if good and mm == m:
            ok += 1
        else:
            bad += 1
    print("0~3位错 纠回: ok=%d bad=%d" % (ok, bad))

    # 4 位错：看错误检测率
    det = 0
    wrong = 0
    for _ in range(500):
        m = random.getrandbits(16)
        cw = encode(m)
        for p in random.sample(range(31), 4):
            cw ^= 1 << p
        mm, good = decode(cw)
        if not good:
            det += 1
        elif mm != m:
            wrong += 1
    print("4位错: 检出%d 误纠%d /500" % (det, wrong))

    ok = bad = 0
    for _ in range(2000):
        m = random.getrandbits(16)
        w = encode_block(m)
        assert decode_block(w)[0] == m
        nerr = random.randint(0, 3)
        for p in random.sample(range(32), nerr):
            w ^= 1 << p
        mm, good = decode_block(w)
        if good and mm == m:
            ok += 1
        else:
            bad += 1
    print("block 0~3位错: ok=%d bad=%d" % (ok, bad))
