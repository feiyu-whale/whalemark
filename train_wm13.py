#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""train_wm13.py — 分片(32位) + 场景组合攻击特训

两个核心改动（老爹 2026-12-21 拍板）：
  1) 【分片】每块瓦片只藏 32 位（原 100 位）。整图 16 块各藏一份分片，
     任意 4 块拼回 128 位 -> 61 位载荷。每块信息量降到 25%，藏得更浅。
  2) 【场景组合】不再逐项随机抽原子攻击，改成先选一个真实场景档，
     按档执行整套组合（attacks.py）。模型学到的是「组合在一起的损伤」。
     档位含：clean / page / crop / photo_light / photo_mid / photo_heavy /
            photo_crop / photo_page / combo_all

沿用 v11：纹理烤进底图、玻璃、文字遮挡、旋转、裁切、叠底、重采样、噪声、JPEG
沿用 v12：督促最差几分位（hard-mining）+ 低置信度加权
"""
import argparse
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from trustmark.unet import Unet1, SecretDecoder

import cn_patterns as CP
import attacks as ATK
import shard320 as S320
import hwrand
from frag import frag_face

SECRET_LEN = 32   # 每块只藏一个分片
M_ENC = "/usr/local/lib/python3.9/site-packages/trustmark/models/encoder_Q.ckpt"
M_DEC = "/usr/local/lib/python3.9/site-packages/trustmark/models/decoder_Q.ckpt"


def to_uint8(t):
    a = t.detach().permute(1, 2, 0).cpu().numpy()
    return ((a * 0.5 + 0.5) * 255).clip(0, 255).astype(np.uint8)


def to_tensor(im, res):
    im = im.convert("RGB").resize((res, res), Image.BILINEAR)
    a = np.asarray(im, dtype=np.float32) / 127.5 - 1.0
    return torch.from_numpy(a).permute(2, 0, 1)


def make_base_batch(bs, res):
    """低对比渐变 + 光斑底图"""
    g = torch.Generator().manual_seed(int(time.time() * 1000) % 2**31)
    ys = torch.linspace(0, 1, res).view(1, res, 1)
    xs = torch.linspace(0, 1, res).view(1, 1, res)
    base = torch.rand(bs, 3, 1, 1, generator=g) * 0.10 + 0.02
    gx = torch.rand(bs, 3, 1, 1, generator=g) * 0.16
    gy = torch.rand(bs, 3, 1, 1, generator=g) * 0.14
    img = base + gx * xs + gy * ys
    img = img + torch.randn(bs, 3, res, res, generator=g) * 0.015
    if np.random.rand() < 0.5:
        yy, xx = torch.meshgrid(torch.arange(res), torch.arange(res), indexing="ij")
        for _ in range(np.random.randint(1, 4)):
            cx, cy = np.random.randint(0, res, 2)
            r = np.random.randint(res // 8, res // 2)
            m = torch.exp(-(((xx - cx) ** 2 + (yy - cy) ** 2) / (2.0 * r * r))).unsqueeze(0).unsqueeze(0)
            img = img + m * torch.rand(bs, 3, 1, 1, generator=g) * 0.05
    return (img.clamp(0, 1) * 2 - 1)


def bake_texture(cover_t, res, rng):
    """纹样/残脸先烤进底图，编码器再往有纹理的图上藏水印。"""
    im = Image.fromarray(to_uint8(cover_t)).convert("RGBA")
    layer = Image.new("RGBA", (res, res), (0, 0, 0, 0))
    if rng.random() < 0.75:
        kinds = ([("long", 1.0)] if rng.random() < 0.5
                 else [("long", 1.0), ("yun", float(rng.uniform(0.2, 0.6)))])
        col = (int(rng.integers(120, 210)), int(rng.integers(105, 185)), int(rng.integers(75, 155)))
        pat = CP.make_composite(res, res, kinds=kinds, alpha=int(rng.integers(80, 150)),
                                color=col, seed=int(rng.integers(0, 9999)))
        layer = Image.alpha_composite(layer, pat)
    else:
        f = frag_face(res, res, seed=int(rng.integers(0, 9999)),
                      alpha=int(rng.integers(70, 120)),
                      color=(int(rng.integers(90, 150)), int(rng.integers(105, 165)),
                             int(rng.integers(135, 195))),
                      mode=('half' if rng.random() < 0.5 else 'corner'))
        layer = Image.alpha_composite(layer, f)
    out = Image.alpha_composite(im, layer).convert("RGB")
    return to_tensor(out, res)


def _filter_matching(dst_sd, src_sd, prefix):
    """只保留 shape 一致的键（secret_len 改了以后末层形状会变）"""
    out = {}
    skipped = 0
    for k, v in src_sd.items():
        kk = k[len(prefix):] if k.startswith(prefix) else k
        if kk in dst_sd and dst_sd[kk].shape == v.shape:
            out[kk] = v
        else:
            skipped += 1
    return out, skipped


def load_pretrained(enc, dec):
    sd = torch.load(M_ENC, map_location="cpu"); sd = sd.get("state_dict", sd)
    e, sk1 = _filter_matching(enc.state_dict(), sd, "encoder.")
    r1 = enc.load_state_dict(e, strict=False)
    sd2 = torch.load(M_DEC, map_location="cpu"); sd2 = sd2.get("state_dict", sd2)
    d, sk2 = _filter_matching(dec.state_dict(), sd2, "decoder.")
    r2 = dec.load_state_dict(d, strict=False)
    print("预训练载入 enc missing=%d(shape跳过%d) dec missing=%d(shape跳过%d)"
          % (len(r1.missing_keys), sk1, len(r2.missing_keys), sk2), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=6000)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--res", type=int, default=256)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--out", default="./ckpt")
    ap.add_argument("--resume", default="")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--w_img", type=float, default=6.0)
    ap.add_argument("--w_bit", type=float, default=1.0)
    ap.add_argument("--w_hard", type=float, default=0.6)
    ap.add_argument("--hard_k", type=int, default=6)
    ap.add_argument("--w_margin", type=float, default=0.3)
    ap.add_argument("--log_every", type=int, default=20)
    ap.add_argument("--shard320", type=int, default=0)
    ap.add_argument("--ndown", type=int, default=4)
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--nmiddle", type=int, default=1)
    a = ap.parse_args()

    torch.set_num_threads(a.threads)
    os.makedirs(a.out, exist_ok=True)
    rng = np.random.default_rng(hwrand.seed64())   # 硬件熵播种

    enc = Unet1(resolution=a.res, secret_len=SECRET_LEN, width=a.width, ndown=a.ndown, nmiddle=a.nmiddle, activ="silu")
    dec = SecretDecoder(arch="resnet50", secret_len=SECRET_LEN, resolution=224)
    load_pretrained(enc, dec)

    opt = torch.optim.Adam(list(enc.parameters()) + list(dec.parameters()),
                           lr=a.lr, betas=(0.9, 0.99))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(a.steps, 1),
                                                       eta_min=a.lr * 0.05)

    start = 0
    if a.resume:
        path = a.resume if a.resume != "auto" else os.path.join(a.out, "last.pt")
        if os.path.exists(path):
            ck = torch.load(path, map_location="cpu")
            enc.load_state_dict(ck["enc"]); dec.load_state_dict(ck["dec"])
            opt.load_state_dict(ck["opt"]); start = ck.get("step", 0)
            print("续训 from %s (step %d)" % (path, start), flush=True)

    t0 = time.time()
    logf = open(os.path.join(a.out, "train.log"), "a")
    prof_count = {}
    for step in range(start, a.steps):
        base = make_base_batch(a.batch, a.res)
        covers = []
        for i in range(a.batch):
            covers.append(bake_texture(base[i], a.res, rng) if rng.random() < 0.7 else base[i])
        cover = torch.stack(covers)
        if a.shard320 and SECRET_LEN == 32:
            # 【320块分片】每步随机 uid/ts -> 320 个分片 -> batch 里各抽一块
            uid_ = int(rng.integers(1, 100000))
            ts_ = 1766142000 + int(rng.integers(0, 86400 * 30))
            b128 = S320.payload_to_128(uid_, ts_)
            shs = S320.to_shards(b128)
            pick = rng.choice(320, size=a.batch, replace=False)
            secret = torch.tensor([[float(c) for c in shs[int(i)]] for i in pick])
        else:
            secret = (torch.rand(a.batch, SECRET_LEN) > 0.5).float()

        stego = enc(cover, secret)
        resd = stego - cover
        loss_img = (resd ** 2).mean()

        logits_clean = dec(stego.clamp(-1, 1))
        loss_bit_clean = F.binary_cross_entropy_with_logits(logits_clean, secret)

        atk_list = []
        names = []
        for i in range(a.batch):
            im_i = Image.fromarray(to_uint8(stego[i].clamp(-1, 1)))
            atk_img, pname = ATK.random_attack(im_i, rng)
            names.append(pname)
            atk_list.append(to_tensor(atk_img, a.res))
        for n in names:
            prof_count[n] = prof_count.get(n, 0) + 1
        atk = torch.stack(atk_list)
        logits_atk = dec(atk)
        loss_bit_atk = F.binary_cross_entropy_with_logits(logits_atk, secret)

        # 督促最差几分位
        bce = F.binary_cross_entropy_with_logits(logits_atk, secret, reduction="none")
        k = min(a.hard_k, bce.shape[1])
        hard = bce.topk(k, dim=1).values.mean()
        margin = torch.sigmoid(logits_atk.detach().abs().neg() * 2.0)
        margin_w = margin / margin.mean().clamp(min=1e-6)
        loss_margin = (bce * margin_w).mean()

        loss = (a.w_img * loss_img
                + a.w_bit * (0.5 * loss_bit_clean + 0.5 * loss_bit_atk)
                + a.w_hard * hard
                + a.w_margin * loss_margin)

        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(list(enc.parameters()) + list(dec.parameters()), 1.0)
        opt.step(); sched.step()

        if step % a.log_every == 0:
            acc_c = ((logits_clean.detach() > 0) == secret.bool()).float().mean().item() * 100
            acc_a = ((logits_atk.detach() > 0) == secret.bool()).float().mean().item() * 100
            full_a = ((logits_atk.detach() > 0) == secret.bool()).all(dim=1).float().mean().item() * 100
            psnr = 10 * math.log10(4.0 / max(loss_img.item(), 1e-9))
            line = ("step %-6d loss %.4f img %.4f bitA %.3f hard %.3f accC %.1f%% "
                    "accA %.1f%% fullA %.1f%% psnr %.1f %.0fs") % (
                step, loss.item(), loss_img.item(), loss_bit_atk.item(), hard.item(),
                acc_c, acc_a, full_a, psnr, time.time() - t0)
            print(line, flush=True); logf.write(line + "\n"); logf.flush()

        if (step + 1) % 200 == 0 or step + 1 == a.steps:
            torch.save({"enc": enc.state_dict(), "dec": dec.state_dict(),
                        "opt": opt.state_dict(), "step": step + 1, "res": a.res,
                        "secret_len": SECRET_LEN, "args": vars(a)},
                       os.path.join(a.out, "last.pt"))
            print("已存 %s/last.pt (step %d) 档位分布=%s"
                  % (a.out, step + 1, prof_count), flush=True)

    print("DONE steps=%d %.0fs" % (a.steps, time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
