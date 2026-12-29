# whalemark · 鲁棒图像水印

在图像里藏一段可恢复的标识（用户 ID + 时间），要求**经过压缩、裁剪、缩放、屏摄之后还能读出来**。

一条云上的鲸鱼，在水里留个记号。

- 协议：[MIT](LICENSE)（代码与权重）
- 底座：[adobe/trustmark](https://github.com/adobe/trustmark)（MIT）的 `Unet1` 编码器 + `SecretDecoder` 解码器
- 状态：**实验性 / 中间版本**，见下方「已知局限」

---

## 结构

```
载荷        uid(32) + 天数(12) + 时辰(4) + 副本 ... = 61 bits
              └─ + CRC16 + 51 位副本 → 128 bits
编码        128 bits ──RS(320, 8) over GF(2^16)──▶ 320 个 16 位符号
            ──BCH(31,16) 内码──▶ 每块 32 位码字
嵌入        每块一个 96×96 瓦片，编码器输出「亮度残差」叠加到底图
解码        逐块解出 32 位 → BCH 纠 3 位 → 拿 8 块以上做 RS 还原 128 位
```

- **任意 8 块即可还原整份载荷**（320 块里坏掉 300 块也还能读）
- 单块 BCH 可纠 3 位错
- 只改亮度通道，色度不动（避免留下彩色斑块）

## 文件

| 文件 | 作用 |
|---|---|
| `train_wm13.py` | 训练主脚本：分片 + 场景组合攻击 |
| `wm_service.py` | HTTP 服务：`/gen` 生成水印图、`/decode` 解码 |
| `shard320_v2.py` | RS(320,8) over GF(2^16) + CRC16 |
| `bch31_16.py` | BCH(31,16) 编解码 |
| `cn_patterns.py` / `frag.py` | 纹理掩蔽（龙鳞纹/残脸），用来把水印烤进有纹理的底图 |
| `attacks.py` | 攻击模拟：JPEG / 裁剪 / 缩放 / 旋转 / 透视 / 模糊 / 噪声 / 屏摄 … |
| `sync_tmpl.py` / `hwrand.py` | 同步模板 / 硬件熵随机 |
| `ckpt/v33_encoder_decoder.pt` | v33 权重（step 108200，仅 encoder+decoder，98 MB） |

## 跑起来

```bash
pip install torch numpy pillow trustmark
python wm_service.py                         # 默认 18080 端口
# 生成
curl "http://127.0.0.1:18080/gen?uid=777&w=1248&h=2592" -o out.png
# 解码
curl -X POST --data-binary @out.png http://127.0.0.1:18080/decode
```

训练：

```bash
python train_wm13.py --img-dir pool.txt --steps 30000 \
    --res 96 --shard320 1 --attack geo2 --w_img 6.0 --w_bit 1.0
```

## 训练数据（不随仓库分发）

用到的公开数据集都在各自官网申请下载，**本仓库不含任何图片**：

| 来源 | 数量 | 说明 |
|---|---|---|
| [ExDark](https://github.com/cs-chan/Exclusively-Dark-Image-Dataset) | 848 | 低光照；**仅非商业学术用途**，图片版权属第三方 |
| MPII Human Pose | 700 | 研究用途 |
| COCO | 500 | 图片为 Flickr 采集，许可各异 |
| 本地 SD 生成 | 308 | OpenRAIL-M |
| picsum | 12 | Unsplash 许可 |

请自行获得授权后使用。

## 评测结果

见 [RESULTS.md](RESULTS.md) —— v33 在 5 个数据集 × 8 档攻击上 **40/40 全过**，PSNR 29~34 dB。

## 已知局限（照实写）

- **PSNR 29~34 dB**（sd 集 28.9 略低）；肉眼基本看不到痕迹，但还没到无损级。
- **几何攻击没解决**：旋转 / 裁剪 / 透视会掉——这类需要额外的同步模板或位置估计。
- **96px 瓦片** 是大图上的最小单位：铺块时每 96 像素重复一次水印，会带来轻微周期性纹理。
- **隐藏层的演进**：这版学出来的是「在纹理里藏」，平坦区（天空/白墙）改动更小。

## 致谢

- 编解码网络来自 [adobe/trustmark](https://github.com/adobe/trustmark)（MIT）
- BCH / RS 纠错部分参照经典教材实现
