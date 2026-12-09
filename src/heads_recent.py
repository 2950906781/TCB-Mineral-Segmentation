# -*- coding: utf-8 -*-
"""heads_recent.py -- 2025/2026 文献风格解码头，同一冻结 SAM 特征协议下复现。

三个 head 全部吃 [B, 256, 64, 64] 冻结 SAM ViT-B 特征，输出 [B, 16, 64, 64]
logits，与 run_baselines_bestline.py / eval_bestline.py 里其它 baseline 完全同一
数据、同一 loss、同一训练配方。参数量刻意分布在 0.37--1.25 M，横跨本文
0.931 M head 的两侧，避免「用大模型压小模型」或反之的不公平。

重要：这些是「按 2025/2026 论文所述解码器原理做的轻量再实现」，不是原论文
的完整模型 —— 原模型换了 backbone、换了语料、换了类别体系和指标，不能拿
它们的公开数字与本文直接比较。对应文献：

  convnext25 : Aydin, Kilic & Sener, Appl. Sci. 15(3):1630 (2025)
               该文在薄片图像上系统比较 DeepLabv3+ / SegFormer / ConvNeXt /
               Mask2Former 并给出改进版 Mask2Former。
  maskattn25 : 同上，改进 Mask2Former 的 masked-attention 解码思路。
  resaspp26  : Shi et al., SAM2-ARAFNet, Sci. Rep. (2026),
               doi:10.1038/s41598-026-38047-z，attention-enhanced residual ASPP。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

N_CLS = 16


class _SEGate(nn.Module):
    """通道注意力门（SAM2-ARAFNet 的 attention-enhanced 部分）。"""

    def __init__(self, ch, reduction=16):
        super().__init__()
        h = max(ch // reduction, 4)
        self.fc = nn.Sequential(nn.Linear(ch, h), nn.ReLU(inplace=True),
                                nn.Linear(h, ch), nn.Sigmoid())

    def forward(self, x):
        s = F.adaptive_avg_pool2d(x, 1).flatten(1)
        return x * self.fc(s).view(x.shape[0], x.shape[1], 1, 1)


class ResASPP26(nn.Module):
    """Attention-enhanced residual ASPP decoder (SAM2-ARAFNet 2026 的解码部分)。

    多速率空洞卷积 + 全局池化分支 + 通道注意力 + 残差精修。
    本实现把原论文的 SAM2 backbone 换成同一份冻结 SAM ViT-B 特征，
    因此只复现其解码器结构，参数量与本文 headline 同量级。
    """

    def __init__(self, in_ch=256, hid=256, out_ch=N_CLS, rates=(1, 2, 4)):
        super().__init__()
        b = max(hid // 4, 16)
        self.stem = nn.Sequential(nn.Conv2d(in_ch, hid, 1, bias=False),
                                  nn.BatchNorm2d(hid), nn.ReLU(inplace=True))
        self.pw = nn.Sequential(nn.Conv2d(hid, b, 1, bias=False),
                                nn.BatchNorm2d(b), nn.ReLU(inplace=True))
        self.dil = nn.ModuleList([
            nn.Sequential(nn.Conv2d(hid, b, 3, padding=r, dilation=r, bias=False),
                          nn.BatchNorm2d(b), nn.ReLU(inplace=True)) for r in rates])
        # 全局池化分支输出 [B,b,1,1]，BN 在这种张量上每批只有 B 个统计量，
        # running_var 会退化到接近 0，eval 时把 logits 放大到 argmax 坍缩。
        # 这里刻意不加归一化层，其余分支的 BN 仍在 64x64 空间图上正常统计。
        self.pool = nn.Sequential(nn.AdaptiveAvgPool2d(1),
                                  nn.Conv2d(hid, b, 1),
                                  nn.ReLU(inplace=True))
        n_br = b * (2 + len(rates))
        self.se = _SEGate(n_br)
        self.fuse = nn.Sequential(nn.Conv2d(n_br, hid, 1, bias=False),
                                  nn.BatchNorm2d(hid), nn.ReLU(inplace=True))
        self.refine = nn.Sequential(nn.Conv2d(hid, hid, 3, padding=1, bias=False),
                                    nn.BatchNorm2d(hid), nn.ReLU(inplace=True))
        self.cls = nn.Conv2d(hid, out_ch, 1)

    def forward(self, x):
        s = self.stem(x)
        hw = s.shape[-2:]
        p = F.interpolate(self.pool(s), size=hw, mode="bilinear", align_corners=False)
        z = torch.cat([self.pw(s)] + [d(s) for d in self.dil] + [p], dim=1)
        z = self.fuse(self.se(z))
        z = F.relu(s + z, inplace=True)
        return self.cls(self.refine(z))


class _MaskAttnLayer(nn.Module):
    """一组 class query 对像素特征做 cross-attention（Mask2Former 核心思路）。"""

    def __init__(self, dim, heads=4, ff_expand=2):
        super().__init__()
        assert dim % heads == 0
        self.h, self.dh = heads, dim // heads
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)
        self.out_proj = nn.Linear(dim, dim)
        self.n1, self.n2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.ff = nn.Sequential(nn.Linear(dim, dim * ff_expand), nn.GELU(),
                                nn.Linear(dim * ff_expand, dim))

    def forward(self, q, pix):
        B, Q, D = q.shape
        L, h, dh = pix.shape[1], self.h, self.dh
        k = self.k_proj(pix).view(B, L, h, dh).transpose(1, 2)
        v = self.v_proj(pix).view(B, L, h, dh).transpose(1, 2)
        qq = self.q_proj(q).view(B, Q, h, dh).transpose(1, 2)
        w = F.softmax(torch.matmul(qq, k.transpose(-1, -2)) / (dh ** 0.5), dim=-1)
        a = torch.matmul(w, v).transpose(1, 2).reshape(B, Q, D)
        q = self.n1(q + self.out_proj(a))
        return self.n2(q + self.ff(q))


class MaskAttn25(nn.Module):
    """轻量 masked-attention 解码器（2025 改进 Mask2Former 的原理再实现）。

    16 个可学习 class query 与冻结特征的像素 token 做两层 cross-attention，
    再用 query--pixel 相似度直接生成每类 mask logits。原论文的完整多尺度
    transformer 解码器过重且依赖自己的 backbone，这里只保留 masked-attention
    机制，使其能挂在同一份 256x64x64 冻结特征上公平比较。
    """

    def __init__(self, in_ch=256, dim=192, out_ch=N_CLS, layers=2):
        super().__init__()
        self.pix = nn.Sequential(nn.Conv2d(in_ch, dim, 1, bias=False),
                                 nn.BatchNorm2d(dim), nn.GELU())
        self.query = nn.Parameter(torch.randn(out_ch, dim) * 0.02)
        self.blocks = nn.ModuleList([_MaskAttnLayer(dim) for _ in range(layers)])
        self.q_norm, self.p_norm = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.scale = nn.Parameter(torch.tensor(dim ** -0.5))

    def forward(self, x):
        B = x.shape[0]
        p = self.pix(x)
        H, W = p.shape[-2:]
        pf = p.flatten(2).transpose(1, 2)            # [B, L, dim]
        q = self.query.unsqueeze(0).expand(B, -1, -1)
        for blk in self.blocks:
            q = blk(q, pf)
        logits = torch.bmm(self.q_norm(q), self.p_norm(pf).transpose(1, 2))
        return (logits * self.scale).view(B, -1, H, W)


class _CNBlock(nn.Module):
    """ConvNeXt block：7x7 depthwise + 1x1 expand + GELU + 1x1 project + 残差。"""

    def __init__(self, dim, expand=2):
        super().__init__()
        self.dw = nn.Conv2d(dim, dim, 7, padding=3, groups=dim, bias=False)
        self.bn = nn.BatchNorm2d(dim)
        self.pw1 = nn.Conv2d(dim, dim * expand, 1)
        self.act = nn.GELU()
        self.pw2 = nn.Conv2d(dim * expand, dim, 1)

    def forward(self, x):
        return x + self.pw2(self.act(self.pw1(self.bn(self.dw(x)))))


class ConvNeXt25(nn.Module):
    """ConvNeXt 风格全卷积解码头（2025 Appl. Sci. 对照研究评过的架构族）。"""

    def __init__(self, in_ch=256, dim=192, out_ch=N_CLS, depth=2):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(in_ch, dim, 1, bias=False),
                                  nn.BatchNorm2d(dim))
        self.blocks = nn.Sequential(*[_CNBlock(dim) for _ in range(depth)])
        self.norm = nn.BatchNorm2d(dim)
        self.cls = nn.Conv2d(dim, out_ch, 1)

    def forward(self, x):
        return self.cls(self.norm(self.blocks(self.stem(x))))


RECENT_HEADS = ("resaspp26", "maskattn25", "convnext25")


def build_recent(name):
    if name == "resaspp26":
        return ResASPP26()
    if name == "maskattn25":
        return MaskAttn25()
    if name == "convnext25":
        return ConvNeXt25()
    raise ValueError("unknown recent head: " + str(name))
