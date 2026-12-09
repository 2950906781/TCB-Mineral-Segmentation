# -*- coding: utf-8 -*-
"""heads_tcm.py -- TC-SAM 解码头的统一构建入口（训练 / 评估共用）。

历史背景：
  原 TC-SAM 的 head 是 make_conv_head() 的逐像素卷积分类器。2025 年改进的
  Mask2Former 用 masked-attention 的 class query 生成每类 mask logits，在本文
  同一份冻结 SAM ViT-B 特征上实跑后明显更强（见 experiment_bestline/
  maskattn25_s*）。本模块把两类 head 收敛到同一个接口，使 TC-SAM 的三约束
  refined features 可以直接喂给 class-query 解码器，而冻结编码器、LL/LG/GG
  三约束、loss 组合、数据协议全部保持不动。

三种模式（BL_HEAD）：
  conv      原逐像素卷积头（默认，保证旧 checkpoint 可复现）
  maskattn  masked-attention class-query 头（2025 改进 Mask2Former 原理）
  fuse      两者 logits 按可学习 gate 融合（容量最大，留作消融）

所有 head 均吃 [B, 256, 64, 64] 的 TCM refined features，输出
[B, 16, 64, 64] logits，与 run_tcm_bestline.py 的 CE / soft-CE 完全兼容。
"""
import os
import sys
import torch
import torch.nn as nn

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from heads_recent import MaskAttn25  # noqa: E402

N_CLS = 16
TCM_HEADS = ("conv", "maskattn", "fuse")


def make_conv_head(hid, cap=0, n_cls=N_CLS):
    """原 TC-SAM 逐像素卷积分类头（与 run_tcm_bestline.py 旧实现逐层一致）。"""
    layers = [nn.Conv2d(256, hid, 1), nn.BatchNorm2d(hid), nn.ReLU(inplace=True)]
    if cap:
        layers += [nn.Conv2d(hid, hid, 3, padding=1), nn.BatchNorm2d(hid), nn.ReLU(inplace=True),
                   nn.Conv2d(hid, hid, 1), nn.BatchNorm2d(hid), nn.ReLU(inplace=True)]
    layers += [nn.Conv2d(hid, n_cls, 1)]
    return nn.Sequential(*layers)


class FuseHead(nn.Module):
    """卷积 logits 与 class-query logits 的可学习门控融合。

    gate 初值 0 -> sigmoid=0.5，两分支等权起步；不加额外 BN/ReLU，
    避免改变两支 logits 的相对尺度导致 CE 初始损失漂移。
    """

    def __init__(self, conv, attn):
        super().__init__()
        self.conv, self.attn = conv, attn
        self.gate = nn.Parameter(torch.tensor(0.0))

    def forward(self, x):
        g = torch.sigmoid(self.gate)
        return (1.0 - g) * self.conv(x) + g * self.attn(x)


def build_tcm_head(name="conv", wide=0, cap=0, dim=192, layers=2, n_cls=N_CLS):
    if name not in TCM_HEADS:
        raise ValueError("unknown TCM head %r; choose from %s" % (name, TCM_HEADS))
    if name == "conv":
        return make_conv_head(256 if wide else 128, cap, n_cls)
    attn = MaskAttn25(in_ch=256, dim=dim, out_ch=n_cls, layers=layers)
    if name == "maskattn":
        return attn
    return FuseHead(make_conv_head(256 if wide else 128, cap, n_cls), attn)
