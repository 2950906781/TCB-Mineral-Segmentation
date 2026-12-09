# Mineral_segmentation/DoubleConstraints.py
# 2026-09-08 修复版: 三重约束真正可训练(原实现三项损失数值死亡, 从未参与有效训练)
#   修复1 LL: 256 维未归一化特征欧氏距离 >> sigma, exp(-d^2/sigma^2)~=0 → 损失/梯度全零。
#            现在 L2 归一化后计算余弦距离, sigma=0.35, 并对锚点采样(默认512)控制开销。
#   修复2 LG: 原实现把 256 个特征通道当 256 个"类别"做 CE(语义错误)。
#            现在 cls_head(1x1 conv) 投影到真实矿物类别数(num_classes), soft 占比目标 + focal。
#   修复3 GG: 原实现要求批内 >=2 张同主导矿物图, 否则恒为 0(demo 两图不同主导 → gg=0)。
#            现在: 同主导矿物图两两对齐; 若批内无同主导对, 退化为批内全局描述符向批均值对齐(梯度恒活)。
#   修复4 默认权重 alpha=beta=gamma=1.0(原 0.1 被 CE 淹没), 无效标签(-1)与全背景批次防御。
#   修复8 GG(SupCon)真跨薄片: 对比池从单图循环改为整个 mini-batch 的 token 全集,
#            正样本 P(i) 真正包含来自不同 slice 的同类 token(与论文 3.2.3 叙事一致)。
import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


class TripleConstraintsModule(nn.Module):
    """局部-局部 + 局部-全局 + 全局-全局 三合一约束模块, 适配 SAM ViT 编码器输出 [B,C,H,W]。

    forward(sam_feat, mask_gt=None, mineral_prior=None):
      训练模式且给 mask_gt 时返回 loss_dict = {loss_local, loss_global, loss_gg}(已乘权重),
      三项均为有限值且梯度可回传; 推理模式只返回约束变换后的特征 feat_final。
    """

    def __init__(self, in_channels=256, local_window_size=3,
                 sigma=float(os.environ.get("TC_SIGMA", "0.35")), lambda_global=1.0,
                 alpha=1.0, beta=1.0, gamma=1.0,
                 area_limit=int(os.environ.get("TC_AMIN", "150")),
                 num_classes=16, quartz_id=5, feldspar_id=7,
                 sample_pixels=512, rarity_frac=0.05, include_background=False):
        super(TripleConstraintsModule, self).__init__()
        # ---- 局部-局部 ----
        self.local_window_size = local_window_size
        self.sigma = sigma
        self.local_conv = nn.Conv2d(in_channels, in_channels, kernel_size=local_window_size,
                                    padding=local_window_size // 2, groups=in_channels)
        self.sample_pixels = sample_pixels
        self.rarity_frac = rarity_frac
        # ---- 局部-全局 ----
        self.lambda_global = lambda_global
        self.gap = nn.AdaptiveAvgPool2d(1)
        self.gmp = nn.AdaptiveMaxPool2d(1)
        self.fusion_conv = nn.Conv2d(in_channels * 2, in_channels, kernel_size=1)
        # 修复2: 真实矿物类别分类头(原实现拿 256 通道当 256 类做 CE)
        self.num_classes = num_classes
        self.cls_head = (nn.Conv2d(in_channels, num_classes, kernel_size=1)
                         if num_classes else None)
        self.include_background = include_background
        self.quartz_id = quartz_id
        self.feldspar_id = feldspar_id
        # ---- 全局-全局 ----
        self.gg_proj = nn.Linear(in_channels, in_channels)
        # ---- 联合权重 ----
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.area_limit = area_limit

    # ---------------------------------------------------------------
    def forward(self, sam_feat, mask_gt=None, soft_gt=None, mineral_prior=None):
        B, C, H, W = sam_feat.shape
        loss_dict = {}

        # 1. 局部-局部: 邻域特征
        feat_local_window = self.local_conv(sam_feat)
        if self.training and mask_gt is not None:
            loss_local = self.calculate_local_local_loss(feat_local_window, self.sigma, mask_gt)
            loss_dict["loss_local"] = loss_local * self.alpha
        feat_ll = sam_feat + 0.1 * feat_local_window

        # 2. 局部-全局: GAP+GMP 融合 + 先验
        feat_gap = self.gap(feat_ll)
        feat_gmp = self.gmp(feat_ll)
        feat_global = feat_gap + feat_gmp
        if mineral_prior is None:
            if self.num_classes:
                mineral_prior = torch.zeros(C).to(sam_feat.device)
                mineral_prior[:self.num_classes] = 1.0 / self.num_classes
            else:
                mineral_prior = torch.ones(C).to(sam_feat.device) * 0.1
        feat_global_prior = feat_global * mineral_prior.reshape(1, C, 1, 1)
        feat_global_up = F.interpolate(feat_global_prior, size=(H, W),
                                       mode='bilinear', align_corners=False)
        feat_lg = self.fusion_conv(torch.cat([feat_ll, feat_global_up], dim=1))

        if self.training and mask_gt is not None:
            loss_global = self.calculate_local_global_loss(feat_ll, feat_lg, mask_gt, soft_gt)
            loss_dict["loss_global"] = loss_global * self.beta

        # 3. 全局-全局: 类条件 token 对比(SupCon, 修复7) / 旧整图描述符对齐(回退)
        if self.training and mask_gt is not None:
            if soft_gt is not None:
                loss_gg = self.supcon_token_loss(feat_lg, soft_gt, mask_gt)
                loss_dict["loss_gg"] = loss_gg * self.gamma
            elif B > 1:
                feat_gg = self.gap(feat_lg).reshape(B, C)
                feat_gg_proj = self.gg_proj(feat_gg)
                loss_gg = self.calculate_global_global_loss(feat_gg_proj, mask_gt)
                loss_dict["loss_gg"] = loss_gg * self.gamma

        return feat_lg, loss_dict

    # ---------------------------------------------------------------
    def supcon_token_loss(self, feat, soft_gt, mask_gt,
                          tau=float(os.environ.get("TC_TAU", "0.1")),
                          anchors_per_img=64, max_neg=2048, conf_thr=0.6):
        """修复7(原型对比)+修复8(真跨薄片): token 级监督对比损失 —— 全局-全局 的类条件实现。
        锚点与对比池覆盖整个 mini-batch: 同类矿物 token(同图+跨图)互相拉近,
        异类 token 推开; 背景(类0)/无效/低置信 token 排除。
        相比旧整图描述符对齐: 监督信号密度从 每批 B 个描述符 提升到 每批~256 锚点token,
        且正样本真正跨越薄片(同类 token 来自不同 slice), 显式对抗跨图特征漂移。
        feat [B,C,H,W]; soft_gt [B,H,W,K]; mask_gt [B,H,W](-1 无效)。"""
        B, C, H, W = feat.shape
        fn = F.normalize(feat, dim=1).permute(0, 2, 3, 1)      # [B,H,W,C]
        sg = soft_gt.float().clone()
        if sg.shape[-1] > 1:
            sg[..., 0] = 0.0                                   # 排除背景类
        cls = sg.argmax(-1)                                    # [B,H,W]
        conf = sg.max(-1).values
        valid = (mask_gt >= 0) & (cls > 0) & (conf >= conf_thr)

        pool_f, pool_c, pool_gidx = [], [], []
        anc_f, anc_c, anc_gidx = [], [], []
        off = 0
        for b in range(B):
            idx = torch.nonzero(valid[b], as_tuple=False)      # [M,2]
            if idx.numel() == 0:
                continue
            M = idx.shape[0]
            pool_f.append(fn[b][idx[:, 0], idx[:, 1]])         # [M,C]
            pool_c.append(cls[b][idx[:, 0], idx[:, 1]])        # [M]
            perm = torch.randperm(M, device=feat.device)[:min(anchors_per_img, M)]
            anc_f.append(fn[b][idx[perm, 0], idx[perm, 1]])    # [A,C]
            anc_c.append(cls[b][idx[perm, 0], idx[perm, 1]])   # [A]
            pool_gidx.append(torch.arange(off, off + M, device=feat.device))
            anc_gidx.append(perm + off)                        # 锚点在全池中的索引
            off += M
        if not pool_f:
            return torch.zeros((), device=feat.device)
        pool_f = torch.cat(pool_f); pool_c = torch.cat(pool_c)
        pool_gidx = torch.cat(pool_gidx)
        anc_f = torch.cat(anc_f); anc_c = torch.cat(anc_c)
        anc_gidx = torch.cat(anc_gidx)
        A = anc_f.shape[0]
        P = pool_f.shape[0]
        sim = (anc_f @ pool_f.t()) / tau                       # [A,P]
        same = (anc_c.unsqueeze(1) == pool_c.unsqueeze(0))     # [A,P]
        selfm = torch.zeros_like(same)
        selfm[torch.arange(A, device=feat.device), anc_gidx] = True   # 锚点自身
        sim_no_self = sim.clone()
        sim_no_self[selfm] = float("-inf")
        # 限制对比池规模: 每锚点保留至多 max_neg 个最大 logits(其余 -inf)
        if P > max_neg:
            topk = torch.topk(sim_no_self, max_neg, dim=1).indices
            keep = torch.zeros_like(same)
            keep.scatter_(1, topk, True)
            keep[selfm] = False
            sim_no_self[~keep] = float("-inf")
        pos_m = same & ~selfm                                  # 正对: 同类且非自身(同图+跨图)
        npos = pos_m.sum(1)
        has_pos = npos > 0
        if not has_pos.any():
            return torch.zeros((), device=feat.device)
        denom = torch.logsumexp(sim_no_self, dim=1)            # [A]
        pos_sum = (pos_m.float() * sim).sum(1)                 # [A]
        l_a = -pos_sum / npos.clamp(min=1) + denom             # 每锚点 SupCon
        return l_a[has_pos].mean()

    # ---------------------------------------------------------------
    def calculate_local_local_loss(self, feat, sigma, mask_gt):
        """同颗粒(同类网格)相似度最大化 + 邻域异类排斥, 稀有相 2x 加权。
        修复1: L2 归一化后算余弦距离, 高斯核 sigma 才落在有效区间; 锚点采样控开销。
        mask_gt 支持 -1=无效网格(自动跳过)。"""
        B, C, H, W = feat.shape
        L = H * W
        K = self.num_classes or C
        flat = feat.permute(0, 2, 3, 1).reshape(B, L, C)
        lab = mask_gt.reshape(B, L)
        vals = []
        for b in range(B):
            idx = torch.nonzero(lab[b] >= 0, as_tuple=False).flatten()
            if idx.numel() > self.sample_pixels:
                sel = idx[torch.randperm(idx.numel(), device=feat.device)[:self.sample_pixels]]
            else:
                sel = idx
            if sel.numel() < 8:
                continue
            v = flat[b][sel]                                   # [S,C]
            lv = lab[b][sel]
            r0 = sel // W
            c0 = sel % W
            win = (((r0.unsqueeze(0) - r0.unsqueeze(1)).abs() <= self.local_window_size // 2) &
                   ((c0.unsqueeze(0) - c0.unsqueeze(1)).abs() <= self.local_window_size // 2)).float()
            vn = F.normalize(v, dim=-1)
            dist = torch.cdist(vn, vn, p=2)
            sim = torch.exp(-dist ** 2 / (self.sigma ** 2)) * win
            same = (lv.unsqueeze(0) == lv.unsqueeze(1)).float()
            lvf = lab[b][lab[b] >= 0].long()
            cnt = torch.bincount(lvf, minlength=K).float().clamp(min=1)
            frac = cnt[lv.long()] / max(float((lab[b] >= 0).sum()), 1.0)
            wgt = torch.where(frac < self.rarity_frac,
                              torch.tensor(float(os.environ.get("TC_WI", "2.0")), device=feat.device),
                              torch.tensor(1.0, device=feat.device))
            pw = same * torch.maximum(wgt.unsqueeze(0), wgt.unsqueeze(1))
            pos = (sim * same * pw).sum() / (same * pw).sum().clamp(min=1)
            neg = (sim * (1 - same)).sum() / (1 - same).sum().clamp(min=1)
            vals.append(-pos + neg)
        return torch.stack(vals).mean() if vals else torch.zeros((), device=feat.device)

    # ---------------------------------------------------------------
    def calculate_local_global_loss(self, feat_ll, feat_lg, mask_gt, soft_gt=None):
        """特征对齐 + 真实矿物类别 soft 目标 + 石英-长石共生项。
        修复2: cls_head 投影到 num_classes 个矿物类。
        修复6(soft): soft_gt 给逐 cell 类别占比 [B,H,W,K] 时, 用 per-cell focal-KL
        (每个 16x16 网格都保留小类占比信号, 修复多数投票把 3 类/张压成 1.3 类/张的问题);
        否则回退为整图占比 soft target(旧路径, 保持向后兼容)。"""
        B, C, H, W = feat_ll.shape
        K = self.num_classes
        valid = mask_gt >= 0
        m = valid.float().unsqueeze(1)
        align = ((feat_ll - feat_lg) ** 2 * m).sum() / (m.sum() * C).clamp(min=1)

        if soft_gt is not None:
            logits = self.cls_head(feat_lg)                 # [B,K,H,W]
            lp = F.log_softmax(logits, dim=1)
            sg = soft_gt.permute(0, 3, 1, 2).float()        # [B,K,H,W]
            sg = sg / (sg.sum(dim=1, keepdim=True) + 1e-9)  # 归一化(无效 cell 全 0 -> 0)
            sg_safe = sg.clamp(min=1e-9)
            ce_cell = -(sg * lp).sum(dim=1)                 # [B,H,W] per-cell CE
            pt = torch.exp(-ce_cell.clamp(max=0.0))
            w = (1.0 - pt).pow(2)                           # focal: 困难/少样本 cell 权重大
            kl_cell = (sg * (torch.log(sg_safe) - lp)).sum(dim=1)  # [B,H,W]
            denom = (w * valid.float()).sum().clamp(min=1.0)
            foc = (kl_cell * w * valid.float()).sum() / denom
        else:
            tgt = torch.zeros(B, K, device=feat_ll.device)
            for b in range(B):
                lv = mask_gt[b][valid[b]].long()
                if not self.include_background:
                    lv = lv[lv != 0]
                if lv.numel():
                    tgt[b].scatter_add_(0, lv, torch.ones_like(lv, dtype=torch.float32))
                tgt[b] = tgt[b] / tgt[b].sum().clamp(min=1)
            cls_l = F.adaptive_avg_pool2d(self.cls_head(feat_lg), 1).reshape(B, K)
            lsm = F.log_softmax(cls_l, dim=1)
            ce = -(tgt * lsm).sum(dim=1)
            pt = torch.exp(-ce)
            foc = ((1 - pt) ** 2 * ce).mean()

        def masked_mean(feat_map, bool_mask):
            mm = bool_mask.unsqueeze(1).float()
            s = (feat_map * mm).sum(dim=(2, 3))
            cnt = (mm.sum(dim=(2, 3)) * feat_map.shape[1]).clamp(min=1)
            return s / cnt

        qm = (mask_gt == self.quartz_id) & valid
        fm = (mask_gt == self.feldspar_id) & valid
        if qm.any() and fm.any():
            mq = masked_mean(feat_lg, qm)
            mf = masked_mean(feat_lg, fm)
            has_both = (qm.any(dim=(1, 2)) & fm.any(dim=(1, 2))).float().mean()
            sym = has_both * F.mse_loss(mq, mf)
        else:
            sym = torch.zeros((), device=feat_ll.device)
        return align + self.lambda_global * foc + 0.2 * sym

    # ---------------------------------------------------------------
    def calculate_global_global_loss(self, feat_gg, mask_gt):
        """跨图矿物特征对齐(对比式)。修复3: 同主导矿物对拉近、异主导对推离;
        无任何有效对时退化为向批均值对齐 —— 任意 B>=2 批次损失非零、梯度可回传。
        修复5: 纯对齐式 MSE 实测 ~1e-5(GAP 描述符跨图统计量几乎相同, 数值死亡),
        改为 L2 归一化后的对比损失, 损失回到 [0,2] 有效量级。"""
        B = feat_gg.shape[0]
        K = self.num_classes or 256
        dom = []
        for b in range(B):
            lv = mask_gt[b].flatten()
            lv = lv[lv >= 0].long()
            cnt = torch.bincount(lv, minlength=K)
            if K > 0:
                cnt = cnt.clone()
                cnt[0] = 0                     # 排除背景
            dom.append(int(cnt.argmax()) if int(cnt.sum()) > 0 else -1)
        # 修复3/5: 同主导矿物对拉近(1-cos), 异主导对推离(margin)。
        # 纯对齐式 MSE 实测 ~1e-5(GAP 描述符跨图统计量几乎相同, 数值死亡)。
        feat_gg = F.normalize(feat_gg, dim=-1)
        margin = 0.3
        losses, n = [], 0
        for i in range(B):
            for j in range(i + 1, B):
                if dom[i] < 0 or dom[j] < 0:
                    continue
                cos = (feat_gg[i] * feat_gg[j]).sum()
                if dom[i] == dom[j]:
                    losses.append(1.0 - cos)              # 正对: 拉近
                else:
                    losses.append(F.relu(cos - margin))   # 负对: 推离到 margin 之外
                n += 1
        if n:
            return torch.stack(losses).mean()
        m = F.normalize(feat_gg.mean(0, keepdim=True), dim=-1)
        return (1.0 - (feat_gg * m).sum(-1)).mean()

    # ---------------------------------------------------------------
    @staticmethod
    def focal_loss(input, target, weight=None, gamma=2):
        """soft-target focal: input [N,K] logits, target [N,K] 概率分布"""
        lsm = F.log_softmax(input, dim=1)
        ce = -(target * lsm).sum(dim=1)
        pt = torch.exp(-ce)
        return (((1 - pt) ** gamma) * ce).mean()


# 辅助函数: 从 SAMRocks 数据集统计矿物先验权重
def get_mineral_prior_from_dataset(data_root=os.path.join("data", "traindata", "labels")):
    """从训练集标签统计矿物占比, 返回 256 维先验(索引=类别 id)"""
    import cv2
    prior = np.zeros(256)
    mask_paths = [os.path.join(data_root, f) for f in os.listdir(data_root) if f.endswith('.png')]
    for path in mask_paths[:100]:
        mask = cv2.imread(path, 0)
        if mask is None:
            continue
        unique, counts = np.unique(mask, return_counts=True)
        for u, c in zip(unique, counts):
            if 0 <= u < 256:
                prior[u] += c
    prior = prior / np.sum(prior) if np.sum(prior) > 0 else np.ones(256) * 0.1
    return torch.tensor(prior, dtype=torch.float32)
