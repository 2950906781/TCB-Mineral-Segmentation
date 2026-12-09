# -*- coding: utf-8 -*-
"""
run_tcm_bestline.py -- TC-SAM 提分训练（复用既有 soft_cache，不改模型/不改协议）

动机（见 .workbuddy/memory/2026-11-06.md）:
  原 run_training_triple_constraints_soft.py 的 best val OA 约 54.75%，且普遍出现
  "best 高、final 崩塌"（tc_lr3e-3: 55.39% -> 38.99%）。本脚本用纯训练技巧提分，
  不增加 TCM 参数、不换评测协议、不动 SAM 冻结特征，因此不破坏论文"0.2 M 轻量头"的卖点。

提分机制（全部可用环境变量单独开关，便于逐项归因）:
  BL_AUG      1 = 训练时 8 种 dihedral 几何增强（feat/label/soft 同步变换），等价 8x 数据
  BL_SCHED    cosine = 余弦退火 lr（防后期发散）；none = 固定 lr
  BL_ANNEAL   1 = 约束权重 alpha/beta/gamma 线性退火，末期让 CE 收尾精修
  BL_PATIENCE 早停耐心（0 = 不早停）；始终保存并回载 best checkpoint
  BL_TTA      1 = 验证时 8 变换 logits 平均（推理增强）
  BL_WIDE     1 = 像素头隐藏通道 128 -> 256（容量对照组，会略微增加参数）
  BL_CAP      1 = 像素头插入 3x3 空间卷积 + 1x1 瓶颈（配 BL_WIDE=1 得 0.931 M）
  BL_TAU      SupCon 温度；BL_GAMMA = GG 权重；BL_LS = label smoothing

评测口径与论文 §4.2 完全一致: 53 张 soft_cache / seed42 切 45train+8val /
8 张留出薄片逐 epoch 像素 OA / 取各自 best epoch。不含 cv2 依赖（用 PIL 读测试标签）。

输出: Main/experiment_bestline/<BL_TAG>/training_results.json
"""
import os, sys, json, time, random, glob
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

_ROOT = os.environ.get("TCB_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ROOT = _ROOT
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
CACHE = os.environ.get("TCB_CACHE", os.path.join(ROOT, "data", "soft_cache"))
TE_LAB = os.environ.get("TCB_TEST_LABEL", os.path.join(ROOT, "data", "testdata", "labels", "test_section.png"))


def E(k, d):
    return os.environ.get(k, d)


TAG = E("BL_TAG", "ref")
SEED = int(E("BL_SEED", "0"))
EPOCHS = int(E("BL_EPOCHS", "60"))
LR = float(E("BL_LR", "1e-3"))
AUG = int(E("BL_AUG", "1"))
# BL_AUG_N: 训练时随机采样的几何视角数。8 = 原 8-dihedral；2 = 只保留
# {原图, 水平镜像}，即用户要求的"扩一倍"；0/1 = 不做增强。
AUG_N = int(E("BL_AUG_N", "8"))
SCHED = E("BL_SCHED", "cosine")
PATIENCE = int(E("BL_PATIENCE", "20"))
ANNEAL = int(E("BL_ANNEAL", "1"))
TTA = int(E("BL_TTA", "0"))
WIDE = int(E("BL_WIDE", "0"))
CAP = int(E("BL_CAP", "0"))     # 1 = 深层像素头（3x3 空间卷积 + 1x1 瓶颈）
# BL_HEAD: conv = 原逐像素卷积头（默认，旧 checkpoint 复现不变）；
#   maskattn = 2025 改进 Mask2Former 的 masked-attention class-query 头；
#   fuse = 两者 logits 门控融合。三者都吃同一份 TCM refined features，
#   冻结编码器 / LL-LG-GG 三约束 / loss / 数据协议全部不动。
HEAD = E("BL_HEAD", "conv")
HEAD_DIM = int(E("BL_HEAD_DIM", "192"))
HEAD_LAYERS = int(E("BL_HEAD_LAYERS", "2"))
LS = float(E("BL_LS", "0.0"))
# BL_SOFTCE: 0..1，用缓存里的 per-cell 类别占比直方图替代"多数投票硬标签"做 CE 的比例。
#   多数投票会把 16x16 cell 里的小类直接抹掉（class 15 仅 0.61%），soft 直方图保留它们。
# BL_CB: >0 时对 CE 做 class-balanced 重加权，权重 = (类频次)^(-CB)，归一化到均值 1。
SOFTCE = float(E("BL_SOFTCE", "0.0"))
CB = float(E("BL_CB", "0.0"))
# BL_LA: logit adjustment (Menon et al. 2021 / GBS 2026)。训练时给 CE 的 logits
#   加 LA*log(类先验)，推理时 argmax 用原始 logits -> 等价于学一个先验校正后的分类器，
#   在不牺牲常见类的前提下抬高稀有类的决策边界。不增加任何参数。
LA = float(E("BL_LA", "0.0"))
ALPHA = float(E("BL_ALPHA", "1.0"))
BETA = float(E("BL_BETA", "1.0"))
GAMMA = float(E("BL_GAMMA", "0.25"))
TAU = float(E("BL_TAU", "0.1"))
SIGMA = float(E("BL_SIGMA", "0.35"))
BATCH = 4
N_VAL = 8
N_CLS = 16

# 这些环境变量在 DoubleConstraints 模块 import 时就被求值，必须先设置
os.environ["TC_TAU"] = str(TAU)
os.environ["TC_SIGMA"] = str(SIGMA)

OUT = os.path.join(ROOT, "Main", "experiment_bestline", TAG)
os.makedirs(OUT, exist_ok=True)
LOG = os.path.join(OUT, "train_log.txt")
_lines = []


def log(m):
    print(m, flush=True)
    _lines.append(str(m))
    with open(LOG, "w", encoding="utf-8") as f:
        f.write("\n".join(_lines))


# BL_THREADS：多任务并行时显式限制 torch intra-op 线程数。
# 默认 PyTorch 会按物理核数开 20 线程；8 个任务 = 160+ 线程抢 20 核，实测 epoch 慢 15 倍。
THREADS = int(E("BL_THREADS", "0"))
if THREADS > 0:
    torch.set_num_threads(THREADS)
    torch.set_num_interop_threads(1)
torch.manual_seed(SEED)
random.seed(SEED)
np.random.seed(SEED)
DEV = torch.device("cpu")

# ---------------- 数据 ----------------
# BL_DATA=dataset_v2 时读"已落盘扩一倍"的整理数据集（BL_AUG 必须为 0）；
# 默认 cache 时走与原脚本逐位一致的 seed42 45train/8val 切分。
DATA = E("BL_DATA", "cache")


def _item(z):
    return {"feat": z["feat"].astype(np.float32),
            "lab": z["hard"].astype(np.int64),
            "soft": z["soft"].astype(np.float32)}


if DATA == "dataset_v2":
    D2 = os.path.join(ROOT, "Main", "experiment_bestline", "dataset_v2")
    tr = [_item(np.load(p)) for p in sorted(glob.glob(os.path.join(D2, "train", "*.npz")))]
    va = [_item(np.load(p)) for p in sorted(glob.glob(os.path.join(D2, "val", "*.npz")))]
    assert len(tr) == 90 and len(va) == N_VAL, (len(tr), len(va))
    log("data=dataset_v2 (2x, augmentation already materialised) train=%d val=%d" % (len(tr), len(va)))
else:
    names = sorted([f for f in os.listdir(CACHE) if f.startswith("tr_") and f.endswith(".npz")],
                   key=lambda s: int(s.split("_")[1].split(".")[0]))
    items = []
    for f in names:
        z = np.load(os.path.join(CACHE, f))
        lab = z["hard"]
        if (lab >= 0).sum() == 0:
            continue
        items.append(_item(z))
    rng = np.random.RandomState(42)
    idx = rng.permutation(len(items))
    val_idx = set(idx[:N_VAL].tolist())
    tr = [it for i, it in enumerate(items) if i not in val_idx]
    va = [it for i, it in enumerate(items) if i in val_idx]
    log("train=%d val=%d (protocol identical to run_training_triple_constraints_soft.py)" % (len(tr), len(va)))

# 矿物先验：训练集类别频次 -> 256 维
prior = np.zeros(256, dtype=np.float32)
for it in tr:
    lv, cnt = np.unique(it["lab"][it["lab"] >= 0], return_counts=True)
    for l, c in zip(lv, cnt):
        if 0 <= l < 256:
            prior[l] += c
prior = prior / max(prior.sum(), 1)
prior_t = torch.from_numpy(prior).reshape(1, 256, 1, 1)

# 类平衡权重：按训练集 token 频次，幂律逆频次，均值归一到 1（不改变 loss 量级）
def _cb_weights(power):
    f = prior[:N_CLS].copy()
    w = 1.0 / np.power(np.maximum(f, 1e-6), power)
    w = w / max(w.mean(), 1e-8)
    return torch.from_numpy(w.astype(np.float32))

CB_W = _cb_weights(CB) if CB > 0 else None
# logit-adjustment 的先验偏置：只在 CE 里加，evaluate 的 argmax 不加
LA_BIAS = (LA * torch.log(torch.from_numpy(prior[:N_CLS].copy()) + 1e-8)
           .reshape(1, N_CLS, 1, 1)) if LA > 0 else 0.0


def crop_to_feat(lab, feat):
    _, _, fh, fw = feat.shape
    t = np.full((fh, fw), -1, dtype=np.int64)
    h, w = min(fh, lab.shape[0]), min(fw, lab.shape[1])
    t[:h, :w] = lab[:h, :w]
    return torch.from_numpy(t)


def make_batch(samples):
    feats = torch.cat([torch.from_numpy(b["feat"]) for b in samples], 0)
    labs = torch.stack([crop_to_feat(b["lab"], samples[0]["feat"]) for b in samples], 0)
    softs = torch.stack([torch.from_numpy(b["soft"]) for b in samples], 0)
    return feats, labs, softs


# ---------------- 8 种 dihedral 同步变换 ----------------
def apply_dihedral(feats, labs, softs, k, flip):
    # feats (B,C,H,W) / labs (B,H,W) / softs (B,H,W,C)
    if k:
        feats = torch.rot90(feats, k, (-2, -1))
        labs = torch.rot90(labs, k, (-2, -1))
        softs = torch.rot90(softs, k, (-3, -2))
    if flip:
        feats = torch.flip(feats, (-1,))
        labs = torch.flip(labs, (-1,))
        softs = torch.flip(softs, (-2,))
    return feats, labs, softs


def undo_dihedral(logits, k, flip):
    # logits (B,N,H,W)，把增强后的预测逆变换回原坐标
    if flip:
        logits = torch.flip(logits, (-1,))
    if k:
        logits = torch.rot90(logits, (4 - k) % 4, (-2, -1))
    return logits


def sample_transform(n):
    """从 n 个允许的几何视角里等概率取一个（含原图）。
    n=2 -> {identity, 水平镜像} = 数据规模扩一倍；
    n=8 -> 原 4 旋转 x 2 镜像。"""
    if n <= 1:
        return 0, False
    if n == 2:
        return 0, bool(random.getrandbits(1))
    return random.randrange(4), bool(random.getrandbits(1))


# ---------------- 模型 ----------------
from DoubleConstraints import TripleConstraintsModule
from heads_tcm import build_tcm_head


tcm = TripleConstraintsModule(in_channels=256, num_classes=N_CLS, quartz_id=5, feldspar_id=7,
                              alpha=ALPHA, beta=BETA, gamma=GAMMA, sample_pixels=512)
head = build_tcm_head(HEAD, WIDE, CAP, HEAD_DIM, HEAD_LAYERS)
n_par_tcm = sum(p.numel() for p in tcm.parameters())
n_par_head = sum(p.numel() for p in head.parameters())
opt = torch.optim.Adam(list(tcm.parameters()) + list(head.parameters()), lr=LR)
sched = (torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=LR * 0.01)
         if SCHED == "cosine" else None)
log("config tag=%s seed=%d ep=%d lr=%g aug=%d aug_n=%d sched=%s anneal=%d tta=%d head=%s wide=%d "
    "cap=%d alpha=%.2f beta=%.2f gamma=%.2f tau=%.2f ls=%.2f | params TCM=%d head=%d total=%.3fM"
    % (TAG, SEED, EPOCHS, LR, AUG, AUG_N, SCHED, ANNEAL, TTA, HEAD, WIDE, CAP,
       ALPHA, BETA, GAMMA, TAU, LS,
       n_par_tcm, n_par_head, (n_par_tcm + n_par_head) / 1e6))


def train_step(samples):
    feats, labs, softs = make_batch(samples)
    k, fl = 0, False
    if AUG:
        k, fl = sample_transform(AUG_N)
        feats, labs, softs = apply_dihedral(feats, labs, softs, k, fl)
    opt.zero_grad()
    feat_out, ld = tcm(feats, mask_gt=labs, soft_gt=softs, mineral_prior=prior_t)
    logits = head(feat_out)
    valid = (labs >= 0).float()
    hard_map = F.cross_entropy(logits + LA_BIAS, labs.clamp(min=0), ignore_index=-1,
                               label_smoothing=LS, reduction="none")
    if SOFTCE > 0:
        # soft [B,H,W,K] -> [B,K,H,W]；无效 cell 的直方图全 0，天然不贡献梯度
        sg = softs.permute(0, 3, 1, 2).float()
        sg = sg[:, :, :logits.shape[2], :logits.shape[3]].contiguous()
        soft_map = -(sg * F.log_softmax(logits, dim=1)).sum(dim=1)
        ce_map = (1.0 - SOFTCE) * hard_map + SOFTCE * soft_map
    else:
        ce_map = hard_map
    ce_map = ce_map * valid
    if CB_W is not None:
        wmap = CB_W[labs.clamp(min=0)] * valid
        ce = (ce_map * wmap).sum() / wmap.sum().clamp(min=1.0)
    else:
        ce = ce_map.sum() / valid.sum().clamp(min=1.0)
    loss = ce + sum(ld.values())
    loss.backward()
    opt.step()
    return float(ce.detach())


@torch.no_grad()
def evaluate(dataset):
    tcm.eval()
    head.eval()
    oas = []
    for i in range(0, len(dataset), BATCH):
        feats, labs, softs = make_batch(dataset[i:i + BATCH])
        if TTA:
            acc = None
            for k in range(4):
                for fl in (False, True):
                    f2, _, _ = apply_dihedral(feats, labs, softs, k, fl)
                    lg = head(tcm(f2, mineral_prior=prior_t)[0])
                    lg = undo_dihedral(lg, k, fl)
                    acc = lg if acc is None else acc + lg
            logits = acc / 8.0
        else:
            logits = head(tcm(feats, mineral_prior=prior_t)[0])
        pred = logits[:, :, :labs.shape[1], :labs.shape[2]].argmax(1)
        m = labs >= 0
        oas.append(float((pred[m] == labs[m]).float().mean()))
    tcm.train()
    head.train()
    return float(np.mean(oas))


@torch.no_grad()
def test_fullres():
    z = np.load(os.path.join(CACHE, "test.npz"))
    feat = torch.from_numpy(z["feat"].astype(np.float32))
    rows, cols, sh, sw = (int(z["rows"]), int(z["cols"]), int(z["sh"]), int(z["sw"]))
    gt = np.array(Image.open(TE_LAB).convert("L"))
    H, W = gt.shape
    tcm.eval()
    head.eval()
    logits = head(tcm(feat, mineral_prior=prior_t)[0])
    cell = F.interpolate(logits, size=(rows, cols), mode="bilinear",
                         align_corners=False)[0].argmax(0).numpy().astype(np.uint8)
    pred = np.array(Image.fromarray(cell).resize((W, H), Image.NEAREST))
    mask = np.zeros((H, W), bool)
    mask[:min(sh, H), :min(sw, W)] = True
    tcm.train()
    head.train()
    return float((pred[mask] == gt[mask]).astype(np.float32).mean())


# ---------------- 训练 ----------------
best, best_ep, best_state = -1.0, 0, None
no_improve = 0
hist = []
t0 = time.time()
for ep in range(1, EPOCHS + 1):
    if ANNEAL:
        frac = 1.0 - 0.8 * (ep - 1) / max(EPOCHS - 1, 1)
        tcm.alpha, tcm.beta, tcm.gamma = ALPHA * frac, BETA * frac, GAMMA * frac
    order = list(range(len(tr)))
    random.shuffle(order)
    csum, nb = 0.0, 0
    for i in range(0, len(order), BATCH):
        b = [tr[j] for j in order[i:i + BATCH]]
        if len(b) < 2:      # BN 在 batch=1 时无定义，与原脚本一致
            continue
        csum += train_step(b)
        nb += 1
    if sched:
        sched.step()
    v = evaluate(va)
    hist.append({"ep": ep, "ce": csum / max(nb, 1), "val_oa": v,
                 "lr": float(opt.param_groups[0]["lr"])})
    if v > best:
        best, best_ep = v, ep
        best_state = {"tcm": {k: t.detach().cpu().clone() for k, t in tcm.state_dict().items()},
                      "head": {k: t.detach().cpu().clone() for k, t in head.state_dict().items()}}
        no_improve = 0
        mark = " *"
    else:
        no_improve += 1
        mark = ""
    if ep % 5 == 0 or ep == 1 or mark:
        log("ep %02d/%d | CE=%.4f lr=%.2e | val OA=%.4f%s" %
            (ep, EPOCHS, csum / max(nb, 1), opt.param_groups[0]["lr"], v, mark))
    if PATIENCE and no_improve >= PATIENCE:
        log("early stop @ ep %d (no improvement for %d epochs)" % (ep, PATIENCE))
        break

tcm.load_state_dict(best_state["tcm"])
head.load_state_dict(best_state["head"])
val_best = evaluate(va)
test_oa = test_fullres()
log("BEST val OA=%.4f @ ep %d | reloaded val=%.4f | test fullres=%.4f | %.0fs"
    % (best, best_ep, val_best, test_oa, time.time() - t0))

summary = {
    "tag": TAG,
    "config": {"seed": SEED, "epochs": EPOCHS, "lr": LR, "aug": AUG, "aug_n": AUG_N, "sched": SCHED,
               "anneal": ANNEAL, "patience": PATIENCE, "tta": TTA, "wide": WIDE, "cap": CAP,
               "head": HEAD, "head_dim": HEAD_DIM, "head_layers": HEAD_LAYERS,
               "alpha": ALPHA, "beta": BETA, "gamma": GAMMA, "tau": TAU,
               "sigma": SIGMA, "label_smoothing": LS, "soft_ce": SOFTCE, "class_balance": CB,
               "logit_adjustment": LA,
               "n_train": len(tr), "n_val": len(va),
               "params_tcm": n_par_tcm, "params_head": n_par_head,
               "params_total": n_par_tcm + n_par_head},
    "val_oa_best": best,
    "best_epoch": best_ep,
    "val_oa_reloaded": val_best,
    "test_fullres_oa": test_oa,
    "elapsed_sec": round(time.time() - t0, 1),
    "hist": hist,
}
with open(os.path.join(OUT, "training_results.json"), "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=1)
torch.save({"tcm": best_state["tcm"], "head": best_state["head"],
            "best_epoch": best_ep, "best_val_oa": best}, os.path.join(OUT, "checkpoint_best.pth"))
log("saved -> %s" % OUT)
