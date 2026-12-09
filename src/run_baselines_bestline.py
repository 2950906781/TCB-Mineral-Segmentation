# -*- coding: utf-8 -*-
"""
run_baselines_bestline.py -- 给基线完全相同的训练待遇（公平对照）

与 run_tcm_bestline.py 一一对应：同一 45/8 切分、同一 8-dihedral 几何增强、
同一 cosine lr、同一早停 + best checkpoint、同一 TTA。唯一差别是模型本身。
用于回答 "只给 TC-SAM 加训练技巧是否不公平"。

用法：
  BL_MODEL=segformer_b0|segformer_slim|deeplabv3plus
  BL_TAG / BL_SEED / BL_EPOCHS / BL_LR / BL_AUG / BL_SCHED / BL_PATIENCE / BL_TTA
输出：Main/experiment_bestline/<BL_TAG>/training_results.json
"""
import os, sys, json, time, random, glob
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

_ROOT = os.environ.get("TCB_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ROOT = _ROOT
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # heads_tcm.py / heads_recent.py
CACHE = os.environ.get("TCB_CACHE", os.path.join(ROOT, "data", "soft_cache"))
TE_LAB = os.environ.get("TCB_TEST_LABEL", os.path.join(ROOT, "data", "testdata", "labels", "test_section.png"))


def E(k, d):
    return os.environ.get(k, d)


TAG = E("BL_TAG", "base_ref")
MODEL = E("BL_MODEL", "segformer_b0")
SEED = int(E("BL_SEED", "0"))
EPOCHS = int(E("BL_EPOCHS", "60"))
LR = float(E("BL_LR", "1e-3"))
AUG = int(E("BL_AUG", "1"))
# 与 run_tcm_bestline.py 的 BL_AUG_N 一一对应，保证基线拿到完全相同的增强预算
AUG_N = int(E("BL_AUG_N", "8"))
SCHED = E("BL_SCHED", "cosine")
PATIENCE = int(E("BL_PATIENCE", "20"))
TTA = int(E("BL_TTA", "0"))
# BL_SOFTCE / BL_CB：损失对照实验专用。给基线原样套上 TC-SAM 的
# label-distribution CE 与 class-balanced 权重，用来验证「赢在地质约束」而非「赢在换 loss」。
# 默认 0 = 标准 hard-label CE（正文主对照）。
SOFTCE = float(E("BL_SOFTCE", "0.0"))
CB = float(E("BL_CB", "0.0"))
BATCH, N_VAL, N_CLS = 4, 8, 16

OUT = os.path.join(ROOT, "Main", "experiment_bestline", TAG)
os.makedirs(OUT, exist_ok=True)
LOG = os.path.join(OUT, "train_log.txt")
_lines = []


def log(m):
    print(m, flush=True)
    _lines.append(str(m))
    with open(LOG, "w", encoding="utf-8") as f:
        f.write("\n".join(_lines))


# BL_THREADS：多任务并行时显式限制 torch intra-op 线程数（见 run_tcm_bestline.py 注释）
THREADS = int(E("BL_THREADS", "0"))
if THREADS > 0:
    torch.set_num_threads(THREADS)
    torch.set_num_interop_threads(1)
torch.manual_seed(SEED)
random.seed(SEED)
np.random.seed(SEED)
DEV = torch.device("cpu")

DATA = E("BL_DATA", "cache")


def _item(z):
    d = {"feat": z["feat"].astype(np.float32), "lab": z["hard"].astype(np.int64)}
    if SOFTCE > 0 and "soft" in z:
        d["soft"] = z["soft"].astype(np.float32)
    return d


if DATA == "dataset_v2":
    D2 = os.path.join(ROOT, "Main", "experiment_bestline", "dataset_v2")
    tr = [_item(np.load(p)) for p in sorted(glob.glob(os.path.join(D2, "train", "*.npz")))]
    va = [_item(np.load(p)) for p in sorted(glob.glob(os.path.join(D2, "val", "*.npz")))]
    assert len(tr) == 90 and len(va) == N_VAL, (len(tr), len(va))
    log("data=dataset_v2 (2x) train=%d val=%d model=%s" % (len(tr), len(va), MODEL))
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
    log("train=%d val=%d model=%s (identical protocol to run_tcm_bestline.py)" % (len(tr), len(va), MODEL))


# 类平衡权重：与 run_tcm_bestline.py 完全同一套 (类频次)^(-CB)，均值归一到 1
prior = np.zeros(256, dtype=np.float32)
for it in tr:
    lv, cnt = np.unique(it["lab"][it["lab"] >= 0], return_counts=True)
    for l, c in zip(lv, cnt):
        if 0 <= l < 256:
            prior[l] += c
prior = prior / max(prior.sum(), 1)
CB_W = None
if CB > 0:
    f = prior[:N_CLS].copy()
    w = 1.0 / np.power(np.maximum(f, 1e-6), CB)
    w = w / max(w.mean(), 1e-8)
    CB_W = torch.from_numpy(w.astype(np.float32))


def crop_to_feat(lab, feat):
    _, _, fh, fw = feat.shape
    t = np.full((fh, fw), -1, dtype=np.int64)
    h, w = min(fh, lab.shape[0]), min(fw, lab.shape[1])
    t[:h, :w] = lab[:h, :w]
    return torch.from_numpy(t)


def make_batch(samples):
    feats = torch.cat([torch.from_numpy(b["feat"]) for b in samples], 0)
    labs = torch.stack([crop_to_feat(b["lab"], samples[0]["feat"]) for b in samples], 0)
    softs = (torch.stack([torch.from_numpy(b["soft"]) for b in samples], 0)
             if SOFTCE > 0 and "soft" in samples[0] else None)
    return feats, labs, softs


def apply_dihedral(feats, labs, k, flip):
    if k:
        feats = torch.rot90(feats, k, (-2, -1))
        labs = torch.rot90(labs, k, (-2, -1))
    if flip:
        feats = torch.flip(feats, (-1,))
        labs = torch.flip(labs, (-1,))
    return feats, labs


def undo_dihedral(logits, k, flip):
    if flip:
        logits = torch.flip(logits, (-1,))
    if k:
        logits = torch.rot90(logits, (4 - k) % 4, (-2, -1))
    return logits


def sample_transform(n):
    if n <= 1:
        return 0, False
    if n == 2:
        return 0, bool(random.getrandbits(1))
    return random.randrange(4), bool(random.getrandbits(1))


def build_model():
    torch.manual_seed(SEED)
    random.seed(SEED)
    np.random.seed(SEED)
    from heads_recent import RECENT_HEADS, build_recent
    if MODEL in RECENT_HEADS:
        # 2025/2026 文献风格解码头：同一冻结特征、同一 loss、同一配方
        return build_recent(MODEL)
    if MODEL == "segformer_b0":
        from transformers import SegformerConfig, SegformerForSemanticSegmentation
        cfg = SegformerConfig(num_channels=256, num_labels=N_CLS, depths=[2, 2, 2, 2],
                              hidden_sizes=[32, 64, 160, 256], decoder_hidden_size=64)
        return SegformerForSemanticSegmentation(cfg)
    if MODEL == "segformer_slim":
        from transformers import SegformerConfig, SegformerForSemanticSegmentation
        cfg = SegformerConfig(num_channels=256, num_labels=N_CLS, depths=[1, 1, 1, 1],
                              hidden_sizes=[8, 16, 32, 64], decoder_hidden_size=16,
                              num_attention_heads=[1, 1, 2, 4])
        return SegformerForSemanticSegmentation(cfg)
    if MODEL == "deeplabv3plus":
        import torchvision
        net = torchvision.models.segmentation.deeplabv3_resnet50(
            weights=None, weights_backbone=None, num_classes=N_CLS)
        net.backbone.conv1 = nn.Conv2d(256, 64, 7, stride=2, padding=3, bias=False)
        return net
    raise ValueError("unknown BL_MODEL " + MODEL)


net = build_model()
n_par = sum(p.numel() for p in net.parameters())
opt = torch.optim.Adam(net.parameters(), lr=LR)
sched = (torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=LR * 0.01)
         if SCHED == "cosine" else None)
log("config tag=%s model=%s seed=%d ep=%d lr=%g aug=%d sched=%s tta=%d | params=%.3fM"
    % (TAG, MODEL, SEED, EPOCHS, LR, AUG, SCHED, TTA, n_par / 1e6))


def logits_of(feats, target_hw):
    out = net(feats)
    if torch.is_tensor(out):                       # 自定义 head 直接返回 logits
        lg = out
    elif isinstance(out, dict) and "out" in out:
        lg = out["out"]
    else:
        lg = out.logits
    if lg.shape[-2:] != target_hw:
        lg = F.interpolate(lg, size=target_hw, mode="bilinear", align_corners=False)
    return lg


def train_step(samples):
    feats, labs, softs = make_batch(samples)
    k, fl = 0, False
    if AUG:
        k, fl = sample_transform(AUG_N)
        feats, labs = apply_dihedral(feats, labs, k, fl)
        if softs is not None:
            if k:
                softs = torch.rot90(softs, k, (-3, -2))
            if fl:
                softs = torch.flip(softs, (-2,))
    opt.zero_grad()
    lg = logits_of(feats, labs.shape[-2:])
    valid = (labs >= 0).float()
    hard_map = F.cross_entropy(lg, labs.clamp(min=0), ignore_index=-1, reduction="none")
    if SOFTCE > 0 and softs is not None:
        sg = softs.permute(0, 3, 1, 2).float()
        sg = sg[:, :, :lg.shape[2], :lg.shape[3]].contiguous()
        soft_map = -(sg * F.log_softmax(lg, dim=1)).sum(dim=1)
        ce_map = (1.0 - SOFTCE) * hard_map + SOFTCE * soft_map
    else:
        ce_map = hard_map
    ce_map = ce_map * valid
    if CB_W is not None:
        wmap = CB_W[labs.clamp(min=0)] * valid
        loss = (ce_map * wmap).sum() / wmap.sum().clamp(min=1.0)
    else:
        loss = ce_map.sum() / valid.sum().clamp(min=1.0)
    loss.backward()
    opt.step()
    return float(loss.detach())


@torch.no_grad()
def evaluate(dataset):
    net.eval()
    oas = []
    for i in range(0, len(dataset), BATCH):
        feats, labs, _ = make_batch(dataset[i:i + BATCH])
        hw = labs.shape[-2:]
        if TTA:
            acc = None
            for k in range(4):
                for fl in (False, True):
                    f2, _ = apply_dihedral(feats, labs, k, fl)
                    lg = logits_of(f2, hw)
                    lg = undo_dihedral(lg, k, fl)
                    acc = lg if acc is None else acc + lg
            lg = acc / 8.0
        else:
            lg = logits_of(feats, hw)
        pred = lg[:, :, :hw[0], :hw[1]].argmax(1)
        m = labs >= 0
        oas.append(float((pred[m] == labs[m]).float().mean()))
    net.train()
    return float(np.mean(oas))


@torch.no_grad()
def test_fullres():
    z = np.load(os.path.join(CACHE, "test.npz"))
    feat = torch.from_numpy(z["feat"].astype(np.float32))
    rows, cols, sh, sw = (int(z["rows"]), int(z["cols"]), int(z["sh"]), int(z["sw"]))
    gt = np.array(Image.open(TE_LAB).convert("L"))
    H, W = gt.shape
    net.eval()
    lg = logits_of(feat, (rows, cols))
    cell = F.interpolate(lg, size=(rows, cols), mode="bilinear",
                         align_corners=False)[0].argmax(0).numpy().astype(np.uint8)
    pred = np.array(Image.fromarray(cell).resize((W, H), Image.NEAREST))
    mask = np.zeros((H, W), bool)
    mask[:min(sh, H), :min(sw, W)] = True
    net.train()
    return float((pred[mask] == gt[mask]).astype(np.float32).mean())


best, best_ep, best_state = -1.0, 0, None
no_improve, hist, t0 = 0, [], time.time()
for ep in range(1, EPOCHS + 1):
    order = list(range(len(tr)))
    random.shuffle(order)
    csum, nb = 0.0, 0
    for i in range(0, len(order), BATCH):
        b = [tr[j] for j in order[i:i + BATCH]]
        if len(b) < 2:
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
        best_state = {k: t.detach().cpu().clone() for k, t in net.state_dict().items()}
        no_improve, mark = 0, " *"
    else:
        no_improve += 1
        mark = ""
    if ep % 5 == 0 or ep == 1 or mark:
        log("ep %02d/%d | CE=%.4f lr=%.2e | val OA=%.4f%s"
            % (ep, EPOCHS, csum / max(nb, 1), opt.param_groups[0]["lr"], v, mark))
    if PATIENCE and no_improve >= PATIENCE:
        log("early stop @ ep %d" % ep)
        break

net.load_state_dict(best_state)
val_best = evaluate(va)
test_oa = test_fullres()
log("BEST val OA=%.4f @ ep %d | reloaded val=%.4f | test fullres=%.4f | %.0fs"
    % (best, best_ep, val_best, test_oa, time.time() - t0))

summary = {
    "tag": TAG, "config": {"model": MODEL, "seed": SEED, "epochs": EPOCHS, "lr": LR,
                           "aug": AUG, "aug_n": AUG_N, "sched": SCHED, "patience": PATIENCE, "tta": TTA,
                           "soft_ce": SOFTCE, "class_balance": CB, "data": DATA,
                           "params": n_par, "n_train": len(tr), "n_val": len(va)},
    "val_oa_best": best, "best_epoch": best_ep,
    "val_oa_reloaded": val_best, "test_fullres_oa": test_oa,
    "elapsed_sec": round(time.time() - t0, 1), "hist": hist,
}
with open(os.path.join(OUT, "training_results.json"), "w", encoding="utf-8") as f:
    json.dump(summary, f, ensure_ascii=False, indent=1)
torch.save({"net": best_state, "best_epoch": best_ep, "best_val_oa": best},
           os.path.join(OUT, "checkpoint_best.pth"))
log("saved -> %s" % OUT)
