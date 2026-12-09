# -*- coding: utf-8 -*-
"""
eval_bestline.py -- 从 best checkpoint 计算多指标对比（无需重训练）

像素 OA 被 abundant class 主导，是公认偏弱的指标；TC-SAM 的三项约束针对的是
稀有类与跨切片一致性，用 macro-F1 / mIoU / rare-class recall 更能如实反映。
本脚本对任意 experiment_bestline/<tag> 的 checkpoint 统一计算：
  pixel OA / macro-F1 / mIoU / rare-class recall / per-slice OA std

用法:
  python eval_bestline.py ref30_s0 full_s0 seg_b0_fair_s0
输出: Main/experiment_bestline/metrics_compare.json + 终端对比表
"""
import os, sys, json
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_ROOT = os.environ.get("TCB_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ROOT = _ROOT
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))   # heads_tcm.py / heads_recent.py
CACHE = os.environ.get("TCB_CACHE", os.path.join(ROOT, "data", "soft_cache"))
BASE = os.environ.get("TCB_RESULTS", os.path.join(ROOT, "results"))
N_CLS, BATCH, N_VAL = 16, 4, 8
_PRIOR = None       # 训练时用的矿物类别先验，main() 中填充


def load_items():
    names = sorted([f for f in os.listdir(CACHE) if f.startswith("tr_") and f.endswith(".npz")],
                   key=lambda s: int(s.split("_")[1].split(".")[0]))
    items = []
    for f in names:
        z = np.load(os.path.join(CACHE, f))
        lab = z["hard"]
        if (lab >= 0).sum() == 0:
            continue
        items.append({"feat": z["feat"].astype(np.float32), "lab": lab.astype(np.int64)})
    rng = np.random.RandomState(42)
    idx = rng.permutation(len(items))
    val_idx = set(idx[:N_VAL].tolist())
    tr = [it for i, it in enumerate(items) if i not in val_idx]
    va = [it for i, it in enumerate(items) if i in val_idx]
    return tr, va


def crop_to_feat(lab, feat):
    _, _, fh, fw = feat.shape
    t = np.full((fh, fw), -1, dtype=np.int64)
    h, w = min(fh, lab.shape[0]), min(fw, lab.shape[1])
    t[:h, :w] = lab[:h, :w]
    return torch.from_numpy(t)


def make_batch(samples):
    feats = torch.cat([torch.from_numpy(b["feat"]) for b in samples], 0)
    labs = torch.stack([crop_to_feat(b["lab"], samples[0]["feat"]) for b in samples], 0)
    return feats, labs


from heads_tcm import build_tcm_head, make_conv_head


def make_head(hid, cap=0):
    """兼容旧调用：逐像素卷积头（实现已收敛到 heads_tcm.py）。"""
    return make_conv_head(hid, cap)


def build(tag):
    d = os.path.join(BASE, tag)
    cfg = json.load(open(os.path.join(d, "training_results.json"), encoding="utf-8"))["config"]
    ck = torch.load(os.path.join(d, "checkpoint_best.pth"), map_location="cpu", weights_only=False)
    if "model" in cfg:                      # baseline
        model_name = cfg["model"]
        if model_name == "segformer_b0":
            from transformers import SegformerConfig, SegformerForSemanticSegmentation
            c = SegformerConfig(num_channels=256, num_labels=N_CLS, depths=[2, 2, 2, 2],
                                hidden_sizes=[32, 64, 160, 256], decoder_hidden_size=64)
            net = SegformerForSemanticSegmentation(c)
        elif model_name == "segformer_slim":
            from transformers import SegformerConfig, SegformerForSemanticSegmentation
            c = SegformerConfig(num_channels=256, num_labels=N_CLS, depths=[1, 1, 1, 1],
                                hidden_sizes=[8, 16, 32, 64], decoder_hidden_size=16,
                                num_attention_heads=[1, 1, 2, 4])
            net = SegformerForSemanticSegmentation(c)
        elif model_name == "deeplabv3plus":
            import torchvision
            net = torchvision.models.segmentation.deeplabv3_resnet50(
                weights=None, weights_backbone=None, num_classes=N_CLS)
            net.backbone.conv1 = nn.Conv2d(256, 64, 7, stride=2, padding=3, bias=False)
        elif model_name in ("resaspp26", "maskattn25", "convnext25"):
            from heads_recent import build_recent
            net = build_recent(model_name)
        else:
            raise ValueError(model_name)
        net.load_state_dict(ck["net"])

        def forward(feats, hw):
            out = net(feats)
            if torch.is_tensor(out):
                lg = out
            elif isinstance(out, dict) and "out" in out:
                lg = out["out"]
            else:
                lg = out.logits
            return F.interpolate(lg, size=hw, mode="bilinear", align_corners=False) \
                if lg.shape[-2:] != hw else lg
    else:                                   # TC-SAM
        os.environ["TC_TAU"] = str(cfg.get("tau", 0.1))
        os.environ["TC_SIGMA"] = str(cfg.get("sigma", 0.35))
        from DoubleConstraints import TripleConstraintsModule
        tcm = TripleConstraintsModule(in_channels=256, num_classes=N_CLS,
                                      quartz_id=5, feldspar_id=7,
                                      alpha=cfg.get("alpha", 1.0), beta=cfg.get("beta", 1.0),
                                      gamma=cfg.get("gamma", 0.25), sample_pixels=512)
        head = build_tcm_head(cfg.get("head", "conv"), cfg.get("wide", 0),
                              cfg.get("cap", 0), cfg.get("head_dim", 192),
                              cfg.get("head_layers", 2))
        tcm.load_state_dict(ck["tcm"])
        head.load_state_dict(ck["head"])

        def forward(feats, hw):
            # 必须与训练一致：传入按训练集类别频次统计的先验向量
            return head(tcm(feats, mineral_prior=_PRIOR)[0])
        net = None
    for m in ([net] if net is not None else [tcm, head]):
        m.eval()
    return forward, cfg


def _dihedral(x, k, flip):
    if k:
        x = torch.rot90(x, k, (-2, -1))
    if flip:
        x = torch.flip(x, (-1,))
    return x


def _undo(x, k, flip):
    if flip:
        x = torch.flip(x, (-1,))
    if k:
        x = torch.rot90(x, (4 - k) % 4, (-2, -1))
    return x


@torch.no_grad()
def predict(forward, va, tta=False):
    preds, gts, slice_oas = [], [], []
    for i in range(0, len(va), BATCH):
        feats, labs = make_batch(va[i:i + BATCH])
        hw = labs.shape[-2:]
        if tta:
            acc = None
            for k in range(4):
                for fl in (False, True):
                    lg = forward(_dihedral(feats, k, fl), hw)
                    lg = _undo(lg, k, fl)
                    acc = lg if acc is None else acc + lg
            lg = acc / 8.0
        else:
            lg = forward(feats, hw)
        pred = lg[:, :, :hw[0], :hw[1]].argmax(1)
        m = labs >= 0
        # 逐切片统计，而不是逐 batch：8 张验证图应产生 8 个 OA 值。
        # 旧实现按 batch 求一个均值，2 个 batch 只有 2 个样本，
        # 与论文「per-section accuracy s.d.」的表述不符。
        for b in range(pred.shape[0]):
            mb = m[b]
            if bool(mb.any()):
                slice_oas.append(float((pred[b][mb] == labs[b][mb]).float().mean()))
        preds.append(pred[m].numpy())
        gts.append(labs[m].numpy())
    return np.concatenate(preds), np.concatenate(gts), slice_oas


def corpus_rare_ids():
    """稀有类按语料级累计份额 60/20/20 分层定义（class_distribution.json，53 张全语料）。

    不能用 45 张训练子集现算 <5% 阈值：class 7 在子集里会跨过 5%，
    导致 §3.1 说「10 个稀有类」而 §4.2 实际按 9 个算，口径不一致。
    """
    p = os.path.join(BASE, "class_distribution.json")
    if os.path.exists(p):
        d = json.load(open(p, encoding="utf-8"))
        tier = d["tier_60_20_20"]
        return set(int(k) for k, v in tier.items() if v == "rare" and int(k) < N_CLS)
    raise SystemExit("MISSING class_distribution.json -- run class distribution audit first")


def metrics(pred, gt, rare_ids):
    """固定 16 类分母的宏平均：预测与真值都缺席的类记 0。

    早期版本对 tp+fp+fn==0 的类直接 continue，会让「类别坍缩」的基线因为
    分母变小而被抬高 macro-F1（TC-SAM 分母 16，SegFormer 分母 12--14）。
    为公平对比，一律按 N_CLS 个类求平均；rare_recall 同样按全部 rare_ids 求平均。
    """
    oa = float((pred == gt).mean())
    f1s, ious, rare_rec = [], [], []
    for c in range(N_CLS):
        tp = int(((pred == c) & (gt == c)).sum())
        fp = int(((pred == c) & (gt != c)).sum())
        fn = int(((pred != c) & (gt == c)).sum())
        f1s.append(2 * tp / max(2 * tp + fp + fn, 1))
        ious.append(tp / max(tp + fp + fn, 1))
        if c in rare_ids:
            rare_rec.append(tp / max(tp + fn, 1))
    return {"pixel_oa": oa,
            "macro_f1": float(np.mean(f1s)),
            "miou": float(np.mean(ious)),
            "rare_recall": float(np.mean(rare_rec)) if rare_rec else 0.0,
            "n_classes_eval": N_CLS, "n_rare_eval": len(rare_ids),
            "n_pred_classes": int(len(np.unique(pred)))}


def main():
    global _PRIOR
    use_tta = "--tta" in sys.argv
    tags = [a for a in sys.argv[1:] if not a.startswith("--")]
    if not tags:
        tags = [d for d in sorted(os.listdir(BASE))
                if os.path.exists(os.path.join(BASE, d, "checkpoint_best.pth"))]
    tr, va = load_items()
    # 复现训练时的 256 维矿物先验（与训练脚本同为 45 张训练子集 float32 累加）
    cnt = np.zeros(256, dtype=np.float32)
    for it in tr:
        lv, cc = np.unique(it["lab"][it["lab"] >= 0], return_counts=True)
        for l, c in zip(lv, cc):
            if 0 <= l < 256:
                cnt[l] += c
    _PRIOR = torch.from_numpy((cnt / max(cnt.sum(), 1)).astype(np.float32)).reshape(1, 256, 1, 1)
    rare_ids = corpus_rare_ids()
    print("rare classes (60/20/20 corpus tier, %d classes): %s"
          % (len(rare_ids), sorted(rare_ids)))

    res = {}
    for tag in tags:
        try:
            forward, cfg = build(tag)
        except Exception as e:
            print("  SKIP %-24s %s: %s" % (tag, type(e).__name__, e))
            continue
        pred, gt, soa = predict(forward, va, tta=use_tta)
        m = metrics(pred, gt, rare_ids)
        m["slice_oa_std"] = float(np.std(soa))
        m["slice_oas"] = [round(x, 4) for x in soa]
        m["params"] = cfg.get("params_total", cfg.get("params"))
        m["tta"] = use_tta
        res[tag] = m
        print("  %-24s%s OA=%.4f mF1=%.4f mIoU=%.4f rareRec=%.4f sliceStd=%.4f"
              % (tag, "[TTA]" if use_tta else "     ", m["pixel_oa"], m["macro_f1"],
                 m["miou"], m["rare_recall"], m["slice_oa_std"]))

    out = "metrics_compare_tta.json" if use_tta else "metrics_compare.json"
    with open(os.path.join(BASE, out), "w", encoding="utf-8") as f:
        json.dump({"rare_ids": sorted(rare_ids), "metrics": res}, f, ensure_ascii=False, indent=1)
    print("saved -> Main/experiment_bestline/%s" % out)


if __name__ == "__main__":
    main()
