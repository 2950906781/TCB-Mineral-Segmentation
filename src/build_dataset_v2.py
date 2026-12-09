# -*- coding: utf-8 -*-
"""
build_dataset_v2.py -- 把 TC-SAM 的训练数据整理成"扩一倍"的规范数据集。

用户要求（2026-11-06）：不要用 8x 在线随机增强"扩太多"，改用整理好的数据集，
整体只扩一倍。本脚本把 45 张训练薄片 + 各自一份固定镜像副本 = 90 个样本落盘，
验证集 8 张原样不动，切分与既有协议（seed42, 45train/8val）逐位一致。

产出:
  Main/experiment_bestline/dataset_v2/
    train/000_orig.npz ... 044_orig.npz      原始 45
    train/000_mirror.npz ... 044_mirror.npz 水平镜像 45  (feat/hard/soft 同步变换)
    val/000.npz ... 007.npz                 验证 8（不做任何增强）
    manifest.json                            每个样本的出处、变换、类别直方图，
                                             以及外部数据集清单与兼容性判定

配套训练: BL_DATA=dataset_v2 BL_AUG=0 （增强已落盘，训练时不再随机变换，
否则倍率会失控）。不改动任何原始缓存。
"""
import os
import json
import glob
import numpy as np

_ROOT = os.environ.get("TCB_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ROOT = _ROOT
SRC = os.path.join(ROOT, "Main", "experiment_v3_outputs", "soft_cache")
OUT = os.path.join(ROOT, "Main", "experiment_bestline", "dataset_v2")
N_VAL = 8
KEYS = ("feat", "hard", "soft")


def transform(z, mirror):
    """与原在线增强 apply_dihedral(..., k=0, flip=mirror) 完全等价的 numpy 版。"""
    feat = z["feat"].astype(np.float32)   # [1,256,64,64]
    hard = z["hard"].astype(np.int64)     # [64,64]
    soft = z["soft"].astype(np.float32)   # [64,64,16]
    if mirror:
        feat = np.ascontiguousarray(np.flip(feat, axis=-1))       # W
        hard = np.ascontiguousarray(np.flip(hard, axis=-1))       # W
        soft = np.ascontiguousarray(np.flip(soft, axis=1))        # W (soft 空间维 0,1)
    return {"feat": feat, "hard": hard, "soft": soft}


def cls_hist(hard):
    v = hard[hard >= 0]
    u, c = np.unique(v, return_counts=True)
    return {int(a): int(b) for a, b in zip(u, c)}


def main():
    for sub in ("train", "val"):
        d = os.path.join(OUT, sub)
        os.makedirs(d, exist_ok=True)
        # 重生成必须清空，否则旧命名文件会残留并混进训练
        for old in glob.glob(os.path.join(d, "*.npz")):
            os.remove(old)
    names = sorted(glob.glob(os.path.join(SRC, "tr_*.npz")),
                   key=lambda p: int(os.path.basename(p).split("_")[1].split(".")[0]))
    items = []
    for p in names:
        z = np.load(p)
        if (z["hard"] >= 0).sum() == 0:
            continue
        items.append((os.path.basename(p), z))
    # 与 run_tcm_bestline.py / 原协议一致的 seed42 切分
    rng = np.random.RandomState(42)
    idx = rng.permutation(len(items))
    val_idx = set(idx[:N_VAL].tolist())
    tr = [it for i, it in enumerate(items) if i not in val_idx]
    va = [it for i, it in enumerate(items) if i in val_idx]
    assert len(tr) == 45 and len(va) == N_VAL, (len(tr), len(va))

    manifest = {
        "protocol": "seed42 permutation, first 8 = validation, remaining 45 = train "
                    "(bit-identical to run_tcm_bestline.py)",
        "augmentation_policy": "2x total: 45 originals + 45 fixed horizontal mirrors; "
                               "NO other geometric augmentation at train time",
        "source_cache": "Main/experiment_v3_outputs/soft_cache (NJU 53 thin sections, "
                        "SAM ViT-B frozen 64x64x256 features, 16 mineral classes)",
        "n_train": 2 * len(tr), "n_val": len(va), "n_classes": 16,
        "external_datasets": [],
        "train": [], "val": [],
    }

    for i, (name, z) in enumerate(tr):
        for tag, mirror in (("0_orig", False), ("1_mirror", True)):
            d = transform(z, mirror)
            fn = "%03d_%s.npz" % (i, tag)
            np.savez_compressed(os.path.join(OUT, "train", fn), **d)
            manifest["train"].append({
                "file": "train/" + fn, "source": name,
                "transform": "identity" if not mirror else "horizontal flip (feat/hard/soft synced)",
                "n_valid_tokens": int((d["hard"] >= 0).sum()),
                "class_hist": cls_hist(d["hard"]),
            })
        if i == 0:
            print("train sample %s -> 000_0_orig/000_1_mirror" % name)

    for i, (name, z) in enumerate(va):
        d = transform(z, False)
        fn = "%03d.npz" % i
        np.savez_compressed(os.path.join(OUT, "val", fn), **d)
        manifest["val"].append({
            "file": "val/" + fn, "source": name, "transform": "identity",
            "n_valid_tokens": int((d["hard"] >= 0).sum()),
            "class_hist": cls_hist(d["hard"]),
        })

    # 外部数据集：已下载到 data/external/，但标签体系与 16 类像素级 GT 不兼容，
    # 因此不并入监督训练（详见 README_external.md 的兼容性判定）。
    ext_dir = os.path.join(ROOT, "data", "external")
    if os.path.isdir(ext_dir):
        for f in sorted(os.listdir(ext_dir)):
            manifest["external_datasets"].append({
                "file": "data/external/" + f,
                "bytes": os.path.getsize(os.path.join(ext_dir, f)),
                "used_for_supervised_training": False,
                "reason": "class taxonomy / imaging modality differs from the 16-class "
                          "NJU pixel-level ground truth; reserved for external "
                          "generalisation testing or pseudo-label domain adaptation",
            })

    with open(os.path.join(OUT, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=1)
    print("done: train=%d (2x of 45) val=%d -> %s" %
          (manifest["n_train"], manifest["n_val"], OUT))
    print("external assets:", len(manifest["external_datasets"]))


if __name__ == "__main__":
    main()
