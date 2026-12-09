# TCB — Triple-Constraint, Class-Balanced Framework for Long-Tail Mineral Segmentation

Reference implementation of the **TCB module** described in the manuscript
*A Triple-Constraint, Class-Balanced Framework for Long-Tail Mineral Segmentation*
submitted to *Computers & Geosciences*.

TCB is a lightweight plug-in module inserted immediately after a **frozen**
foundation-segmenter encoder. It injects geological priors at three
complementary scales and keeps every backbone weight frozen:

- **Local–local (LL)**: sharpens grain boundaries and retains small grains.
- **Local–global (LG)**: couples mineral-proportion and mineral co-occurrence
  priors with Focal loss, reducing head-class bias.
- **Global–global (GG)**: aligns class-conditional token embeddings across
  slices by supervised contrastive learning, suppressing cross-slice feature
  drift of the same mineral.

The default decoder is a masked-attention class-query head (16 queries) fed by
the TCB-refined features. All macro metrics use a fixed 16-class denominator.

> **Code scope.** This repository contains the TCB module, the decoder heads,
> the constrained-training loop, the baseline re-implementations used in the
> comparison, and the evaluation script. It does **not** redistribute the
> thin-section images or derived label maps (see [Data](#data)).

---

## Repository layout

```
src/
  DoubleConstraints.py        TCB module: LL, LG and GG constraint losses
  heads_tcm.py                head factory (conv / maskattn / fuse)
  heads_recent.py             baseline decoders re-implemented for a fair comparison
  run_tcm_bestline.py         constrained training (produces checkpoints + results)
  run_baselines_bestline.py   re-trained baseline decoders under the same protocol
  eval_bestline.py            multi-metric evaluation from saved checkpoints
  build_dataset_v2.py         section splitting and dataset assembly helper
```

All paths are configurable through environment variables; no absolute paths
are hard-coded.

---

## Environment

Tested with Python 3.10+, PyTorch 2.x (CPU or CUDA), NumPy, Pillow.

```bash
pip install torch numpy pillow
```

The frozen backbone is the ViT-B encoder of
[Segment Anything (SAM)](https://github.com/facebookresearch/segment-anything).
Download a ViT-B checkpoint following the official instructions; TCB itself
does not modify or fine-tune it.

---

## Configuration

| Variable | Meaning | Default |
|---|---|---|
| `TCB_ROOT` | repository root, used to resolve data/results | repository root |
| `TCB_CACHE` | directory of cached frozen features and soft labels | `$TCB_ROOT/data/soft_cache` |
| `TCB_RESULTS` | output directory for checkpoints and metrics | `$TCB_ROOT/results` |
| `TCB_TEST_LABEL` | path to the held-out test-section label map | `$TCB_ROOT/data/testdata/labels/test_section.png` |

Constraint and training hyper-parameters are set through `BL_*` environment
variables in `run_tcm_bestline.py` (e.g. `BL_ALPHA`, `BL_BETA`, `BL_GAMMA`,
`BL_HEAD`, `BL_SOFTCE`, `BL_CB`, `BL_LR`, `BL_EPOCHS`, `BL_SEED`). The exact
values used for the headline result and for the ablations are listed in
Section 4.1 of the manuscript.

---

## Running

Prepare the cached frozen features and soft labels first (see `build_dataset_v2.py`
and the data section below), then:

```bash
# Train the proposed TCB head (headline recipe)
BL_HEAD=maskattn BL_ALPHA=0.05 BL_BETA=0.05 BL_GAMMA=0.05 \
BL_SOFTCE=0.5 BL_CB=0.5 BL_LR=1e-3 BL_EPOCHS=60 BL_SEED=0 \
python src/run_tcm_bestline.py

# Re-train a baseline decoder under the same protocol
python src/run_baselines_bestline.py

# Evaluate saved checkpoints
python src/eval_bestline.py <run_tag_1> <run_tag_2>
```

`eval_bestline.py` reports pixel accuracy, macro-F1, mIoU, rare-class recall
and per-section accuracy standard deviation.

---

## Data

The training and evaluation resources are assembled from two public corpora:

1. **Nanjing University photomicrograph dataset for petrology teaching** —
   thin-section images with LabelMe polygon annotations. 54 annotated sections
   were converted to 16-class pixel label maps (45 train / 8 validation /
   1 held-out test).
2. **Science Data Bank micro-image dataset of typical rock-forming minerals and
   oolitic thin sections** — a curated subset used as an open mineral pool and
   for the grain-level classifier.

See Section 3.1 and Table 1 of the manuscript for dataset references, class
definitions and split protocol. Owing to licensing and redistribution terms,
the images and derived label maps are **not** included here; they are available
from the corresponding author upon reasonable request. Place the cached
features and labels under `$TCB_CACHE` and the held-out test label under
`$TCB_TEST_LABEL` before running the scripts.

Two additional public corpora were archived and assessed but deliberately
excluded from supervised training; see Section 3.1 for the reasoning.

---

## Citation

If you use this code, please cite the corresponding manuscript:

> Gao R., Jiang P., Xu G., Wang B., Bian H., Cui X., Mu F.
> *A Triple-Constraint, Class-Balanced Framework for Long-Tail Mineral
> Segmentation.* Computers & Geosciences (submitted).

---

## License

Released for academic, non-commercial use. The underlying datasets retain their
own licenses; refer to their original sources.
