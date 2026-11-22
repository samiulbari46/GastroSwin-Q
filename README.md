# Swin-T (tiny) + VSA + OPE with INT8 Quantization-Aware Training for GI Endoscopy Classification

Code for classifying 19 gastrointestinal (GI) findings and anatomical landmarks in the
[GastroVision](https://github.com/DebeshJha/GastroVision) dataset with a Swin Transformer (Swin-T) extended with

* **VSA** – Varied-Size Window Attention (Zhang et al., ECCV 2022) replacing every Swin window attention,
* **OPE** – Overlapped Patch Embedding at the patch-merging transitions (3×3 kernel, stride 2), and
* **INT8 QAT** – quantization-aware training and conversion to an INT8 deployment model.

The models are evaluated with stratified 5-fold cross-validation on GastroVision, externally tested on
[Kvasir v1](https://datasets.simula.no/kvasir/), and explained with Grad-CAM.

## Repository structure

```
notebooks/
├── Swin_T.ipynb                                          # Swin-T reference (single 80:20 split, early stopping)
├── Swin_T_VSA_5fold_CV.ipynb                             # Ablation: Swin-T + VSA
├── Swin_T_OPE_5fold_CV.ipynb                             # Ablation: Swin-T + OPE
├── Swin_T_VSA_OPE_5fold_CV.ipynb                         # Swin-T + VSA + OPE (FP32)
├── Swin_T_VSA_OPE_QAT_INT8_5fold_CV.ipynb                # INT8 QAT of the FP32 model above
├── Swin_T_VSA_OPE_QAT_INT8_Kvasir_external_test.ipynb    # External test on Kvasir v1 (6 shared classes)
├── Swin_T_VSA_OPE_vs_QAT_INT8_GradCAM.ipynb              # Grad-CAM figure: FP32 vs INT8 QAT
└── Swin_T_VSA_OPE_vs_QAT_INT8_GradCAM_similarity_19class.ipynb  # Grad-CAM similarity (PSNR, SSIM, RMSE)
requirements.txt
```

## Order of execution

Some notebooks use the checkpoints and predictions saved by earlier ones:

| Step | Notebook | Needs |
|---|---|---|
| 1 | `Swin_T_VSA_5fold_CV`, `Swin_T_OPE_5fold_CV`, `Swin_T_VSA_OPE_5fold_CV` (and `Swin_T`) | dataset only |
| 2 | `Swin_T_VSA_OPE_QAT_INT8_5fold_CV` | FP32 fold checkpoints from `Swin_T_VSA_OPE_5fold_CV` |
| 3 | `Swin_T_VSA_OPE_QAT_INT8_Kvasir_external_test` | INT8 checkpoints from step 2 + Kvasir v1 |
| 3 | `Swin_T_VSA_OPE_vs_QAT_INT8_GradCAM`, `..._GradCAM_similarity_19class` | FP32 (step 1) and QAT (step 2) checkpoints |

## Method summary

* **Cross-validation:** stratified 5-fold (80:20 per fold, `random_state = 42`); every image is tested exactly once.
* **Validation:** a stratified 10 % subset of each fold's training portion, used for monitoring, the Optuna
  objective and temperature scaling (no early stopping in the 5-fold notebooks).
* **Pre-processing (all images):** resize 224×224 → bilateral filter → unsharp masking → histogram equalisation (Y channel).
* **Augmentation (training data only, after the split):** minority classes topped up to 1,174 images per class.
* **Hyper-parameters:** Optuna (TPE sampler, median pruner, 15 trials × 8 epochs) on fold 1's training/validation
  data; the best set is reused for all folds. Training: AdamW, 50 epochs, linear warm-up + cosine decay, FP32.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121   # pick your CUDA version
pip install -r requirements.txt
```

A CUDA GPU is strongly recommended (one fold of the 5-fold notebooks takes about 1 hour on a single GPU).

## Data

The datasets are **not** included in this repository. Download them from their official sources and follow
their licence and citation terms:

* GastroVision: https://github.com/DebeshJha/GastroVision
* Kvasir v1: https://datasets.simula.no/kvasir/

Expected layout (one sub-folder per class):

```
<DATA_ROOT>/Gastrovision/<class name>/*.jpg
<DATA_ROOT>/kvasir-dataset/kvasir-dataset/<class name>/*.jpg
```

Edit the paths in the **Configuration** cell (section 1) of each notebook (`NAS_ROOT`, `DATA_ROOT`, `RESULTS_DIR`, …)
to point to your local copies.

## Trained models

Model checkpoints are not stored in the repository (each FP32 checkpoint is about 110 MB). They are available
from the [Releases](../../releases) page. <!-- update once uploaded -->

## Citation

If you use this code, please cite:

```bibtex
@article{TODO,
  title   = {TODO},
  author  = {TODO},
  journal = {TODO},
  year    = {2026}
}
```

## Licence

See [LICENSE](LICENSE).
