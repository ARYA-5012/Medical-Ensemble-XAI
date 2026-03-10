# %% [markdown]
# # 🔬 Medical Ensemble XAI — CheXpert Training Notebook
#
# **Uncertainty-Aware Ensemble Learning with Cross-Model Explainability
# Consensus for Medical Image Diagnosis**
#
# **Dataset**: CheXpert-v1.0-small (Stanford ML Group)
# - 224K chest radiographs, 65K patients
# - 14 observations with **uncertainty labels** (-1)
# - 5 competition-task pathologies (our classification targets)
#
# **Models**: EfficientNetV2-M + DenseNet-121 with MC Dropout
#
# **Run on Kaggle with GPU (P100/T4)**

# %% [markdown]
# ## 1. Setup & Installation

# Install dependencies and clone project from GitHub
# !pip install pytorch-lightning torchmetrics pytorch-grad-cam albumentations captum shap -q
# !git clone https://github.com/ARYA-5012/Medical-Ensemble-XAI.git /kaggle/working/xai-project
# !pip install -e /kaggle/working/xai-project/ -q

# %%
import os
import sys
import subprocess
import numpy as np
import torch
import pytorch_lightning as pl
from pathlib import Path

# ── Auto-setup: clone repo & install if src isn't importable ──
PROJECT_DIR = "/kaggle/working/xai-project"

try:
    import src
    print("✅ src package already installed")
except ImportError:
    print("⚠️ src not found. Setting up project...")

    # Step 1: Install ML dependencies
    subprocess.check_call([
        sys.executable, "-m", "pip", "install", "-q",
        "pytorch-lightning", "torchmetrics", "pytorch-grad-cam",
        "albumentations", "captum", "shap", "pydicom",
    ])

    # Step 2: Clone the repo (skip if already cloned)
    if not Path(PROJECT_DIR).exists():
        subprocess.check_call([
            "git", "clone",
            "https://github.com/ARYA-5012/Medical-Ensemble-XAI.git",
            PROJECT_DIR,
        ])
        print(f"✅ Cloned repo to {PROJECT_DIR}")
    else:
        print(f"✅ Repo already exists at {PROJECT_DIR}")

    # Step 3: Install as editable package (registers 'src' properly)
    subprocess.check_call([
        sys.executable, "-m", "pip", "install", "-e", PROJECT_DIR, "-q",
    ])
    print("✅ Installed src package")

# Ensure project is on path as fallback
sys.path.insert(0, PROJECT_DIR)

print(f"PyTorch:    {torch.__version__}")
print(f"Lightning:  {pl.__version__}")
print(f"GPU:        {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"Device:     {torch.cuda.get_device_name(0)}")
    print(f"Memory:     {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

# %% [markdown]
# ## 2. Configuration
#
# ### ⚠️ UPDATE PATHS BELOW
# Point `CHEXPERT_ROOT` to where you added the CheXpert dataset on Kaggle.
# Common Kaggle paths:
# - `/kaggle/input/chexpert/`
# - `/kaggle/input/chexpert-small/`
# - `/kaggle/input/chexpert-v10-small/`
#
# After adding CheXpert as a data source, check the exact path with:
# ```
# !ls /kaggle/input/
# ```

# %%
# ════════════════════════════════════════════════════════════════
# 🔧 UPDATE THIS PATH TO YOUR KAGGLE CHEXPERT DATASET LOCATION
# ════════════════════════════════════════════════════════════════
CHEXPERT_ROOT = "/kaggle/input/chexpert/CheXpert-v1.0-small"

# Verify the dataset exists
assert Path(CHEXPERT_ROOT).exists(), (
    f"CheXpert not found at {CHEXPERT_ROOT}. "
    f"Check /kaggle/input/ for the correct path."
)
print(f"CheXpert root: {CHEXPERT_ROOT}")
print(f"Contents: {os.listdir(CHEXPERT_ROOT)}")

# %%
# ── Full Configuration ───────────────────────────────────────────
LABEL_COLS = [
    "Atelectasis",
    "Cardiomegaly",
    "Consolidation",
    "Edema",
    "Pleural Effusion",
]

CONFIG = {
    "data": {
        "train_csv": f"{CHEXPERT_ROOT}/train.csv",
        "valid_csv": f"{CHEXPERT_ROOT}/valid.csv",
        "image_dir": CHEXPERT_ROOT,
        "label_cols": LABEL_COLS,
        "image_col": "Path",
        "num_classes": 5,
        "uncertainty_policy": "ones",     # U-Ones (treats -1 as positive)
        "frontal_only": True,             # Filter out lateral views
        "num_workers": 2,                 # Kaggle has limited CPU
    },
    "preprocessing": {
        "image_size": 320,                # Reduced from 384 for Kaggle memory
        "apply_clahe": True,
    },
    "model": {
        "efficientnet": {"dropout_rate": 0.3, "freeze_backbone_epochs": 3},
        "densenet": {"dropout_rate": 0.3, "freeze_backbone_epochs": 3},
    },
    "training": {
        "batch_size": 16,                 # Adjust if OOM (try 8)
        "max_epochs": 15,                 # Kaggle GPU time limit ≈ 12 hrs
        "learning_rate": 1e-4,
        "weight_decay": 1e-5,
        "scheduler": "cosine_warm_restarts",
        "scheduler_params": {"T_0": 5, "T_mult": 2, "eta_min": 1e-7},
        "early_stopping": {"monitor": "val_auc", "patience": 5, "mode": "max"},
        "gradient_clip_val": 1.0,
        "precision": 16,                  # Mixed-precision (saves memory)
        "accumulate_grad_batches": 2,     # Effective batch = 32
    },
    "uncertainty": {
        "mc_forward_passes": 30,          # Reduced for Kaggle runtime
    },
    "gsas": {
        "binarize_threshold": 0.5,
        "high_trust": 0.7,
        "medium_trust": 0.4,
        "smoothing_sigma": 1.0,
    },
}

# %% [markdown]
# ## 3. Load Data
#
# CheXpert structure on Kaggle:
# ```
# /kaggle/input/chexpert/CheXpert-v1.0-small/
# ├── train.csv          (223K rows)
# ├── valid.csv          (234 rows, hand-labeled ground truth)
# ├── train/patient00001/study1/view1_frontal.jpg
# └── valid/patient64541/study1/view1_frontal.jpg
# ```
#
# **Key**: CheXpert CSV `Path` column contains paths like
# `CheXpert-v1.0-small/train/patient00001/...` — we strip the
# prefix since our `image_dir` already points there.

# %%
from src.data.dataset import get_chexpert_dataloaders

# Detect path prefix to strip
import pandas as pd
sample_path = pd.read_csv(CONFIG["data"]["train_csv"], nrows=1)["Path"].iloc[0]
print(f"Sample path in CSV: {sample_path}")

# Determine prefix to strip
# CheXpert CSVs have paths like "CheXpert-v1.0-small/train/patient..."
# If image_dir already points to CheXpert-v1.0-small, strip the prefix
if sample_path.startswith("CheXpert-v1.0-small/"):
    path_prefix_strip = "CheXpert-v1.0-small/"
    print(f"Stripping prefix: '{path_prefix_strip}'")
else:
    path_prefix_strip = None
    print("No prefix stripping needed")

train_loader, val_loader, test_loader = get_chexpert_dataloaders(
    train_csv=CONFIG["data"]["train_csv"],
    valid_csv=CONFIG["data"]["valid_csv"],
    image_dir=CONFIG["data"]["image_dir"],
    label_cols=CONFIG["data"]["label_cols"],
    image_col=CONFIG["data"]["image_col"],
    batch_size=CONFIG["training"]["batch_size"],
    image_size=CONFIG["preprocessing"]["image_size"],
    use_clahe=CONFIG["preprocessing"]["apply_clahe"],
    uncertainty_policy=CONFIG["data"]["uncertainty_policy"],
    frontal_only=CONFIG["data"]["frontal_only"],
    train_val_split=0.9,
    num_workers=CONFIG["data"]["num_workers"],
    path_prefix_strip=path_prefix_strip,
)

print(f"\n{'='*50}")
print(f"Train batches:  {len(train_loader)} ({len(train_loader.dataset)} images)")
print(f"Val batches:    {len(val_loader)} ({len(val_loader.dataset)} images)")
print(f"Test batches:   {len(test_loader)} ({len(test_loader.dataset)} images)")
print(f"{'='*50}")

# Verify a batch
batch = next(iter(train_loader))
print(f"\nBatch shapes:")
print(f"  Images: {batch['image'].shape}")
print(f"  Labels: {batch['labels'].shape}")
print(f"  Label distribution: {batch['labels'].mean(dim=0).numpy()}")

# %% [markdown]
# ## 4. Train EfficientNetV2-M

# %%
from src.train import MedicalImageClassifier

efficientnet_module = MedicalImageClassifier(
    model_name="efficientnet",
    num_classes=CONFIG["data"]["num_classes"],
    learning_rate=CONFIG["training"]["learning_rate"],
    weight_decay=CONFIG["training"]["weight_decay"],
    dropout_rate=CONFIG["model"]["efficientnet"]["dropout_rate"],
    freeze_backbone_epochs=CONFIG["model"]["efficientnet"]["freeze_backbone_epochs"],
    scheduler=CONFIG["training"]["scheduler"],
    scheduler_params=CONFIG["training"]["scheduler_params"],
)

trainer_eff = pl.Trainer(
    max_epochs=CONFIG["training"]["max_epochs"],
    accelerator="gpu",
    devices=1,
    precision=CONFIG["training"]["precision"],
    accumulate_grad_batches=CONFIG["training"]["accumulate_grad_batches"],
    gradient_clip_val=CONFIG["training"]["gradient_clip_val"],
    callbacks=[
        pl.callbacks.ModelCheckpoint(
            dirpath="/kaggle/working/checkpoints/efficientnet",
            filename="efficientnet-{epoch:02d}-{val_auc:.4f}",
            monitor="val_auc", mode="max", save_top_k=2,
        ),
        pl.callbacks.EarlyStopping(
            monitor="val_auc", patience=5, mode="max",
        ),
        pl.callbacks.LearningRateMonitor(logging_interval="epoch"),
    ],
    log_every_n_steps=50,
)

print("=" * 60)
print("  TRAINING: EfficientNetV2-M with MC Dropout")
print("=" * 60)
trainer_eff.fit(efficientnet_module, train_loader, val_loader)

# %% [markdown]
# ## 5. Train DenseNet-121

# %%
densenet_module = MedicalImageClassifier(
    model_name="densenet",
    num_classes=CONFIG["data"]["num_classes"],
    learning_rate=CONFIG["training"]["learning_rate"],
    weight_decay=CONFIG["training"]["weight_decay"],
    dropout_rate=CONFIG["model"]["densenet"]["dropout_rate"],
    freeze_backbone_epochs=CONFIG["model"]["densenet"]["freeze_backbone_epochs"],
    scheduler=CONFIG["training"]["scheduler"],
    scheduler_params=CONFIG["training"]["scheduler_params"],
)

trainer_dense = pl.Trainer(
    max_epochs=CONFIG["training"]["max_epochs"],
    accelerator="gpu",
    devices=1,
    precision=CONFIG["training"]["precision"],
    accumulate_grad_batches=CONFIG["training"]["accumulate_grad_batches"],
    gradient_clip_val=CONFIG["training"]["gradient_clip_val"],
    callbacks=[
        pl.callbacks.ModelCheckpoint(
            dirpath="/kaggle/working/checkpoints/densenet",
            filename="densenet-{epoch:02d}-{val_auc:.4f}",
            monitor="val_auc", mode="max", save_top_k=2,
        ),
        pl.callbacks.EarlyStopping(
            monitor="val_auc", patience=5, mode="max",
        ),
        pl.callbacks.LearningRateMonitor(logging_interval="epoch"),
    ],
    log_every_n_steps=50,
)

print("=" * 60)
print("  TRAINING: DenseNet-121 with MC Dropout")
print("=" * 60)
trainer_dense.fit(densenet_module, train_loader, val_loader)

# %% [markdown]
# ## 6. MC Dropout Uncertainty + Ensemble
#
# Run T=30 stochastic forward passes per model, then fuse with
# uncertainty-weighted averaging.

# %%
from src.uncertainty.mc_dropout import mc_predict
from src.models.ensemble import UncertaintyWeightedEnsemble

# Use trained models
model1 = efficientnet_module.model
model2 = densenet_module.model
model1.eval()
model2.eval()

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model1.to(device)
model2.to(device)

ensemble = UncertaintyWeightedEnsemble(
    num_classes=CONFIG["data"]["num_classes"],
    class_names=CONFIG["data"]["label_cols"],
)

T = CONFIG["uncertainty"]["mc_forward_passes"]

# Demo on a few samples
print(f"\nMC Dropout inference (T={T} passes per model)\n")
sample_batch = next(iter(test_loader))
images = sample_batch["image"][:6]

for i in range(min(6, len(images))):
    img = images[i:i+1].to(device)
    unc1 = mc_predict(model1, img, T=T)
    unc2 = mc_predict(model2, img, T=T)
    pred = ensemble.fuse(
        unc1.mean_probs, unc2.mean_probs,
        unc1.predictive_entropy, unc2.predictive_entropy,
    )
    print(f"Sample {i+1}: {pred.predicted_class_name:20s} | "
          f"conf={pred.confidence:.3f} | "
          f"unc={pred.uncertainty_level:6s} ({pred.ensemble_uncertainty:.3f}) | "
          f"w1={pred.model1_weight:.2f} w2={pred.model2_weight:.2f}")

# %% [markdown]
# ## 7. Grad-CAM + GSAS Analysis
#
# Generate Grad-CAM heatmaps for both models on the same image,
# then compute the **GSAS trust score** — our novel metric.

# %%
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from src.xai.gradcam import generate_gradcam, overlay_gradcam
from src.xai.gsas import compute_gsas

fig, axes = plt.subplots(4, 4, figsize=(20, 20))

for i in range(min(4, len(images))):
    img = images[i:i+1].to(device)

    # Grad-CAM
    heatmap1 = generate_gradcam(model1, img, model1.get_target_layer())
    heatmap2 = generate_gradcam(model2, img, model2.get_target_layer())

    # Uncertainty
    unc1 = mc_predict(model1, img, T=T)
    unc2 = mc_predict(model2, img, T=T)

    # GSAS
    gsas_result = compute_gsas(
        heatmap1, heatmap2,
        confidence1=float(np.max(unc1.mean_probs)),
        confidence2=float(np.max(unc2.mean_probs)),
        uncertainty1=unc1.predictive_entropy,
        uncertainty2=unc2.predictive_entropy,
    )

    # Denormalize for display
    mean = np.array([0.485, 0.456, 0.406])
    std = np.array([0.229, 0.224, 0.225])
    display_img = images[i].permute(1, 2, 0).numpy()
    display_img = np.clip((display_img * std + mean) * 255, 0, 255).astype(np.uint8)

    overlay1 = overlay_gradcam(display_img, heatmap1)
    overlay2 = overlay_gradcam(display_img, heatmap2)

    axes[i, 0].imshow(display_img)
    axes[i, 0].set_title("Original X-Ray", fontsize=11)
    axes[i, 0].axis("off")

    axes[i, 1].imshow(overlay1)
    axes[i, 1].set_title("EfficientNetV2 Grad-CAM", fontsize=11)
    axes[i, 1].axis("off")

    axes[i, 2].imshow(overlay2)
    axes[i, 2].set_title("DenseNet-121 Grad-CAM", fontsize=11)
    axes[i, 2].axis("off")

    # GSAS info panel
    trust_color = {"high": "#2ecc71", "medium": "#f39c12", "low": "#e74c3c"}
    color = trust_color.get(gsas_result.trust_level, "#95a5a6")
    axes[i, 3].text(0.5, 0.5,
        f"GSAS Score: {gsas_result.gsas_score:.3f}\n\n"
        f"Trust: {gsas_result.trust_level.upper()}\n"
        f"Raw IoU: {gsas_result.raw_iou:.3f}\n\n"
        f"M1 Coverage: {gsas_result.heatmap1_coverage:.1%}\n"
        f"M2 Coverage: {gsas_result.heatmap2_coverage:.1%}\n\n"
        f"Uncertainty:\n"
        f"  M1: {unc1.predictive_entropy:.3f}\n"
        f"  M2: {unc2.predictive_entropy:.3f}",
        transform=axes[i, 3].transAxes,
        ha="center", va="center", fontsize=12, family="monospace",
        bbox=dict(boxstyle="round,pad=0.5", facecolor=color, alpha=0.3),
    )
    axes[i, 3].axis("off")
    axes[i, 3].set_title("GSAS Trust Score", fontsize=11)

plt.suptitle("Cross-Model XAI Consensus Analysis (CheXpert)", fontsize=16, y=1.01)
plt.tight_layout()
plt.savefig("/kaggle/working/gsas_analysis.png", dpi=150, bbox_inches="tight")
plt.show()
print("Saved: /kaggle/working/gsas_analysis.png")

# %% [markdown]
# ## 8. Full Evaluation on CheXpert Test Set

# %%
from src.evaluation.metrics import EnsembleEvaluator

evaluator = EnsembleEvaluator(class_names=CONFIG["data"]["label_cols"], threshold=0.5)

all_y_true, all_y_pred, all_uncertainties = [], [], []

print(f"Evaluating on CheXpert test set ({len(test_loader.dataset)} images)...\n")
for batch_idx, batch in enumerate(test_loader):
    batch_images = batch["image"].to(device)
    batch_labels = batch["labels"].numpy()

    for i in range(len(batch_images)):
        img = batch_images[i:i+1]
        unc1 = mc_predict(model1, img, T=T)
        unc2 = mc_predict(model2, img, T=T)
        pred = ensemble.fuse(
            unc1.mean_probs, unc2.mean_probs,
            unc1.predictive_entropy, unc2.predictive_entropy,
        )
        all_y_true.append(batch_labels[i])
        all_y_pred.append(pred.fused_probabilities)
        all_uncertainties.append(pred.ensemble_uncertainty)

    if (batch_idx + 1) % 5 == 0:
        print(f"  Processed batch {batch_idx + 1}/{len(test_loader)}")

all_y_true = np.array(all_y_true)
all_y_pred = np.array(all_y_pred)
all_uncertainties = np.array(all_uncertainties)

metrics = evaluator.evaluate(all_y_true, all_y_pred, uncertainties=all_uncertainties)

print(f"\n{'='*60}")
print("  CheXpert EVALUATION RESULTS")
print(f"{'='*60}")
for key, value in sorted(metrics.items()):
    if isinstance(value, dict):
        print(f"\n  {key}:")
        for k, v in value.items():
            print(f"    {k}: {v:.4f}" if isinstance(v, float) else f"    {k}: {v}")
    elif isinstance(value, float):
        print(f"  {key}: {value:.4f}")
    else:
        print(f"  {key}: {value}")

# %% [markdown]
# ## 9. Save Everything

# %%
# List saved checkpoints
print("\n📦 Saved Checkpoints:")
for p in sorted(Path("/kaggle/working/checkpoints").rglob("*.ckpt")):
    size_mb = p.stat().st_size / 1e6
    print(f"  {p.relative_to('/kaggle/working')} ({size_mb:.1f} MB)")

print(f"\n📊 Saved Artifacts:")
print(f"  /kaggle/working/gsas_analysis.png")

print(f"\n" + "="*60)
print("✅ TRAINING COMPLETE!")
print("="*60)
print("""
Next steps:
1. Download checkpoint files from /kaggle/working/checkpoints/
2. Place them in your local project's checkpoints/ directory
3. Run the API:
   set MODEL1_CHECKPOINT=checkpoints/efficientnet/best.ckpt
   set MODEL2_CHECKPOINT=checkpoints/densenet/best.ckpt
   uvicorn src.api.main:app --port 8000
""")
