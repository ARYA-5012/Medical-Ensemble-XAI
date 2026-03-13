# 🔬 Uncertainty-Aware Ensemble XAI for Medical Imaging

> **Uncertainty-Aware Ensemble Learning with Cross-Model Explainability Consensus for Medical Image Diagnosis**

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.1+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

---

## 🧠 Overview

This project introduces a **research-grade** medical image classification system that combines:

1. **Dual-Model Ensemble** — EfficientNetV2-M + DenseNet-121, both fine-tuned on chest X-rays
2. **Monte Carlo Dropout Uncertainty** — 50 stochastic forward passes per model to quantify prediction confidence
3. **Uncertainty-Weighted Fusion** — dynamically weights models based on who is more certain
4. **Grad-CAM Spatial Agreement Score (GSAS)** — a *novel metric* measuring whether models agree not just on *what* they predict, but on *why*

### 🏆 Novel Contribution: GSAS

Most ensemble systems only check if models agree on the **prediction**. We additionally check if they agree on the **reasoning** — measured via spatial overlap of Grad-CAM attention maps.

```
GSAS = IoU(GradCAM_Model1, GradCAM_Model2) × confidence × (1 − uncertainty)

  GSAS > 0.7  → ✅ High Trust   — models agree on what AND where
  GSAS 0.4–0.7 → ⚠️ Medium Trust — flag for radiologist review
  GSAS < 0.4  → ❌ Low Trust    — models disagree in reasoning → reject
```

---

## 🏗️ Architecture

```
Input Image
    │
    ├──► EfficientNetV2-M (MC Dropout) ──► Probs + Uncertainty
    │                                              │
    ├──► DenseNet-121     (MC Dropout) ──► Probs + Uncertainty
    │                                              │
    └──► Uncertainty-Weighted Ensemble Fusion ─────┘
                    │
                    ├──► Grad-CAM (both models)
                    ├──► GSAS Trust Score
                    └──► Final: Diagnosis + Confidence + Trust Level
```

---

## ⚡ Quick Start

### 1. Installation

```bash
git clone https://github.com/your-org/medical-ensemble-xai.git
cd medical-ensemble-xai
pip install -r requirements.txt
pip install -e .
```

### 2. Prepare Data

Download [CheXpert](https://stanfordmlgroup.github.io/competitions/chexpert/) and place it in `data/raw/`. Then update `configs/default.yaml` with your paths.

### 3. Train Models

```bash
# Train EfficientNetV2-M
python -m src.train --model efficientnet --config configs/default.yaml

# Train DenseNet-121
python -m src.train --model densenet --config configs/default.yaml
```

### 4. Run Inference API

```bash
uvicorn src.api.main:app --host 0.0.0.0 --port 8000
```

### 5. Get Prediction

```bash
curl -X POST "http://localhost:8000/predict" \
  -F "file=@chest_xray.png"
```

Response:
```json
{
  "diagnosis": "Cardiomegaly",
  "confidence": 0.92,
  "uncertainty": "low",
  "gsas_trust_score": 0.78,
  "gsas_trust_level": "high",
  "gradcam_url": "/outputs/gradcam/overlay.png"
}
```

---

## 📁 Project Structure

```
medical-ensemble-xai/
├── configs/default.yaml          # Central configuration
├── src/
│   ├── data/                     # Dataset, augmentation, preprocessing
│   ├── models/                   # EfficientNet, DenseNet, Ensemble
│   ├── uncertainty/              # MC Dropout inference
│   ├── xai/                      # Grad-CAM, GSAS, SHAP
│   ├── evaluation/               # Metrics, calibration
│   ├── api/                      # FastAPI serving
│   └── train.py                  # PyTorch Lightning training
├── tests/                        # Unit tests
├── docker/                       # Containerization
├── notebooks/                    # EDA & analysis notebooks
└── paper/                        # LaTeX paper draft
```

---

## 📊 Metrics

| Metric | Description |
|---|---|
| AUC-ROC | Per-class and macro-averaged |
| F1 Score | Threshold-optimized |
| ECE | Expected Calibration Error |
| **GSAS** | Grad-CAM Spatial Agreement Score (novel) |
| Predictive Entropy | MC Dropout uncertainty |
| Mutual Information | Epistemic uncertainty |

---

## 🐳 Docker

```bash
cd docker
docker-compose up --build
```

---

## 📝 Citation

```bibtex
@article{medical-ensemble-xai-2025,
  title={Uncertainty-Aware Ensemble Learning with Cross-Model
         Explainability Consensus for Medical Image Diagnosis},
  year={2025}
}
```

## 👨‍💻 Author

<table>
<tr>
<td align="center">
<strong>Arya Yadav</strong><br>
Bennett University<br>
<a href="mailto:aryayadav5012@gmail.com">📧 Email</a> |
<a href="https://github.com/ARYA-5012">🐙 GitHub</a>
</td>
</tr>
</table>

---


---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.
