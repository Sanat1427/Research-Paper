# ASH-HI Bearing RUL Reproduction

Publication-quality reproduction of:

> **Remaining Useful Life Prediction of Bearings via Semi-Supervised Transfer Learning Based on an Anti-Self-Healing Health Indicator (ASH-HI)**  
> Kim & Park, *Sensors* 2025, 25(12):3662  
> [MDPI Paper](https://www.mdpi.com/1424-8220/25/12/3662) | [PMC Full Text](https://pmc.ncbi.nlm.nih.gov/articles/PMC12196677/)

## Pipeline Overview

| Step | Module | Paper Reference |
|------|--------|-----------------|
| Data loading | `data_loader.py` | Section 2 |
| Preprocessing | `preprocessing.py` | Section 3 |
| FFT PSD (Eq. 2) | `psd.py` | Section 3.2 |
| Average PSD (Alg. 1) | `psd.py` | Section 3.2 |
| Skewness selection (Alg. 2) | `ash_hi.py` | Section 3.3 |
| ASH-HI (Alg. 3) | `ash_hi.py` | Section 3.4 |
| FPT detection | `fpt.py` | Section 4.1 |
| RUL labels | `rul_label.py` | Section 4.1 |
| Transformer model | `model.py` | Section 4.2 |
| Pre-training | `train.py` | Section 4.2 |
| Transfer learning | `transfer_learning.py` | Section 4.2 |
| Evaluation | `evaluate.py` | Section 5 |
| Visualization | `visualize.py` | Figures 7–15 |

## Datasets

1. **NASA IMS** — [Kaggle](https://www.kaggle.com/datasets/vinayak123tyagi/bearing-dataset)  
   - 20 kHz, folders `Bearing1/2/3`
2. **PHM 2012** — [Kaggle](https://www.kaggle.com/datasets/alanhabrony/ieee-phm-2012-data-challenge)  
   - 25.6 kHz, `Learning_set` bearings only (paper Section 2.1)

### Directory layout

```
project/data/
├── nasa_ims/          # unzip Kaggle NASA dataset here
└── phm2012/           # unzip PHM 2012 Learning_set here
```

If no data is found, the pipeline generates **synthetic run-to-failure signals** for demonstration.

## Installation

```bash
cd project
pip install -r requirements.txt
```

## Quick Start

```bash
python pipeline.py
```

Outputs are written to `outputs/`:
- `figures/` — ASH-HI vs RMS, RUL plots, metric tables
- `models/` — `best_pretrained_model.pt`
- `logs/` — experiment logs
- `reproduction_summary.json`

## Google Colab

Open `notebooks/research_reproduction.ipynb` in Colab. The notebook:
1. Clones/copies project modules
2. Downloads Kaggle datasets (requires API token)
3. Runs the full LOBO cross-validation pipeline

## Hyperparameters (Section 4.2)

| Parameter | Value |
|-----------|-------|
| Sequence length | 200 |
| Pre-train epochs | 100 |
| Transfer epochs | 50 |
| Learning rate | 0.001 |
| Loss | MSE |
| CE threshold (Alg. 1) | 1e-6 |
| Skewness delta (Alg. 2) | 1e-4 |
| FPT threshold | μ + 3σ (first 200 points) |

## Implementation Notes

### PSD (Eq. 2)
Uses **direct NumPy FFT**, not Welch:
```
P(f) = (1/M) |Σ x[n] e^{-j2πfn/M}|²
```

### Cross-entropy (Eq. 4)
```
CE(N) = Σ P̄_{N-1}(f) · log(P̄_N(f))
```
Stopped when CE < 1e-6.

### ASH-HI (Algorithm 3)
```
ASH-HI(t) = mean_seg|P_Co - P_t| + mean_seg|P* - P_t|
```
`P_Co` updates when degradation exceeds historical maximum (anti-self-healing).

### Ambiguities
- **Algorithm 2 text** mentions 1e-3 in prose but pseudocode uses 1e-4; we use **1e-4** per Algorithm 2 box.
- **Multi-dataset LOBO**: Paper validates 10 bearings; available Kaggle subsets may differ in naming — `data_loader.py` auto-maps paths.
- **Experimental setup** bearing is excluded without local data; PHM + NASA benchmarks are primary targets.

## Expected Results (Table 5, proposed model MSE)

| Target | Paper MSE |
|--------|-----------|
| PHM 1-1 | 0.0091 |
| PHM 1-2 | 0.0085 |
| IMS 1-1 | 0.0011 |
| IMS 1-2 | 0.0012 |

Exact values depend on dataset version and full 100-epoch training.

## Citation

```bibtex
@article{kim2025ashhi,
  title={Remaining Useful Life Prediction of Bearings via Semi-Supervised Transfer Learning Based on an Anti-Self-Healing Health Indicator},
  author={Kim, Jung-Woo and Park, Kyoung-Su},
  journal={Sensors},
  volume={25},
  number={12},
  pages={3662},
  year={2025}
}
```
