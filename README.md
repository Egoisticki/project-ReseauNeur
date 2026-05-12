# HyperTempNet — Crop Mapping from Sentinel-2 Time Series
 
**Master's thesis project** · USTHB, Département Informatique · 2024–2025
 
> Automatic classification of agricultural crops from multitemporal Sentinel-2 satellite imagery, with environmental covariate integration via FiLM conditioning.
 
---
 
## Authors
 
| Name | |
|---|---|
| Hamidat Mohamed Abdallah | |
| Sellami Mohamed Ayoub | |
| Toubache Abdelhamid | |
 
---
 
## Overview
 
This repository contains the full source code and written report for a three-part research project on deep learning for agricultural crop mapping.
 
**Part 1 — MCTNet reproduction**  
Faithful reimplementation of [MCTNet (Wang et al., 2024)](https://ieeexplore.ieee.org/), a hybrid CNN-Transformer network for satellite time-series classification. Achieved 96.45% OA on Arkansas and 88.20% on California, matching or exceeding the published results.
 
**Part 2 — Environmental covariate integration**  
MCTNet extended with 12 static environmental covariates (climate, soil, topography) via late fusion. Systematic ablation study across 5 configurations. Covariates improve California (+2.05% OA) but are neutral or slightly harmful in Arkansas.
 
**Part 3 — HyperTempNet (original architecture)**  
Proposed architecture addressing 5 identified limitations of MCTNet through: spectral recalibration (SpectralSE), multi-scale dilated extraction (DAPSF), early covariate conditioning via FiLM (HyperNet), attentive temporal aggregation (LTAE), and advanced regularization. Achieves **89.28% OA and 90.00% F1-macro on California** — best performance across all configurations.
 
---
 
## Results Summary
 
### Arkansas
 
| Approach | Best config | OA (%) | F1 macro |
|---|---|---|---|
| MCTNet P1 | S2_only | 96.45 | 0.943 |
| MCTNet + Cov P2 | S2_Soil | 94.66 | 0.946 |
| HyperTempNet P3 | S2_Topo | **95.88** | **0.959** |
 
### California
 
| Approach | Best config | OA (%) | F1 macro |
|---|---|---|---|
| MCTNet P1 | S2_only | 88.20 | 0.884 |
| MCTNet + Cov P2 | S2_All | 87.40 | 0.883 |
| HyperTempNet P3 | S2_All | **89.28** | **0.900** |
 
> **Note on the Arkansas paradox**: HyperTempNet shows slightly lower OA than MCTNet P1 (95.88% vs 96.45%) but higher F1-macro (0.959 vs 0.943). MCTNet P1 over-optimizes the majority class (soybeans, 46.8% of samples), inflating OA. F1-macro is the fairer metric for imbalanced datasets.
 
---
 
## Repository Structure
 
```
CNN/
│
├── part_one/                        ← MCTNet baseline (Part 1)
│   ├── config.py                    hyperparameters, class definitions
│   ├── dataset.py                   CSV loading, stratified split
│   ├── model.py                     MCTNet: ALPE + CTFusion × 3 + MaxPool
│   ├── train.py                     Adam training loop + best model saving
│   └── evaluate.py                  OA, Kappa, F1, confusion matrices
│
├── part_two/                        ← MCTNet + covariates (Part 2)
│   ├── config.py                    + covariate group definitions
│   ├── dataset.py                   + spatial merge S2 ↔ covariates
│   ├── model.py                     MCTNet + MLP branch (late fusion)
│   ├── pipeline.py                  5-config ablation pipeline
│   ├── training.py                  training loop (covariate-aware)
│   ├── visualization.py             ablation bars, heatmaps, boxplots
│   └── main.py                      entry point
│
├── part_three/                      ← HyperTempNet (Part 3)
│   ├── model_p3.py                  SpectralSE + HyperNet + DAPSF + FiLM + LTAE
│   ├── training_p3.py               AdamW + OneCycleLR + LabelSmoothing + EarlyStopping
│   ├── pipeline_p3.py               full ablation + comparison pipeline
│   └── visualization_p3.py          loss curves, arch diagram, comparisons
│
├── part_two/data/                   ← shared data for all parts
│   ├── arkansas_samples_2021.csv    (26.9 MB, 10 000 pixels)
│   ├── california_samples_2021.csv  (27.4 MB, 10 000 pixels)
│   ├── arkansas_covariates_2021.csv (2.3 MB)
│   └── california_covariates_2021.csv (2.3 MB)
│
└── rapport_HyperTempNet.pdf         ← full written report
```
 
---
 
## Architecture: HyperTempNet
 
```
Input (B, 36, 10)
      │
  SpectralSE          ← band recalibration: amplifies NIR + SWIR1
      │
  Linear + LayerNorm  ← project bands → d_model
      │
  ALPE (pos. enc.)    ← cloud-mask-aware positional encoding
      │
  ┌── FiLM ──── HyperNet MLP ←── Covariates (0–12)
  │   DAPSF Stage 1   ← dilated convolutions (rates 1, 2, 4) + CrossScaleAttention
  ├── FiLM
  │   DAPSF Stage 2
  ├── FiLM
  │   DAPSF Stage 3
      │
    LTAE              ← learned master query, attentive temporal pooling
      │
  concat(feat, cov)   ← late concat of encoded covariates
      │
  MLP → n_classes
```
 
**Key design choices and their justification:**
 
| Component | Limitation addressed | Reference |
|---|---|---|
| SpectralSE | NIR/SWIR uniformly weighted (L4) | Hu et al., SE-Net, CVPR 2018 |
| HyperNet + FiLM | Late fusion can't condition spectral encoding (L3) | Perez et al., AAAI 2018 |
| DAPSF (dilated, multi-scale) | Single temporal resolution (L1) | WaveNet-style dilated convs |
| LTAE | Unweighted MaxPool aggregation (L2) | Garnot & Billot, CVPR 2021 |
| DropPath + LabelSmoothing | Insufficient regularization (L5) | Huang et al., ECCV 2016 |
 
---
 
## Setup
 
### Requirements
 
```bash
pip install torch torchvision scikit-learn pandas numpy scipy seaborn matplotlib
```
 
Tested on Python 3.10+, PyTorch 2.x. CPU training is supported; GPU strongly recommended for the full ablation (5 configs × 2 regions × 200 epochs).
 
### Data
 
Place the four CSV files in `part_two/data/`:
 
```
arkansas_samples_2021.csv
california_samples_2021.csv
arkansas_covariates_2021.csv
california_covariates_2021.csv
```
 
The Sentinel-2 CSV files follow the GEE export format: 360 spectral columns (`Blue_0` … `SWIR2_35`), 36 cloud-mask columns (`mask_0` … `mask_35`), a `.geo` column (GeoJSON point), and a `label` column (CDL crop code).
 
---
 
## Running
 
### Part 1 — MCTNet baseline
 
```bash
cd part_one
python main.py
```
 
Outputs: `results/models/`, `results/metrics/`, `results/visualizations/`
 
### Part 2 — Covariate ablation
 
```bash
cd part_two
python main.py
```
 
Runs all 5 configurations (S2_only, S2_Climate, S2_Soil, S2_Topo, S2_All) for both regions and prints a comparative summary table.
 
### Part 3 — HyperTempNet
 
```bash
cd part_three
python pipeline_p3.py
```
 
Trains HyperTempNet across all covariate configurations and generates comparison figures against MCTNet P1 and P2.
 
---
 
## Evaluation metrics
 
All experiments report:
 
- **OA** — Overall Accuracy
- **κ** — Cohen's Kappa
- **F1 macro** — unweighted average F1 across all classes (preferred metric for imbalanced data)
- **F1 weighted** — support-weighted F1
- Normalized confusion matrices per class
---
 
## Study regions
 
| Region | Climate | Dominant crops | Challenge |
|---|---|---|---|
| Arkansas | Humid subtropical | Soybeans (46.8%), Rice, Corn, Cotton | Strong class imbalance; flat topography |
| California | Mediterranean (varied) | Grapes, Rice, Alfalfa, Almonds, Pistachios | Almonds/Pistachios confusion; geographic diversity |
 
---
 
## Key findings
 
**Covariates matter — but only where geography is complex.**  
In Arkansas (flat, homogeneous plain), adding covariates gives at best +0.22% OA and can hurt (topography: −0.70%). In California (diverse valley), all covariates together give +2.05% OA.
 
**FiLM beats late fusion.**  
In Part 2, covariates are concatenated at the output — they cannot influence how spectra are encoded. HyperTempNet's FiLM layers condition the spectral encoder at every stage, which is why S2_Topo goes from −0.70% (MCTNet P2) to +1.44% (HyperTempNet) in Arkansas: the network learns to ignore uninformative topographic covariates rather than being forced to use them.
 
**F1-macro is the right metric for agricultural mapping.**  
OA is dominated by majority classes. A model that perfectly classifies soybeans (46.8% of Arkansas samples) but confuses cotton and others will have high OA and poor agronomic utility. F1-macro weights all classes equally.
 
---
 
## Report
 
The full written report is available in the root of this repository:
 
📄 `rapport_HyperTempNet.pdf`
 
It covers: data description, MCTNet reproduction, covariate ablation study, HyperTempNet architecture with component-level justification, full results, and discussion.
 
---
 
## References
 
```
[1] Wang et al. (2024). MCTNet: Multi-scale CNN-Transformer Network for Crop Mapping
    from Multitemporal Satellite Image Time Series. IEEE TGRS.
 
[2] Garnot & Billot (2021). Satellite Image Time Series Classification with Pixel-Set
    Encoders and Temporal Self-Attention. CVPR.
 
[3] Perez et al. (2018). FiLM: Visual Reasoning with a General Conditioning Layer. AAAI.
 
[4] Ha, Dai & Le (2017). HyperNetworks. ICLR.
 
[5] Hu et al. (2018). Squeeze-and-Excitation Networks. CVPR.
 
[6] Huang et al. (2016). Deep Networks with Stochastic Depth. ECCV.
 
[7] Loshchilov & Hutter (2019). Decoupled Weight Decay Regularization. ICLR.
 
[8] Müller, Kornblith & Hinton (2019). When Does Label Smoothing Help? NeurIPS.
```
 
---
 
## License
 
This project was produced as part of a Master's thesis at USTHB. The code is provided for academic and research purposes.
