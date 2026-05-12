# MCTNet — Partie 2 : Covariables Environnementales

## Structure du projet

```
MCTNet_Part2/
│
├── data/                              ← Placer les 4 CSV ici
│   ├── arkansas_samples_2021.csv      (Sentinel-2, Partie 1)
│   ├── california_samples_2021.csv    (Sentinel-2, Partie 1)
│   ├── arkansas_covariates_2021.csv   (covariables, Partie 2)
│   └── california_covariates_2021.csv (covariables, Partie 2)
│
├── results/                           ← Générés automatiquement
│   ├── models/                        (10 modèles .pt sauvegardés)
│   ├── metrics/                       (2 fichiers JSON)
│   └── visualizations/               (12 figures PNG)
│
├── config.py         Hyperparamètres, classes, groupes covariables
├── dataset.py        Chargement, fusion spatiale, split, Dataset PyTorch
├── model.py          ECA, ALPE, CTFusion, MCTNet + branche covariables
├── training.py       Entraînement, évaluation, sélection meilleur modèle
├── visualization.py  EDA covariables + graphiques ablation study
├── pipeline.py       Orchestre le flux complet pour un état
└── main.py           Point d'entrée principal
```

## Lancement

```bash
# 1. Copier les données
cp arkansas_samples_2021.csv     data/
cp california_samples_2021.csv   data/
cp arkansas_covariates_2021.csv  data/
cp california_covariates_2021.csv data/

# 2. Lancer
python main.py
```

## Configurations testées (Ablation Study)

| Config      | Covariables ajoutées         | n_cov |
|-------------|------------------------------|-------|
| S2_only     | aucune (baseline Part 1)     | 0     |
| S2_Climate  | temp, précip, radiation, vent| 4     |
| S2_Soil     | pH, OC, argile, sable, densité| 5    |
| S2_Topo     | élévation, pente, aspect     | 3     |
| S2_All      | toutes les covariables       | 12    |

## Sorties

- `results/metrics/ablation_arkansas.json`
- `results/metrics/ablation_california.json`
- `results/models/mctnet_{state}_{config}.pt`  (10 modèles)
- `results/visualizations/` :
  - `cov_distributions_{state}.png`
  - `cov_heatmap_{state}.png`
  - `cov_correlation_{state}.png`
  - `cov_boxplots_{state}.png`
  - `ablation_bars_{state}.png`
  - `ablation_training_{state}.png`
  - `ablation_confusion_{state}.png`
