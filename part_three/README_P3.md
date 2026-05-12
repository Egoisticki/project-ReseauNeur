# MCTNet — Partie 3 : HyperTempNet

## 1. Revue de Littérature & Limitations de MCTNet

### 1.1 Revue des travaux pertinents

| Réf. | Modèle | Contribution clé | Pertinence pour P3 |
|------|--------|-----------------|-------------------|
| Garnot & Billion (2021) | LTAE / PSE | Master query apprise pour agrégation temporelle | Remplace le MaxPool global de MCTNet |
| Yuan et al. (2022) | TSViT | Patch spectro-temporel + ViT | Attention multi-échelle sur séries SITS |
| Hu et al. (2018) | SE-Net | Squeeze-and-Excitation (recalibrage canal) | Appliqué aux bandes spectrales |
| Perez et al. (2018) | FiLM | Modulation Feature-wise Linear (scale/shift) | Fusion covariables dans l'encodeur |
| Ha et al. (2017) | HyperNetworks | Générer des paramètres par un réseau | Génération des paramètres FiLM |
| Huang et al. (2016) | Stochastic Depth | DropPath sur les chemins résiduels | Régularisation améliorée |
| Szegedy et al. (2016) | Inception-v4 | Label Smoothing | Calibration sur classes similaires |
| Wang et al. (2020) | ECA-Net | Attention canal légère | Conservé de MCTNet P1 |

### 1.2 Limitations identifiées de MCTNet (Parties 1 & 2)

**A. Résolution temporelle unique**
MCTNet utilise 3 blocs CTFusion séquentiels avec `MaxPool×2` à chaque étape, ce
qui sous-échantillonne progressivement la séquence. Chaque bloc ne perçoit
qu'une résolution temporelle à la fois. Les cultures comme le coton (récolte
tardive) vs. le riz (cycles courts) ont des signatures phénologiques à des
échelles temporelles très différentes — une pyramide multi-échelle simultanée
est plus adaptée.

**B. Agrégation par MaxPool**
`AdaptiveMaxPool1d(1)` retient uniquement la valeur maximale par canal,
perdant l'information de pondération temporelle. Une agrégation par attention
(LTAE) avec une *master query* apprise est plus expressive et permet de
focaliser sur les pas de temps les plus discriminants.

**C. Fusion tardive des covariables**
Dans MCTNet P2, les covariables sont concaténées *après* tout l'encodeur
spectral. Cette approche "late fusion" ignore l'influence des covariables sur
l'extraction des features spectrales. Par exemple, le pH du sol change la
signature spectrale de NDVI pour les mêmes cultures. FiLM (Feature-wise
Linear Modulation) permet une fusion conditionnée à chaque étape de l'encodeur.

**D. Absence de recalibrage spectral**
MCTNet traite toutes les bandes spectrales uniformément. Pourtant, certaines
bandes (NIR, SWIR) sont beaucoup plus discriminantes que d'autres (Blue) pour
l'agriculture. Un bloc Squeeze-and-Excitation appliqué aux bandes corrige ce biais.

**E. Régularisation limitée**
MCTNet utilise uniquement Dropout standard. Sur des datasets agricoles de taille
modérée (~300 échantillons/classe), Stochastic Depth + Label Smoothing réduisent
significativement l'overfitting.

---

## 2. Architecture Proposée : HyperTempNet

### 2.1 Vue d'ensemble

```
Input (B, T, n_bands)
    │
    ▼
SpectralSE ─────────────────── Recalibrage des bandes (SE-Net)
    │
    ▼
Linear → d_model + LayerNorm ── Projection d'entrée
    │
    ▼
ALPE ───────────────────────── Encodage positionnel adaptatif (identique P1)
    │                           (préserve l'équité de comparaison)
    │    ┌──────────────────┐
    │◄───┤  FiLM₀           │◄── HyperNet(cov) → feat latent (32-dim)
    │    └──────────────────┘
    ▼
DAPSF Stage 1 (T → T/2)
  ├── Fine   branch (dilation=1)  ─┐
  ├── Medium branch (dilation=2)  ─┤→ CrossScaleAttention → MaxPool
  └── Coarse branch (dilation=4)  ─┘
    │    ┌──────────────────┐
    │◄───┤  FiLM₁           │◄── même feat latent
    │    └──────────────────┘
    ▼
DAPSF Stage 2 (T/2 → T/4)
    │    ┌──────────────────┐
    │◄───┤  FiLM₂           │◄── même feat latent
    │    └──────────────────┘
    ▼
DAPSF Stage 3 (T/4 → T/8)
    │
    ▼
LTAE ───────────────────────── Master query → agrégation attentive (B, d_model)
    │
    ▼
concat(feat_spectral, feat_cov) → MLP → n_classes
```

### 2.2 Composants clés

#### DAPSF — Dual-Attention Pyramid Spectro-Temporal Fusion
Trois branches parallèles avec dilatations 1, 2, 4 captent simultanément :
- Court terme (dil=1) : changements rapides — floraison, sécheresse
- Moyen terme (dil=2) : cycles phénologiques intermédiaires
- Long terme (dil=4) : cycle végétatif complet, saisonnalité

La `CrossScaleAttention` fusionne les 3 échelles par concaténation + projection
+ self-attention globale.

#### LTAE — Lightweight Temporal Attention Encoder
Remplace le `AdaptiveMaxPool1d` par une master query multi-tête apprise.
Pour chaque échantillon, le modèle apprend *quels pas de temps* sont
importants pour la classification — adaptatif par culture.

#### FiLM via HyperNet
Les covariables sont encodées une seule fois par un MLP résiduel (HyperNet) en
un vecteur latent de 32 dimensions. Ce vecteur génère des paramètres scale/shift
qui modulent l'encodeur spectral à chaque étape, permettant au modèle d'adapter
son traitement spectral selon l'environnement local (sol, climat, topographie).

---

## 3. Structure des fichiers (Partie 3)

```
MCTNet_Part3/
│
├── ─── Fichiers réutilisés de la Partie 2 ───
├── config.py          Hyperparamètres (inchangé)
├── dataset.py         Chargement & fusion (inchangé)
├── training.py        Boucle train P2 (non utilisée par P3)
├── visualization.py   Visualisations P2 (non utilisées par P3)
│
├── ─── Fichiers nouveaux Partie 3 ───────────
├── model_p3.py        HyperTempNet + composants (SpectralSE, DAPSF, LTAE, FiLM)
├── training_p3.py     AdamW + OneCycleLR + LabelSmoothing + EarlyStopping
├── visualization_p3.py Schéma archi + comparaisons + courbes + PA/UA
├── pipeline_p3.py     Orchestre le flux complet pour un état
├── main_p3.py         Point d'entrée
└── README_P3.md       Ce fichier
```

## 4. Lancement

```bash
# Prérequis : avoir lancé la Partie 2 (pour les JSON de comparaison)
python main_p3.py
```

Les fichiers de Partie 2 (config.py, dataset.py) doivent être dans le même
répertoire que les fichiers P3.

## 5. Configurations testées

| Config          | Covariables              | n_cov | Diff. vs P2         |
|-----------------|--------------------------|-------|---------------------|
| S2_only         | aucune                   | 0     | DAPSF + LTAE        |
| S2_Climate      | temp, précip, rad, vent  | 4     | + FiLM conditionné  |
| S2_Soil         | pH, OC, argile, sable, ρ | 5     | + FiLM conditionné  |
| S2_Topo         | élév., pente, aspect     | 3     | + FiLM conditionné  |
| S2_All          | toutes                   | 12    | + FiLM conditionné  |

## 6. Sorties

```
results/
├── models/
│   ├── hypertempnet_arkansas_S2_only.pt
│   ├── hypertempnet_arkansas_S2_All.pt
│   └── ... (10 modèles)
├── metrics/
│   └── ablation_p3_{state}.json
└── visualizations/
    ├── architecture_diagram.png     ← Schéma HyperTempNet
    ├── comparison_bars_{state}.png  ← P1 vs P2 vs P3
    ├── training_curves_p3_{state}.png
    ├── confusion_p3_{state}.png
    ├── per_class_accuracy_{state}.png
    └── summary_table_{state}.png
```

## 7. Améliorations d'entraînement

| Aspect           | MCTNet P2               | HyperTempNet P3              |
|------------------|-------------------------|------------------------------|
| Optimiseur       | Adam                    | AdamW (weight decay découplé)|
| Scheduler        | CosineAnnealingLR       | OneCycleLR (warm-up 10%)     |
| Loss             | CrossEntropy pondérée   | LabelSmoothing (ε=0.1) + poids|
| Early stopping   | Non                     | Oui (patience=30)            |
| Grad. clipping   | Non                     | Oui (max_norm=1.0)           |
| Régularisation   | Dropout                 | Dropout + DropPath           |
