import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats


ARK_PALETTE = {'Corn':'#2ecc71','Cotton':'#e74c3c','Rice':'#3498db',
               'Soybeans':'#f39c12','Others':'#95a5a6'}
CA_PALETTE  = {'Grapes':'#9b59b6','Rice':'#3498db','Alfalfa':'#2ecc71',
               'Almonds':'#e67e22','Pistachios':'#1abc9c','Others':'#95a5a6'}

COV_LABELS = {
    'clim_temp_mean'    : 'Temp. Moy. (°C)',
    'clim_precip_annual': 'Précip. (mm/an)',
    'clim_srad_annual'  : 'Radiation (kJ/m²/j)',
    'clim_wind_mean'    : 'Vent (m/s)',
    'soil_ph'           : 'pH du Sol',
    'soil_oc'           : 'Carbone Org. (g/kg)',
    'soil_clay'         : 'Argile (%)',
    'soil_sand'         : 'Sable (%)',
    'soil_bulk_density' : 'Densité (g/cm³)',
    'topo_elevation'    : 'Élévation (m)',
    'topo_slope'        : 'Pente (°)',
    'topo_aspect'       : 'Aspect (°)',
}
ALL_COV = list(COV_LABELS.keys())


def plot_cov_distributions(df: pd.DataFrame, state: str, out_dir: str):
    palette = ARK_PALETTE if state == 'arkansas' else CA_PALETTE
    fig, axes = plt.subplots(3, 4, figsize=(20, 13))
    fig.suptitle(
        f'{state.capitalize()} — Distribution des covariables par culture',
        fontsize=15, fontweight='bold', y=0.99)

    for idx, col in enumerate(ALL_COV):
        ax  = axes[idx // 4][idx % 4]
        lbl = COV_LABELS[col]
        for crop, color in palette.items():
            data = df[df['crop'] == crop][col].dropna()
            if len(data) > 1:
                data.plot.kde(ax=ax, label=crop, color=color, linewidth=2)
        ax.set_title(lbl, fontsize=10, fontweight='bold')
        ax.set_ylabel('Densité', fontsize=8)
        ax.legend(fontsize=7, loc='upper right')
        ax.grid(alpha=0.3); sns.despine(ax=ax)

    plt.tight_layout()
    path = f'{out_dir}/visualizations/cov_distributions_{state}.png'
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'  Saved: {path}')


def plot_cov_heatmap(df: pd.DataFrame, state: str, out_dir: str):

    df_clean = df.dropna(subset=['crop'])
    means = df_clean.groupby('crop')[ALL_COV].mean()
    means_norm = (means - means.mean()) / (means.std() + 1e-8)
    means_norm.columns = [COV_LABELS[c] for c in ALL_COV]

    fig, ax = plt.subplots(figsize=(14, 5))
    sns.heatmap(means_norm.T, ax=ax, cmap='RdYlGn', center=0,
                annot=True, fmt='.2f', linewidths=0.5,
                cbar_kws={'label': 'Z-score'})
    ax.set_title(
        f'{state.capitalize()} — Profil moyen des covariables par culture',
        fontsize=13, fontweight='bold')
    ax.tick_params(axis='x', rotation=30, labelsize=9)

    path = f'{out_dir}/visualizations/cov_heatmap_{state}.png'
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'  Saved: {path}')


def plot_cov_correlation(df: pd.DataFrame, state: str, out_dir: str):

    corr = df[ALL_COV].corr()
    corr.index   = [COV_LABELS[c] for c in ALL_COV]
    corr.columns = [COV_LABELS[c] for c in ALL_COV]
    mask = np.triu(np.ones_like(corr, dtype=bool))

    fig, ax = plt.subplots(figsize=(12, 10))
    sns.heatmap(corr, ax=ax, mask=mask, cmap='coolwarm', center=0,
                annot=True, fmt='.2f', linewidths=0.3,
                vmin=-1, vmax=1, square=True,
                cbar_kws={'label': 'Corrélation de Pearson'})
    ax.set_title(f'{state.capitalize()} — Corrélation entre covariables',
                 fontsize=13, fontweight='bold')
    ax.tick_params(axis='x', rotation=45, labelsize=8)

    path = f'{out_dir}/visualizations/cov_correlation_{state}.png'
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'  Saved: {path}')


def plot_cov_boxplots(df: pd.DataFrame, state: str, out_dir: str):
  
    palette  = ARK_PALETTE if state == 'arkansas' else CA_PALETTE
    key_cols = ['clim_temp_mean','clim_precip_annual','soil_ph','soil_oc']

    df_clean = df.dropna(subset=['crop'])
    crops    = sorted(df_clean['crop'].unique())

    fig, axes = plt.subplots(1, 4, figsize=(20, 5))
    fig.suptitle(f'{state.capitalize()} — Covariables discriminantes par culture',
                 fontsize=13, fontweight='bold')

    for ax, col in zip(axes, key_cols):
        colors = [palette.get(c, '#aaaaaa') for c in crops]
        bp = ax.boxplot(
            [df_clean[df_clean['crop'] == c][col].dropna().values for c in crops],
            patch_artist=True, notch=False)
        for patch, color in zip(bp['boxes'], colors):
            patch.set_facecolor(color); patch.set_alpha(0.75)
        ax.set_xticklabels(crops, rotation=25, fontsize=8)
        ax.set_title(COV_LABELS[col], fontsize=10, fontweight='bold')
        ax.grid(axis='y', alpha=0.3); sns.despine(ax=ax)

    path = f'{out_dir}/visualizations/cov_boxplots_{state}.png'
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'  Saved: {path}')


ABLATION_COLORS = ['#3498db','#2ecc71','#e74c3c','#f39c12','#9b59b6']


def plot_ablation_bars(results: dict, state: str, out_dir: str):

    names   = list(results.keys())
    metrics = ['OA', 'Kappa', 'F1']
    titles  = ['Overall Accuracy', 'Kappa', 'F1-score Macro']

    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    fig.suptitle(f'{state.capitalize()} — Ablation Study : comparaison des configurations',
                 fontsize=13, fontweight='bold')

    for ax, metric, title in zip(axes, metrics, titles):
        vals = [results[n][metric] for n in names]
        bars = ax.bar(names, vals, color=ABLATION_COLORS, alpha=0.85,
                      edgecolor='white', linewidth=1.2)
        lo   = min(vals) * 0.97
        hi   = min(max(vals) * 1.03, 1.0)
        ax.set_ylim(lo, hi)
        ax.set_title(title, fontweight='bold')
        ax.tick_params(axis='x', rotation=25, labelsize=9)
        ax.grid(axis='y', alpha=0.3)

        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + (hi - lo) * 0.01,
                    f'{val:.3f}', ha='center', va='bottom',
                    fontsize=9, fontweight='bold')

        baseline = results['S2_only'][metric]
        ax.axhline(baseline, color='red', linestyle='--',
                   linewidth=1.5, alpha=0.7, label=f'Baseline {baseline:.3f}')
        ax.legend(fontsize=8); sns.despine(ax=ax)

    path = f'{out_dir}/visualizations/ablation_bars_{state}.png'
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'  Saved: {path}')


def plot_ablation_training(histories: dict, state: str, out_dir: str):

    fig, axes = plt.subplots(1, 2, figsize=(15, 5))
    fig.suptitle(f'{state.capitalize()} — Courbes d\'entraînement',
                 fontsize=13, fontweight='bold')

    for ax, key, title in zip(axes,
                               ['val_kappa', 'val_oa'],
                               ['Val Kappa', 'Val OA']):
        for (name, h), color in zip(histories.items(), ABLATION_COLORS):
            ax.plot(h[key], label=name, color=color,
                    linewidth=1.5, alpha=0.85)
        ax.set_xlabel('Époque'); ax.set_ylabel(title)
        ax.set_title(title, fontweight='bold')
        ax.legend(fontsize=9); ax.grid(alpha=0.3); sns.despine(ax=ax)

    path = f'{out_dir}/visualizations/ablation_training_{state}.png'
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'  Saved: {path}')


def plot_ablation_confusion(results: dict, state: str,
                             class_names: list, out_dir: str):
 
    best = max(results, key=lambda k: results[k]['Kappa'])
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle(f'{state.capitalize()} — Matrices de confusion',
                 fontsize=13, fontweight='bold')

    for ax, name in zip(axes, ['S2_only', best]):
        cm      = results[name]['cm'].astype(float)
        cm_norm = cm / (cm.sum(axis=1, keepdims=True) + 1e-8)
        sns.heatmap(cm_norm, ax=ax, annot=True, fmt='.2f',
                    cmap='Blues', linewidths=0.5,
                    xticklabels=class_names, yticklabels=class_names,
                    cbar_kws={'label': 'Proportion'})
        k = results[name]['Kappa']
        ax.set_title(f'{name}\n(Kappa = {k:.3f})', fontweight='bold')
        ax.set_xlabel('Prédit'); ax.set_ylabel('Réel')
        ax.tick_params(axis='x', rotation=30, labelsize=8)

    path = f'{out_dir}/visualizations/ablation_confusion_{state}.png'
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'  Saved: {path}')
