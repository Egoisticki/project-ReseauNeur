import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
import seaborn as sns
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from typing import Optional


P3_COLORS = {
    'HyperTempNet_only'  : '#e74c3c',
    'HyperTempNet_All'   : '#c0392b',
    'MCTNet_P1'          : '#3498db',
    'MCTNet_P2_S2_All'   : '#2980b9',
    'HyperTempNet_Climate': '#e67e22',
    'HyperTempNet_Soil'  : '#27ae60',
    'HyperTempNet_Topo'  : '#8e44ad',
}

ABLATION_COLORS_P3 = ['#e74c3c','#e67e22','#27ae60','#8e44ad','#c0392b']

ARK_PALETTE = {'Corn':'#2ecc71','Cotton':'#e74c3c','Rice':'#3498db',
               'Soybeans':'#f39c12','Others':'#95a5a6'}
CA_PALETTE  = {'Grapes':'#9b59b6','Rice':'#3498db','Alfalfa':'#2ecc71',
               'Almonds':'#e67e22','Pistachios':'#1abc9c','Others':'#95a5a6'}


def plot_architecture_diagram(out_dir: str):
 
    fig, ax = plt.subplots(figsize=(16, 10))
    ax.set_xlim(0, 16); ax.set_ylim(0, 10)
    ax.axis('off')
    fig.patch.set_facecolor('#1a1a2e')
    ax.set_facecolor('#1a1a2e')

    def box(x, y, w, h, label, sublabel='', color='#16213e',
            edge='#0f3460', fontsize=9):
        rect = FancyBboxPatch((x, y), w, h,
                               boxstyle='round,pad=0.1',
                               facecolor=color, edgecolor=edge,
                               linewidth=2)
        ax.add_patch(rect)
        ax.text(x + w/2, y + h/2 + (0.15 if sublabel else 0),
                label, ha='center', va='center',
                fontsize=fontsize, fontweight='bold', color='white')
        if sublabel:
            ax.text(x + w/2, y + h/2 - 0.22, sublabel,
                    ha='center', va='center',
                    fontsize=7, color='#aaaaaa', style='italic')

    def arrow(x1, y1, x2, y2, color='#e94560', label=''):
        ax.annotate('', xy=(x2, y2), xytext=(x1, y1),
                    arrowprops=dict(arrowstyle='->', color=color,
                                   lw=2.0, connectionstyle='arc3,rad=0'))
        if label:
            mx, my = (x1+x2)/2, (y1+y2)/2
            ax.text(mx+0.1, my, label, fontsize=7, color='#e94560')

                                                                
    main_x = 5.5; w = 5; h = 0.7; gap = 0.25

    boxes = [
        (9.0, '(B, T, n_bands)',   'Input',            '#0f3460', '#e94560'),
        (7.9, '(B, T, n_bands)',   'SpectralSE',       '#16213e', '#0f3460'),
        (6.8, '(B, T, d_model)',   'Linear + LayerNorm','#16213e','#0f3460'),
        (5.7, '(B, T, d_model)',   'ALPE (pos. enc.)', '#16213e', '#0f3460'),
        (4.6, '(B, T, d_model)',   '⚡ FiLM₀',         '#2d132c', '#ee4540'),
        (3.5, '(B, T/2, d_model)', 'DAPSF Stage 1',   '#0a3d62', '#60a3bc'),
        (2.4, '(B, T/4, d_model)', 'DAPSF Stage 2',   '#0a3d62', '#60a3bc'),
        (1.3, '(B, T/8, d_model)', 'DAPSF Stage 3',   '#0a3d62', '#60a3bc'),
        (0.2, '(B, d_model)',      'LTAE (master query)','#1e3799','#4fc3f7'),
    ]
    for (y, sub, lbl, fc, ec) in boxes:
        box(main_x, y, w, h, lbl, sub, color=fc, edge=ec)

                                                   
    for i in range(len(boxes)-1):
        y_top = boxes[i][0]
        y_bot = boxes[i+1][0] + h
        arrow(main_x + w/2, y_top, main_x + w/2, y_bot)

                       
    film_ys = [(3.5 + h, '⚡ FiLM₁'), (2.4 + h, '⚡ FiLM₂')]
    for fy, flbl in film_ys:
        box(main_x, fy - 0.05, w, 0.5, flbl, color='#2d132c', edge='#ee4540',
            fontsize=8)

                                                                
    cov_x = 11.5; cov_y_start = 7.5
    box(cov_x, cov_y_start,      3, 0.7, 'Covariables', '(B, n_cov)',
        '#1a3a1a', '#27ae60')
    box(cov_x, cov_y_start-1.2,  3, 0.7, 'HyperNet MLP', '(B, 32)',
        '#1a3a1a', '#27ae60')
    box(cov_x, cov_y_start-2.4,  3, 0.7, 'Cov. Features', '(B, 32)',
        '#1a3a1a', '#27ae60')
    arrow(cov_x+1.5, cov_y_start, cov_x+1.5, cov_y_start-1.15,
          color='#27ae60')
    arrow(cov_x+1.5, cov_y_start-1.2, cov_x+1.5, cov_y_start-2.35,
          color='#27ae60')

                                 
    for fy_label, fy_y in [('FiLM₀', 4.6), ('FiLM₁', 3.85), ('FiLM₂', 2.85)]:
        arrow(cov_x, cov_y_start-2.05,
              main_x + w, fy_y + h/2,
              color='#ee4540', label=fy_label)

                                                               
    class_y = -1.0
    box(4.0, class_y, 3, 0.7, 'concat(feat, cov)', '(B, d+32)',
        '#2d1b00', '#f39c12')
    box(4.0, class_y-1.1, 3, 0.7, 'MLP → n_classes', '(B, n_classes)',
        '#2d1b00', '#f39c12')

    arrow(main_x + w/2, 0.2, 5.5, class_y + 0.7, color='#f39c12')
    arrow(cov_x+1.5,    cov_y_start-3.1, 5.5, class_y+0.7,
          color='#27ae60')
    arrow(5.5, class_y, 5.5, class_y-0.4, color='#f39c12')

                                                                
    dz_x = 0.3; dz_y = 5.0
    box(dz_x, dz_y,      2.5, 0.6, 'Fine  (dil=1)', '', '#1a1a5e', '#3498db',
        fontsize=8)
    box(dz_x, dz_y-0.8,  2.5, 0.6, 'Medium (dil=2)','', '#1a1a5e', '#3498db',
        fontsize=8)
    box(dz_x, dz_y-1.6,  2.5, 0.6, 'Coarse (dil=4)','', '#1a1a5e', '#3498db',
        fontsize=8)
    box(dz_x, dz_y-2.5,  2.5, 0.6, 'CrossScale Attn','','#0a3d62','#60a3bc',
        fontsize=8)
    box(dz_x, dz_y-3.3,  2.5, 0.6, 'MaxPool ×2', '', '#0a3d62', '#60a3bc',
        fontsize=8)

    for i in range(3):
        arrow(dz_x+1.25, dz_y-i*0.8, dz_x+1.25, dz_y-2.45-0.0,
              color='#3498db')
    arrow(dz_x+1.25, dz_y-2.5, dz_x+1.25, dz_y-3.25, color='#60a3bc')

    ax.text(dz_x+1.25, dz_y+0.8, 'DAPSF\n(zoom)',
            ha='center', fontsize=9, color='#60a3bc', fontweight='bold')

           
    ax.text(8, 9.6, 'HyperTempNet — Architecture (Partie 3)',
            ha='center', fontsize=14, fontweight='bold', color='white')
    ax.text(8, 9.2,
            'Pyramid Multi-Scale Temporal Fusion + FiLM Covariate Conditioning + LTAE Aggregation',
            ha='center', fontsize=9, color='#aaaaaa', style='italic')

    path = f'{out_dir}/visualizations/architecture_diagram.png'
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches='tight',
                facecolor=fig.get_facecolor())
    plt.close()
    print(f'  Saved: {path}')


def plot_comparison_bars(results_p3: dict,
                          results_p2: dict,
                          state: str,
                          out_dir: str):

    metrics = ['OA', 'Kappa', 'F1', 'F1w']
    titles  = ['Overall Accuracy', 'Kappa', 'F1 Macro', 'F1 Weighted']

    all_models = {}
                  
    all_models['MCTNet_P1\n(S2_only)'] = results_p2.get('S2_only', {})
    all_models['MCTNet_P2\n(S2_All)']  = results_p2.get('S2_All', {})
                
    for name, vals in results_p3.items():
        all_models[f'HyperTemp\n({name})'] = vals

    fig, axes = plt.subplots(1, 4, figsize=(22, 6))
    fig.suptitle(
        f'{state.capitalize()} — Comparaison MCTNet P1 / P2 / HyperTempNet P3',
        fontsize=13, fontweight='bold')

    cmap = plt.cm.get_cmap('tab10', len(all_models))
    colors = [cmap(i) for i in range(len(all_models))]

    for ax, metric, title in zip(axes, metrics, titles):
        names = list(all_models.keys())
        vals  = [all_models[n].get(metric, 0) for n in names]
        bars  = ax.bar(names, vals, color=colors, alpha=0.85,
                       edgecolor='white', linewidth=1.0)
        lo, hi = min(vals)*0.97, min(max(vals)*1.03, 1.0)
        ax.set_ylim(lo, hi)
        ax.set_title(title, fontweight='bold', fontsize=11)
        ax.tick_params(axis='x', rotation=30, labelsize=7)
        ax.grid(axis='y', alpha=0.3)

        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2,
                    bar.get_height() + (hi-lo)*0.01,
                    f'{val:.3f}', ha='center', va='bottom',
                    fontsize=8, fontweight='bold')

                               
        ref = results_p2.get('S2_All', {}).get(metric, 0)
        ax.axhline(ref, color='navy', linestyle='--',
                   linewidth=1.5, alpha=0.7, label=f'MCTNet P2 {ref:.3f}')
        ax.legend(fontsize=7)
        sns.despine(ax=ax)

    path = f'{out_dir}/visualizations/comparison_bars_{state}.png'
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'  Saved: {path}')


def plot_training_curves_p3(histories: dict, state: str, out_dir: str):
    fig, axes = plt.subplots(2, 2, figsize=(16, 10))
    fig.suptitle(f'{state.capitalize()} — Courbes d\'entraînement HyperTempNet',
                 fontsize=13, fontweight='bold')

    keys_titles = [
        ('train_loss', 'Train Loss'),
        ('acc',       'Train Accuracy'),
        ('val_kappa', 'Val Kappa'),
        ('lr',        'Learning Rate (OneCycle)'),
    ]

    for ax, (key, title) in zip(axes.flatten(), keys_titles):
        for (name, h), color in zip(histories.items(), ABLATION_COLORS_P3):
            if key in h:
                ax.plot(h[key], label=name, color=color,
                        linewidth=1.5, alpha=0.85)
        ax.set_xlabel('Époque')
        ax.set_title(title, fontweight='bold')
        ax.legend(fontsize=8)
        ax.grid(alpha=0.3)
        if key == 'lr':
            ax.set_yscale('log')
        sns.despine(ax=ax)

    path = f'{out_dir}/visualizations/training_curves_p3_{state}.png'
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'  Saved: {path}')


def plot_confusion_p3(results_p3: dict, results_p2: dict,
                       state: str, class_names: list, out_dir: str):
    best_p3 = max(results_p3, key=lambda k: results_p3[k]['Kappa'])
    configs_to_show = [
        ('MCTNet P2 (S2_All)', results_p2.get('S2_All', {})),
        ('HyperTempNet (S2_only)', results_p3.get('S2_only', {})),
        (f'HyperTempNet ({best_p3})', results_p3[best_p3]),
    ]

    n_cols = len([c for _, c in configs_to_show if 'cm' in c])
    if n_cols == 0:
        return

    fig, axes = plt.subplots(1, n_cols, figsize=(7*n_cols, 6))
    if n_cols == 1:
        axes = [axes]
    fig.suptitle(f'{state.capitalize()} — Matrices de confusion comparées',
                 fontsize=13, fontweight='bold')

    ax_i = 0
    for name, res in configs_to_show:
        if 'cm' not in res or ax_i >= len(axes):
            continue
        ax = axes[ax_i]; ax_i += 1
        cm      = res['cm'].astype(float)
        cm_norm = cm / (cm.sum(axis=1, keepdims=True) + 1e-8)
        sns.heatmap(cm_norm, ax=ax, annot=True, fmt='.2f',
                    cmap='Blues', linewidths=0.5,
                    xticklabels=class_names,
                    yticklabels=class_names,
                    cbar_kws={'label': 'Proportion'})
        k = res.get('Kappa', 0)
        ax.set_title(f'{name}\nKappa={k:.3f}', fontweight='bold')
        ax.set_xlabel('Prédit'); ax.set_ylabel('Réel')
        ax.tick_params(axis='x', rotation=30, labelsize=8)

    path = f'{out_dir}/visualizations/confusion_p3_{state}.png'
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'  Saved: {path}')


def plot_per_class_accuracy(results_p3: dict, results_p2: dict,
                             state: str, class_names: list,
                             out_dir: str):
    best_p3 = max(results_p3, key=lambda k: results_p3[k]['Kappa'])
    res_p3  = results_p3[best_p3]
    res_p2  = results_p2.get('S2_All', {})

    n_cls   = len(class_names)
    x       = np.arange(n_cls)
    width   = 0.2

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    fig.suptitle(
        f'{state.capitalize()} — PA & UA par classe\n'
        f'HyperTempNet ({best_p3}) vs MCTNet P2 (S2_All)',
        fontsize=12, fontweight='bold')

    for ax, key, title in zip(axes,
                               ['PA', 'UA'],
                               ["Producer's Accuracy (Recall)",
                                "User's Accuracy (Precision)"]):
        if key not in res_p3 or key not in res_p2:
            ax.set_title(title + ' (données indisponibles)')
            continue

        vals_p2 = res_p2[key][:n_cls]
        vals_p3 = res_p3[key][:n_cls]

        ax.bar(x - width/2, vals_p2, width, label='MCTNet P2',
               color='#3498db', alpha=0.8)
        ax.bar(x + width/2, vals_p3, width, label=f'HyperTempNet ({best_p3})',
               color='#e74c3c', alpha=0.8)
        ax.set_xticks(x)
        ax.set_xticklabels(class_names, rotation=25, fontsize=9)
        ax.set_ylim(0, 1.1)
        ax.set_title(title, fontweight='bold')
        ax.legend(fontsize=9)
        ax.grid(axis='y', alpha=0.3)
        sns.despine(ax=ax)

        for i, (v2, v3) in enumerate(zip(vals_p2, vals_p3)):
            ax.text(i - width/2, v2 + 0.02, f'{v2:.2f}',
                    ha='center', fontsize=7)
            ax.text(i + width/2, v3 + 0.02, f'{v3:.2f}',
                    ha='center', fontsize=7)

    path = f'{out_dir}/visualizations/per_class_accuracy_{state}.png'
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'  Saved: {path}')


def plot_summary_table(results_p3: dict, results_p2: dict,
                        state: str, out_dir: str):
    rows = []
    for k, v in results_p2.items():
        rows.append([f'MCTNet P2 — {k}',
                     f"{v.get('OA',0):.3f}",
                     f"{v.get('Kappa',0):.3f}",
                     f"{v.get('F1',0):.3f}",
                     f"{v.get('F1w',0):.3f}"])
    for k, v in results_p3.items():
        rows.append([f'HyperTempNet — {k}',
                     f"{v.get('OA',0):.3f}",
                     f"{v.get('Kappa',0):.3f}",
                     f"{v.get('F1',0):.3f}",
                     f"{v.get('F1w',0):.3f}"])

    fig, ax = plt.subplots(figsize=(14, 0.5 * len(rows) + 2))
    ax.axis('off')
    cols = ['Modèle / Configuration', 'OA', 'Kappa', 'F1 Macro', 'F1 Weighted']
    tbl  = ax.table(cellText=rows, colLabels=cols,
                    loc='center', cellLoc='center')
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(9)
    tbl.scale(1, 1.5)

                        
    for j in range(len(cols)):
        tbl[(0, j)].set_facecolor('#2c3e50')
        tbl[(0, j)].set_text_props(color='white', fontweight='bold')

                            
    n_p2 = len(results_p2)
    for i in range(n_p2 + 1, len(rows) + 1):
        for j in range(len(cols)):
            tbl[(i, j)].set_facecolor('#fef9e7')

    ax.set_title(f'{state.capitalize()} — Tableau comparatif complet',
                 fontsize=12, fontweight='bold', pad=20)

    path = f'{out_dir}/visualizations/summary_table_{state}.png'
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'  Saved: {path}')


def plot_loss_curves_p3(histories: dict, state: str, out_dir: str):
    configs   = list(histories.keys())
    n_configs = len(configs)

    n_rows = n_configs + 1
    fig    = plt.figure(figsize=(16, 4 * n_rows))
    fig.suptitle(
        f'{state.capitalize()} — Courbes de Loss  HyperTempNet P3\n'
        f'Train Loss vs Validation Loss par configuration',
        fontsize=14, fontweight='bold', y=1.01
    )

    palette = ['#e74c3c', '#e67e22', '#27ae60', '#8e44ad', '#2980b9']
    col     = {cfg: palette[i % len(palette)]
               for i, cfg in enumerate(configs)}

    for row_idx, cfg_name in enumerate(configs):
        h = histories[cfg_name]

        train_loss = h.get('train_loss', h.get('loss', []))
        val_loss   = h.get('val_loss', [])
        val_oa     = h.get('val_oa',    [])
        epochs     = list(range(1, len(train_loss) + 1))

        ax_loss = fig.add_subplot(n_rows, 1, row_idx + 1)
        c = col[cfg_name]

        ax_loss.plot(epochs, train_loss,
                     color=c, linewidth=2.0, linestyle='-',
                     label=f'Train Loss ({cfg_name})',
                     zorder=3)

        if val_loss and any(v is not None for v in val_loss):
            clean_val = [v if v is not None else float('nan')
                         for v in val_loss]
            ax_loss.plot(epochs, clean_val,
                         color=c, linewidth=2.0, linestyle='--',
                         alpha=0.75,
                         label=f'Val Loss ({cfg_name})',
                         zorder=3)

            ax_loss.fill_between(epochs, train_loss, clean_val,
                                  alpha=0.08, color=c,
                                  label='Écart train–val')

        best_epoch = None
        if val_loss and any(v is not None for v in val_loss):
            valid_pairs = [(i, v) for i, v in enumerate(val_loss)
                           if v is not None]
            if valid_pairs:
                best_epoch = min(valid_pairs, key=lambda p: p[1])[0]
        elif val_oa:
            best_epoch = int(np.argmax(val_oa))

        if best_epoch is not None:
            bx = epochs[best_epoch]
            by = train_loss[best_epoch]
            ax_loss.axvline(bx, color=c, linewidth=1.2,
                             linestyle=':', alpha=0.7)
            ax_loss.annotate(
                f'Best\né={bx}',
                xy=(bx, by),
                xytext=(bx + max(len(epochs)*0.03, 1), by),
                fontsize=8, color=c,
                arrowprops=dict(arrowstyle='->', color=c, lw=1.0)
            )

        if val_oa:
            ax_oa = ax_loss.twinx()
            ax_oa.plot(epochs, val_oa,
                       color='gray', linewidth=1.2, linestyle='-.',
                       alpha=0.55, label='Val OA')
            ax_oa.set_ylabel('Val OA', fontsize=9, color='gray')
            ax_oa.tick_params(axis='y', labelcolor='gray', labelsize=8)
            ax_oa.set_ylim(max(0, min(val_oa) - 0.05), 1.05)
            ax_oa.yaxis.set_major_formatter(
                plt.matplotlib.ticker.FormatStrFormatter('%.2f'))

        ax_loss.set_xlabel('Époque', fontsize=10)
        ax_loss.set_ylabel('Loss', fontsize=10)
        ax_loss.set_title(
            f'Configuration : {cfg_name}  '
            f'(n={len(epochs)} époques)',
            fontweight='bold', fontsize=11
        )
        ax_loss.legend(loc='upper right', fontsize=8, framealpha=0.8)
        ax_loss.grid(alpha=0.3, linestyle='--')
        sns.despine(ax=ax_loss)

    ax_recap = fig.add_subplot(n_rows, 1, n_rows)

    for cfg_name in configs:
        h          = histories[cfg_name]
        train_loss = h.get('train_loss', h.get('loss', []))
        val_loss   = h.get('val_loss', [])
        epochs     = list(range(1, len(train_loss) + 1))
        c          = col[cfg_name]

        ax_recap.plot(epochs, train_loss,
                      color=c, linewidth=1.8, linestyle='-',
                      label=f'{cfg_name} — train', zorder=3)

        if val_loss and any(v is not None for v in val_loss):
            clean_val = [v if v is not None else float('nan')
                         for v in val_loss]
            ax_recap.plot(epochs, clean_val,
                          color=c, linewidth=1.8, linestyle='--',
                          alpha=0.65,
                          label=f'{cfg_name} — val', zorder=3)

    ax_recap.set_xlabel('Époque', fontsize=10)
    ax_recap.set_ylabel('Loss', fontsize=10)
    ax_recap.set_title(
        'Comparaison globale — Train Loss (—) et Val Loss (- -) '
        'pour toutes les configurations',
        fontweight='bold', fontsize=11
    )
    ax_recap.legend(loc='upper right', fontsize=8,
                    ncol=2, framealpha=0.8)
    ax_recap.grid(alpha=0.3, linestyle='--')
    sns.despine(ax=ax_recap)

    path = f'{out_dir}/visualizations/loss_curves_p3_{state}.png'
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'  Saved: {path}')