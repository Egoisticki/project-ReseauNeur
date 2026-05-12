import os, json
import numpy as np
import pandas as pd
import torch

from config import (CFG, STATES, ABLATION_CONFIGS, COV_GROUPS,
                    DEVICE, set_seed, ensure_output_dirs)
from dataset  import (load_state, build_loader, merge_s2_covariates,
                       parse_features, compute_ndvi)
from model    import MCTNet
from training import train_model, evaluate
from visualization import (plot_cov_distributions, plot_cov_heatmap,
                            plot_cov_correlation, plot_cov_boxplots,
                            plot_ablation_bars, plot_ablation_training,
                            plot_ablation_confusion)


def _cov_key_for_config(config_name: str) -> str:

    mapping = {
        'S2_only'    : None,
        'S2_Climate' : 'climate',
        'S2_Soil'    : 'soil',
        'S2_Topo'    : 'topo',
        'S2_All'     : 'all',
    }
    return mapping[config_name]


def _get_cov_array(cov_dict: dict, key, n_samples: int) -> np.ndarray:

    if key is None:
        return None
    return cov_dict[key]

def run_state(state: str, cfg: dict = CFG):
    set_seed(cfg['SEED'])
    out_dir = cfg['OUTPUT_DIR']
    ensure_output_dirs(out_dir)
    info = STATES[state]

    print(f"\n{'='*60}")
    print(f"  MCTNet Partie 2 — {state.upper()}")
    print(f"{'='*60}")

    train_data, val_data, test_data, n_classes = load_state(state, cfg)
    X_tr,  mask_tr,  y_tr,  cov_tr  = train_data
    X_val, mask_val, y_val, cov_val  = val_data
    X_te,  mask_te,  y_te,  cov_te   = test_data

    print(f"\n[{state}] Analyse exploratoire des covariables...")

    df_s2  = pd.read_csv(f"{cfg['DATA_DIR']}/{info['csv_s2']}")
    df_cov = pd.read_csv(f"{cfg['DATA_DIR']}/{info['csv_cov']}")
    df_eda = merge_s2_covariates(df_s2, df_cov)
    df_eda['crop'] = df_eda['label'].map(
        {v: k for k, v in info['label_map'].items()}
    ).map(info['classes'])

    plot_cov_distributions(df_eda, state, out_dir)
    plot_cov_heatmap(df_eda, state, out_dir)
    plot_cov_correlation(df_eda, state, out_dir)
    plot_cov_boxplots(df_eda, state, out_dir)

    print(f"\n[{state}] Ablation Study — 5 configurations...")
    all_results   = {}
    all_histories = {}

    for config_name, cov_cols in ABLATION_CONFIGS.items():
        print(f"\n  --- {config_name} ({len(cov_cols)} covariables) ---")
        set_seed(cfg['SEED'])

        cov_key = _cov_key_for_config(config_name)
        n_cov   = len(cov_cols)

        tr_loader  = build_loader(
            X_tr,  mask_tr,  y_tr,
            _get_cov_array(cov_tr,  cov_key, len(y_tr)),
            cfg['BATCH_SIZE'], shuffle=True)
        val_loader = build_loader(
            X_val, mask_val, y_val,
            _get_cov_array(cov_val, cov_key, len(y_val)),
            cfg['BATCH_SIZE'], shuffle=False)
        te_loader  = build_loader(
            X_te,  mask_te,  y_te,
            _get_cov_array(cov_te,  cov_key, len(y_te)),
            cfg['BATCH_SIZE'], shuffle=False)

        model = MCTNet(
            n_classes=n_classes,
            n_bands=cfg['N_BANDS'],
            n_stages=cfg['N_STAGES'],
            n_head=cfg['N_HEAD'],
            d_model=cfg['D_MODEL'],
            n_cov=n_cov,
        ).to(DEVICE)

        model, history = train_model(model, tr_loader, val_loader,
                                     n_classes, cfg)

        metrics = evaluate(model, te_loader, n_classes)
        print(f"  TEST → OA={metrics['OA']:.3f}  "
              f"Kappa={metrics['Kappa']:.3f}  "
              f"F1={metrics['F1']:.3f}  F1w={metrics['F1w']:.3f}")

        all_results[config_name]   = metrics
        all_histories[config_name] = history

        model_path = f"{out_dir}/models/mctnet_{state}_{config_name}.pt"
        torch.save(model.state_dict(), model_path)

    metrics_json = {
        k: {mk: float(mv) for mk, mv in v.items() if mk != 'cm'}
        for k, v in all_results.items()
    }
    json_path = f"{out_dir}/metrics/ablation_{state}.json"
    with open(json_path, 'w') as f:
        json.dump(metrics_json, f, indent=2)
    print(f"\n  Métriques sauvegardées : {json_path}")

    print(f"\n{'─'*55}")
    print(f"  {'Configuration':<20} {'OA':>7} {'Kappa':>7} "
          f"{'F1':>7} {'F1w':>7}")
    print(f"{'─'*55}")
    for name, m in all_results.items():
        print(f"  {name:<20} {m['OA']:>7.3f} {m['Kappa']:>7.3f} "
              f"{m['F1']:>7.3f} {m['F1w']:>7.3f}")

    print(f"\n[{state}] Génération des visualisations...")
    class_names = list(info['classes'].values())
    plot_ablation_bars(all_results, state, out_dir)
    plot_ablation_training(all_histories, state, out_dir)
    plot_ablation_confusion(all_results, state, class_names, out_dir)

    return all_results
