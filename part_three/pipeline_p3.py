import os
import json
import numpy as np
import torch

from config        import CFG, STATES, ABLATION_CONFIGS, DEVICE, set_seed, ensure_output_dirs
from dataset       import load_state, build_loader
from model_p3      import HyperTempNet
from training_p3   import train_model_p3, evaluate_p3
from visualization_p3 import (
    plot_architecture_diagram,
    plot_comparison_bars,
    plot_training_curves_p3,
    plot_loss_curves_p3,
    plot_confusion_p3,
    plot_per_class_accuracy,
    plot_summary_table,
)

CFG_P3 = {**CFG}
CFG_P3['D_MODEL'] = 16
CFG_P3['N_HEAD']  = 4     

HT_PARAMS = {
    'DROP_PATH'       : 0.1,
    'LABEL_SMOOTHING' : 0.1,
    'PATIENCE'        : 30,
}


def _cov_key_for_config(config_name: str):
    mapping = {
        'S2_only'    : None,
        'S2_Climate' : 'climate',
        'S2_Soil'    : 'soil',
        'S2_Topo'    : 'topo',
        'S2_All'     : 'all',
    }
    return mapping[config_name]


def _get_cov_array(cov_dict, key):
    if key is None:
        return None
    return cov_dict[key]


def _load_p2_results(state: str, cfg: dict) -> dict:

    path = f"{cfg['OUTPUT_DIR']}/metrics/ablation_{state}.json"
    if os.path.exists(path):
        with open(path) as f:
            data = json.load(f)
        print(f"  [P3] Métriques P2 chargées depuis {path}")
        return data
    print(f"  [P3] ⚠ Pas de métriques P2 trouvées à {path} — "
          f"comparaison partielle uniquement.")
    return {}


def run_state_p3(state: str, cfg: dict = CFG_P3) -> dict:
  
    set_seed(cfg['SEED'])
    out_dir = cfg['OUTPUT_DIR']
    ensure_output_dirs(out_dir)
    info = STATES[state]

    print(f"\n{'='*60}")
    print(f"  HyperTempNet Partie 3 — {state.upper()}")
    print(f"{'='*60}")

    train_data, val_data, test_data, n_classes = load_state(state, cfg)
    X_tr,  mask_tr,  y_tr,  cov_tr  = train_data
    X_val, mask_val, y_val, cov_val  = val_data
    X_te,  mask_te,  y_te,  cov_te  = test_data

    results_p2 = _load_p2_results(state, cfg)

    print(f"\n[{state}] Génération du schéma architectural...")
    plot_architecture_diagram(out_dir)

    print(f"\n[{state}] Ablation Study HyperTempNet — 5 configurations...")
    all_results_p3   = {}
    all_histories_p3 = {}

    for config_name, cov_cols in ABLATION_CONFIGS.items():
        print(f"\n  --- HyperTempNet | {config_name} "
              f"({len(cov_cols)} covariables) ---")
        set_seed(cfg['SEED'])

        cov_key = _cov_key_for_config(config_name)
        n_cov   = len(cov_cols)
        tr_loader  = build_loader(
            X_tr,  mask_tr,  y_tr,
            _get_cov_array(cov_tr,  cov_key),
            cfg['BATCH_SIZE'], shuffle=True)
        val_loader = build_loader(
            X_val, mask_val, y_val,
            _get_cov_array(cov_val, cov_key),
            cfg['BATCH_SIZE'], shuffle=False)
        te_loader  = build_loader(
            X_te,  mask_te,  y_te,
            _get_cov_array(cov_te,  cov_key),
            cfg['BATCH_SIZE'], shuffle=False)

        model = HyperTempNet(
            n_classes = n_classes,
            n_bands   = cfg['N_BANDS'],
            n_stages  = cfg['N_STAGES'],
            n_head    = cfg['N_HEAD'],
            d_model   = cfg['D_MODEL'],
            n_cov     = n_cov,
            drop_path = HT_PARAMS['DROP_PATH'],
        ).to(DEVICE)

        n_params = model.count_parameters()
        print(f"  Paramètres entraînables : {n_params:,}")

        model, history = train_model_p3(
            model, tr_loader, val_loader, n_classes, cfg,
            patience        = HT_PARAMS['PATIENCE'],
            label_smoothing = HT_PARAMS['LABEL_SMOOTHING'],
        )

        metrics = evaluate_p3(model, te_loader, n_classes,
                              criterion=None)   
        print(f"  TEST → OA={metrics['OA']:.3f}  "
              f"Kappa={metrics['Kappa']:.3f}  "
              f"F1={metrics['F1']:.3f}  F1w={metrics['F1w']:.3f}")

        all_results_p3[config_name]   = metrics
        all_histories_p3[config_name] = history
        model_path = (f"{out_dir}/models/"
                      f"hypertempnet_{state}_{config_name}.pt")
        torch.save(model.state_dict(), model_path)

    def _to_json_val(v):

        if v is None:
            return None
        if hasattr(v, 'tolist'):        
            return v.tolist()
        try:
            return float(v)
        except (TypeError, ValueError):
            return None                

    metrics_json = {}
    for k, v in all_results_p3.items():
        metrics_json[k] = {
            mk: _to_json_val(mv)
            for mk, mv in v.items()
            if mk != 'cm'              
        }
    json_path = f"{out_dir}/metrics/ablation_p3_{state}.json"
    with open(json_path, 'w') as f:
        json.dump(metrics_json, f, indent=2)
    print(f"\n  Métriques P3 sauvegardées : {json_path}")
    print(f"\n{'─'*60}")
    print(f"  {'Configuration':<22} {'OA':>7} {'Kappa':>7} "
          f"{'F1':>7} {'F1w':>7}")
    print(f"{'─'*60}")
    for name, m in all_results_p3.items():
        delta = ''
        if name in results_p2:
            d = m['Kappa'] - results_p2[name].get('Kappa', 0)
            delta = f"  (Δκ P2: {d:+.3f})"
        print(f"  {name:<22} {m['OA']:>7.3f} {m['Kappa']:>7.3f} "
              f"{m['F1']:>7.3f} {m['F1w']:>7.3f}{delta}")

    best_p3 = max(all_results_p3, key=lambda k: all_results_p3[k]['Kappa'])
    print(f"\n  ★ Meilleure config P3 : {best_p3}  "
          f"(Kappa={all_results_p3[best_p3]['Kappa']:.3f})")
    if results_p2:
        best_p2_k = max(results_p2.values(),
                        key=lambda v: v.get('Kappa', 0)).get('Kappa', 0)
        gain = all_results_p3[best_p3]['Kappa'] - best_p2_k
        print(f"  Gain vs MCTNet P2 best : Δκ = {gain:+.3f}")

    print(f"\n[{state}] Génération des visualisations P3...")
    class_names = list(info['classes'].values())

    plot_comparison_bars(all_results_p3, results_p2, state, out_dir)
    plot_training_curves_p3(all_histories_p3, state, out_dir)
    plot_loss_curves_p3(all_histories_p3, state, out_dir)
    plot_confusion_p3(all_results_p3, results_p2, state, class_names, out_dir)
    plot_per_class_accuracy(all_results_p3, results_p2, state, class_names, out_dir)
    plot_summary_table(all_results_p3, results_p2, state, out_dir)

    return all_results_p3
