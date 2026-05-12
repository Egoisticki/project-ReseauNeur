import torch
from config    import CFG, set_seed, ensure_output_dirs
from pipeline_p3 import run_state_p3, CFG_P3


def main():
    set_seed(CFG_P3['SEED'])
    ensure_output_dirs(CFG_P3['OUTPUT_DIR'])

    print("╔══════════════════════════════════════════════════════════╗")
    print("║  MCTNet — PARTIE 3 : HyperTempNet                       ║")
    print("║  Pyramid Multi-Scale + FiLM Conditioning + LTAE         ║")
    print("╚══════════════════════════════════════════════════════════╝")
    print(f"Device  : {torch.device('cuda' if torch.cuda.is_available() else 'cpu')}")
    print(f"d_model : {CFG_P3['D_MODEL']}  |  n_head : {CFG_P3['N_HEAD']}")
    print(f"Epochs  : {CFG_P3['N_EPOCHS']}")

    results_ark = run_state_p3('arkansas',   CFG_P3)
    results_ca  = run_state_p3('california', CFG_P3)
    
    print("\n" + "═" * 70)
    print("  RÉSUMÉ FINAL — ABLATION STUDY PARTIE 3 (HyperTempNet)")
    print("═" * 70)
    print(f"  {'Config':<22} {'ARK OA':>8} {'ARK κ':>7} "
          f"{'CA OA':>8} {'CA κ':>7}")
    print("─" * 60)
    for name in results_ark:
        ark = results_ark[name]
        ca  = results_ca.get(name, {})
        print(f"  {name:<22} {ark['OA']:>8.3f} {ark['Kappa']:>7.3f} "
              f"{ca.get('OA',0):>8.3f} {ca.get('Kappa',0):>7.3f}")
    print("═" * 70)

    best_ark = max(results_ark, key=lambda k: results_ark[k]['Kappa'])
    best_ca  = max(results_ca,  key=lambda k: results_ca[k]['Kappa'])
    print(f"\n  ★ Meilleure config Arkansas  : {best_ark} "
          f"(Kappa={results_ark[best_ark]['Kappa']:.3f})")
    print(f"  ★ Meilleure config California : {best_ca} "
          f"(Kappa={results_ca[best_ca]['Kappa']:.3f})")
    print(f"\n  Tous les fichiers dans : {CFG_P3['OUTPUT_DIR']}/")


if __name__ == '__main__':
    main()
