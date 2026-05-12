import json
from config import CFG, ABLATION_CONFIGS, set_seed, ensure_output_dirs
from pipeline import run_state


def main():
    set_seed(CFG['SEED'])
    ensure_output_dirs(CFG['OUTPUT_DIR'])

    print("╔══════════════════════════════════════════════════════╗")
    print("║  MCTNet — PARTIE 2 : Covariables Environnementales  ║")
    print("╚══════════════════════════════════════════════════════╝")
    print(f"Device    : {__import__('torch').device('cuda' if __import__('torch').cuda.is_available() else 'cpu')}")
    print(f"Configs   : {list(ABLATION_CONFIGS.keys())}")
    print(f"Epochs    : {CFG['N_EPOCHS']}")

    results_ark = run_state('arkansas',   CFG)
    results_ca  = run_state('california', CFG)

    print("\n" + "═" * 65)
    print("  RÉSUMÉ FINAL — ABLATION STUDY PARTIE 2")
    print("═" * 65)
    print(f"  {'Config':<20} {'ARK OA':>8} {'ARK κ':>7} "
          f"{'CA OA':>8} {'CA κ':>7}")
    print("─" * 55)
    for name in ABLATION_CONFIGS:
        ark = results_ark[name]
        ca  = results_ca[name]
        delta_oa  = ca['OA']    - ark['OA']
        delta_kap = ca['Kappa'] - ark['Kappa']
        print(f"  {name:<20} {ark['OA']:>8.3f} {ark['Kappa']:>7.3f} "
              f"{ca['OA']:>8.3f} {ca['Kappa']:>7.3f}")
    print("═" * 65)

    best_ark = max(results_ark, key=lambda k: results_ark[k]['Kappa'])
    best_ca  = max(results_ca,  key=lambda k: results_ca[k]['Kappa'])
    print(f"\n  Meilleure config Arkansas  : {best_ark}"
          f"  (Kappa={results_ark[best_ark]['Kappa']:.3f})")
    print(f"  Meilleure config California: {best_ca}"
          f"  (Kappa={results_ca[best_ca]['Kappa']:.3f})")
    print(f"\n  Tous les fichiers dans : {CFG['OUTPUT_DIR']}/")


if __name__ == '__main__':
    main()
