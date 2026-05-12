import argparse
import os
import glob
import numpy as np
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, cohen_kappa_score,
    f1_score, confusion_matrix, classification_report,
)

try:
    from torch.amp import autocast
    _AMP_DEVICE = "cuda"
except ImportError:
    from torch.cuda.amp import autocast
    _AMP_DEVICE = None

import config
from dataset import get_dataloaders
from model import MCTNet

def parse_args():
    p = argparse.ArgumentParser(
        description="Evaluate MCTNet (Partie 3 : covariables individuelles)"
    )
    p.add_argument("--region",        default="arkansas",
                   choices=list(config.REGIONS.keys()))
    p.add_argument("--ensemble",      action="store_true",
                   help="Moyenner les prédictions de tous les checkpoints trouvés")
    p.add_argument("--no-tta",        action="store_true",
                   help="Désactiver le test-time augmentation")
    p.add_argument("--tta-runs",      type=int, default=config.N_TTA_RUNS)
    p.add_argument("--ablation-tag",  type=str, default=None,
                   help="Filtrer les checkpoints par tag d'ablation. "
                        "Si None, tous les checkpoints de la région sont utilisés.")
    return p.parse_args()


def get_checkpoints(region, ensemble=False, ablation_tag=None):
    if ablation_tag:
        pattern = os.path.join(
            config.OUTPUT_DIR, f"best_{region}_{ablation_tag}_seed*.pt"
        )
    else:
        pattern = os.path.join(config.OUTPUT_DIR, f"best_{region}_*.pt")

    paths = sorted(glob.glob(pattern))

    if not paths:
        p = os.path.join(config.OUTPUT_DIR, f"best_{region}.pt")
        if os.path.exists(p):
            paths = [p]

    if not paths:
        tag_msg = f" (tag='{ablation_tag}')" if ablation_tag else ""
        raise FileNotFoundError(
            f"Aucun checkpoint trouvé pour '{region}'{tag_msg}. "
            f"Lancez d'abord train.py."
        )

    if not ensemble:
        paths = [paths[0]]

    return paths


def load_model(ckpt_path, device):

    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)

    n_classes = len(ckpt["class_names"])
    n_bands   = ckpt.get("n_bands", config.N_BANDS_S2)

    model = MCTNet(n_classes=n_classes, n_bands=n_bands).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model, ckpt

def predict_proba(model, loader, device, use_tta=True, n_tta=8):
    all_probs, all_labels = [], []

    model.eval()
    with torch.no_grad():
        for X, mask, y in loader:
            X, mask = X.to(device), mask.to(device)
            with autocast(
                *([_AMP_DEVICE] if _AMP_DEVICE else []),
                enabled=config.USE_AMP,
            ):
                logits = model(X, mask)
            probs = torch.softmax(logits, dim=-1).cpu().numpy()
            all_probs.append(probs)
            all_labels.extend(y.numpy())

    probs_det = np.concatenate(all_probs, axis=0)

    if not use_tta or n_tta == 0:
        return probs_det, np.array(all_labels)

    tta_stack = [probs_det]
    for _ in range(n_tta - 1):
        run_probs = []
        model.train()
        with torch.no_grad():
            for X, mask, y in loader:
                X, mask = X.to(device), mask.to(device)
                with autocast(
                    *([_AMP_DEVICE] if _AMP_DEVICE else []),
                    enabled=config.USE_AMP,
                ):
                    logits = model(X, mask)
                run_probs.append(torch.softmax(logits, dim=-1).cpu().numpy())
        tta_stack.append(np.concatenate(run_probs, axis=0))

    return np.mean(tta_stack, axis=0), np.array(all_labels)


def plot_confusion_matrix(cm, class_names, region, tag, save_dir):
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(len(class_names) + 2, len(class_names) + 1))
    sns.heatmap(
        cm_norm, annot=True, fmt=".3f", cmap="Blues",
        xticklabels=class_names, yticklabels=class_names,
        linewidths=0.5, linecolor="white", vmin=0, vmax=1, ax=ax,
    )
    ax.set_xlabel("Predicted label", fontsize=11)
    ax.set_ylabel("True label",      fontsize=11)
    ax.set_title(f"MCTNet {tag} — {region.capitalize()}", fontsize=12, pad=10)
    plt.tight_layout()
    path = os.path.join(save_dir, f"confusion_matrix_{region}_{tag}.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Matrice de confusion → {path}")


def plot_training_curves(history, region, seed, ablation_tag, save_dir):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(history["train_loss"], label="Train loss")
    axes[0].plot(history["val_loss"],   label="Val loss")
    axes[0].set_title(f"Loss — {region} {ablation_tag} seed {seed}")
    axes[0].legend(); axes[0].grid(alpha=0.3)

    axes[1].plot(history["val_oa"],  label="Val OA")
    axes[1].plot(history["val_f1"],  label="Val macro-F1")
    axes[1].set_title(f"Val metrics — {region} {ablation_tag} seed {seed}")
    axes[1].legend(); axes[1].grid(alpha=0.3)

    plt.tight_layout()
    path = os.path.join(
        save_dir, f"curves_{region}_{ablation_tag}_seed{seed}.png"
    )
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Courbes d'entraînement → {path}")


def main():
    args    = parse_args()
    device  = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_tta = not args.no_tta

    ckpt_paths = get_checkpoints(
        args.region,
        ensemble=args.ensemble,
        ablation_tag=args.ablation_tag,
    )
    print(f"\nCheckpoints : {len(ckpt_paths)}  |  TTA : {'on' if use_tta else 'off'} "
          f"({args.tta_runs} runs)\n")

    first_model, first_ckpt = load_model(ckpt_paths[0], device)
    class_names  = first_ckpt["class_names"]
    n_classes    = len(class_names)

    cov_mask     = first_ckpt.get("cov_mask",     None)
    use_climate  = first_ckpt.get("use_climate",  True)
    use_soil     = first_ckpt.get("use_soil",     True)
    use_topo     = first_ckpt.get("use_topo",     True)
    ablation_tag = first_ckpt.get("ablation_tag", "S2+Clim+Soil+Topo")
    n_bands      = first_ckpt.get("n_bands",      config.N_BANDS_S2)

    print(f"n_bands      : {n_bands}")
    print(f"Ablation tag : {ablation_tag}")
    if cov_mask is not None:
        print(f"cov_mask     : {[int(b) for b in cov_mask]}")
    print(f"Classes      : {class_names}\n")

    if first_ckpt.get("history"):
        plot_training_curves(
            first_ckpt["history"],
            args.region,
            first_ckpt.get("seed", 42),
            ablation_tag,
            config.OUTPUT_DIR,
        )

    loaders, _ = get_dataloaders(
        args.region,
        use_climate=use_climate,
        use_soil=use_soil,
        use_topo=use_topo,
        cov_mask=cov_mask,         
    )

    ensemble_probs = None
    labels_arr     = None

    for i, path in enumerate(ckpt_paths):
        print(f"  Prédiction avec {os.path.basename(path)} …")
        model, ckpt = load_model(path, device)
        probs, labels = predict_proba(
            model, loaders["test"], device,
            use_tta=use_tta, n_tta=args.tta_runs,
        )
        ensemble_probs = probs if ensemble_probs is None else ensemble_probs + probs
        labels_arr = labels

    ensemble_probs /= len(ckpt_paths)
    y_pred = ensemble_probs.argmax(axis=1)
    y_true = labels_arr

    oa    = accuracy_score(y_true, y_pred)
    kappa = cohen_kappa_score(y_true, y_pred)
    f1    = f1_score(y_true, y_pred, average="macro", zero_division=0)

    mode_tag = (
        f"ensemble{len(ckpt_paths)}_{ablation_tag}"
        + ("_tta" if use_tta else "")
    )

    print(f"\n{'═'*60}")
    print(f"  RÉGION   : {args.region.upper()}")
    print(f"  MODE     : {mode_tag}")
    print(f"  BANDES   : {n_bands}  ({ablation_tag})")
    print(f"{'─'*60}")
    print(f"  OA       : {oa:.4f}")
    print(f"  Kappa    : {kappa:.4f}")
    print(f"  macro F1 : {f1:.4f}")
    print(f"{'─'*60}")
    print(f"\nRapport par classe :")
    print(
        classification_report(
            y_true, y_pred,
            target_names=class_names,
            digits=4, zero_division=0,
        )
    )
    print(f"{'═'*60}")

    cm = confusion_matrix(y_true, y_pred)
    plot_confusion_matrix(cm, class_names, args.region, mode_tag, config.OUTPUT_DIR)

    out_path = os.path.join(
        config.OUTPUT_DIR, f"results_{args.region}_{mode_tag}.txt"
    )
    with open(out_path, "w") as fout:
        fout.write(f"Région       : {args.region}\n")
        fout.write(f"Mode         : {mode_tag}\n")
        fout.write(f"n_bands      : {n_bands}\n")
        fout.write(f"Ablation tag : {ablation_tag}\n")
        if cov_mask is not None:
            fout.write(f"cov_mask     : {[int(b) for b in cov_mask]}\n")
        fout.write(f"OA           : {oa:.4f}\n")
        fout.write(f"Kappa        : {kappa:.4f}\n")
        fout.write(f"macro F1     : {f1:.4f}\n\n")
        fout.write(
            classification_report(
                y_true, y_pred,
                target_names=class_names,
                digits=4, zero_division=0,
            )
        )
    print(f"\nRésultats sauvegardés → {out_path}")


if __name__ == "__main__":
    main()
