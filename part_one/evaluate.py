import argparse
import os
import numpy as np
import torch
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, cohen_kappa_score,
    f1_score, confusion_matrix, classification_report,
)

import config
from dataset import get_dataloaders
from model import MCTNet


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--region", default="arkansas",
                   choices=list(config.REGIONS.keys()))
    return p.parse_args()


@torch.no_grad()
def predict(model, loader, device, use_amp):
    model.eval()
    all_preds, all_labels = [], []
    for X, mask, y in loader:
        X, mask = X.to(device), mask.to(device)
        if use_amp:
            with torch.amp.autocast("cuda"):
                logits = model(X, mask)
        else:
            logits = model(X, mask)
        all_preds.extend(logits.argmax(1).cpu().numpy())
        all_labels.extend(y.numpy())
    return np.array(all_labels), np.array(all_preds)


def plot_confusion_matrix(cm, class_names, region, save_dir):
    cm_norm = cm.astype(float) / cm.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(
        figsize=(len(class_names) + 2, len(class_names) + 1)
    )
    sns.heatmap(
        cm_norm, annot=True, fmt=".3f", cmap="Blues",
        xticklabels=class_names, yticklabels=class_names,
        linewidths=0.5, linecolor="white",
        vmin=0, vmax=1, ax=ax
    )
    ax.set_xlabel("Predicted label", fontsize=11)
    ax.set_ylabel("True label",      fontsize=11)
    ax.set_title(f"MCTNet — {region.capitalize()}", fontsize=12, pad=10)
    plt.tight_layout()
    path = os.path.join(save_dir, f"confusion_matrix_{region}.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Confusion matrix → {path}")


def plot_training_curves(history, region, save_dir):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(history["train_loss"], label="Train")
    axes[0].plot(history["val_loss"],   label="Val")
    axes[0].set_xlabel("Epoch"); axes[0].set_ylabel("Loss")
    axes[0].set_title(f"Loss — {region}")
    axes[0].legend(); axes[0].grid(alpha=0.3)

    axes[1].plot(history["val_oa"],  label="Val OA")
    axes[1].plot(history["val_f1"],  label="Val macro-F1")
    axes[1].set_xlabel("Epoch"); axes[1].set_ylabel("Score")
    axes[1].set_title(f"Validation metrics — {region}")
    axes[1].legend(); axes[1].grid(alpha=0.3)

    plt.tight_layout()
    path = os.path.join(save_dir, f"training_curves_{region}.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Training curves  → {path}")


def main():
    args   = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = config.USE_AMP and device.type == "cuda"

    ckpt_path = os.path.join(config.OUTPUT_DIR, f"mctnet_{args.region}.pt")
    if not os.path.exists(ckpt_path):
        raise FileNotFoundError(
            f"No checkpoint at {ckpt_path} — run train.py first."
        )

    ckpt        = torch.load(ckpt_path, map_location=device)
    class_names = ckpt["class_names"]
    n_classes   = len(class_names)

    print(f"\nLoaded checkpoint (epoch {ckpt['epoch']}, "
          f"val OA {ckpt['val_oa']:.4f})")

    model = MCTNet(n_classes=n_classes, region_key=args.region).to(device)
    model.load_state_dict(ckpt["model_state"])

    loaders, _ = get_dataloaders(args.region)
    y_true, y_pred = predict(model, loaders["test"], device, use_amp)

    oa    = accuracy_score(y_true, y_pred)
    kappa = cohen_kappa_score(y_true, y_pred)
    f1    = f1_score(y_true, y_pred, average="macro", zero_division=0)

    paper = {"arkansas":   (0.968, 0.951, 0.933),
             "california": (0.852, 0.806, 0.829)}
    ref   = paper.get(args.region, (None, None, None))

    print(f"\n{'═'*55}")
    print(f"  REGION  : {args.region.upper()}")
    print(f"{'─'*55}")
    print(f"  OA      : {oa:.4f}   paper: {ref[0]}")
    print(f"  Kappa   : {kappa:.4f}   paper: {ref[1]}")
    print(f"  macro F1: {f1:.4f}   paper: {ref[2]}")
    print(f"{'─'*55}")
    print(f"\nPer-class report:")
    print(classification_report(y_true, y_pred,
                                 target_names=class_names,
                                 digits=3, zero_division=0))
    print(f"{'═'*55}\n")

    cm = confusion_matrix(y_true, y_pred)
    plot_confusion_matrix(cm, class_names, args.region, config.OUTPUT_DIR)

    if ckpt.get("history"):
        plot_training_curves(ckpt["history"], args.region, config.OUTPUT_DIR)

    out = os.path.join(config.OUTPUT_DIR, f"results_{args.region}.txt")
    with open(out, "w") as f:
        f.write(f"Region  : {args.region}\n")
        f.write(f"Epoch   : {ckpt['epoch']}\n")
        f.write(f"OA      : {oa:.4f}  (paper: {ref[0]})\n")
        f.write(f"Kappa   : {kappa:.4f}  (paper: {ref[1]})\n")
        f.write(f"macro F1: {f1:.4f}  (paper: {ref[2]})\n\n")
        f.write(classification_report(y_true, y_pred,
                                       target_names=class_names,
                                       digits=3, zero_division=0))
    print(f"Results → {out}")


if __name__ == "__main__":
    main()