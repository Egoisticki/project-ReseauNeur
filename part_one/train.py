import argparse
import os
import time
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score
import config
from dataset import get_dataloaders
from model import MCTNet


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--region", default="arkansas",
                   choices=list(config.REGIONS.keys()))
    return p.parse_args()


@torch.no_grad()
def evaluate(model, loader, criterion, device, use_amp):
    model.eval()
    total_loss, preds, labels = 0.0, [], []
    for X, mask, y in loader:
        X, mask, y_dev = X.to(device), mask.to(device), y.to(device)
        if use_amp:
            with torch.amp.autocast("cuda"):
                logits = model(X, mask)
                loss   = criterion(logits, y_dev)
        else:
            logits = model(X, mask)
            loss   = criterion(logits, y_dev)
        total_loss += loss.item() * len(y)
        preds.extend(logits.argmax(1).cpu().numpy())
        labels.extend(y.numpy())
    n  = len(labels)
    oa = accuracy_score(labels, preds)
    f1 = f1_score(labels, preds, average="macro", zero_division=0)
    return total_loss / n, oa, f1


def main():
    args   = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = config.USE_AMP and device.type == "cuda"

    torch.manual_seed(config.RANDOM_SEED)
    np.random.seed(config.RANDOM_SEED)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(config.RANDOM_SEED)
        torch.backends.cudnn.benchmark = True

    cfg = config.REGIONS[args.region]

    print(f"\n{'═'*55}")
    print(f"  MCTNet — PAPER EXACT — {args.region.upper()}")
    print(f"  n_stage={cfg['n_stage']}  n_head={cfg['n_head']}  "
          f"kernel={cfg['kernel_size']}  lr={cfg['lr']}")
    print(f"  batch={config.BATCH_SIZE}  epochs={config.N_EPOCHS}")
    if device.type == "cuda":
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
    print(f"{'═'*55}\n")

    loaders, class_names = get_dataloaders(args.region)
    n_classes = len(class_names)
    print(f"Classes ({n_classes}): {class_names}\n")

    model = MCTNet(n_classes=n_classes, region_key=args.region).to(device)
    print(f"Parameters: {model.count_parameters():,}  (paper: 55,059)\n")

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp) if use_amp else None

    save_path = os.path.join(config.OUTPUT_DIR, f"mctnet_{args.region}.pt")
    best_val_oa = 0.0
    history = {"train_loss": [], "val_loss": [], "val_oa": [], "val_f1": []}

    for epoch in range(1, config.N_EPOCHS + 1):
        model.train()
        t0 = time.time()
        train_loss = 0.0

        for X, mask, y in loaders["train"]:
            X, mask, y = X.to(device), mask.to(device), y.to(device)
            optimizer.zero_grad(set_to_none=True)

            if use_amp:
                with torch.amp.autocast("cuda"):
                    logits = model(X, mask)
                    loss   = criterion(logits, y)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                logits = model(X, mask)
                loss   = criterion(logits, y)
                loss.backward()
                optimizer.step()

            train_loss += loss.item() * len(y)

        train_loss /= len(loaders["train"].dataset)
        val_loss, val_oa, val_f1 = evaluate(
            model, loaders["val"], criterion, device, use_amp
        )

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_oa"].append(val_oa)
        history["val_f1"].append(val_f1)

        if epoch == 1 or epoch % 20 == 0 or epoch == config.N_EPOCHS:
            elapsed = time.time() - t0
            print(f"Ep {epoch:3d}/{config.N_EPOCHS} | "
                  f"train_loss {train_loss:.4f} | "
                  f"val_oa {val_oa:.4f}  val_f1 {val_f1:.4f} | "
                  f"{elapsed:.1f}s")

        if val_oa > best_val_oa:
            best_val_oa = val_oa
            torch.save({
                "epoch":       epoch,
                "model_state": model.state_dict(),
                "val_oa":      val_oa,
                "val_f1":      val_f1,
                "class_names": class_names,
                "region":      args.region,
                "history":     history,
            }, save_path)

    print(f"\nBest val OA : {best_val_oa:.4f}")
    print(f"Checkpoint  : {save_path}")
    np.save(os.path.join(config.OUTPUT_DIR,
                         f"history_{args.region}.npy"), history)


if __name__ == "__main__":
    main()