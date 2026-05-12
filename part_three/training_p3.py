import copy
import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (accuracy_score, cohen_kappa_score,
                              f1_score, confusion_matrix,
                              precision_score, recall_score)
from config  import DEVICE, CFG
from model_p3 import HyperTempNet, LabelSmoothingCrossEntropy

def train_epoch_p3(model: HyperTempNet, loader,
                   optimizer, criterion, scheduler,
                   clip_norm: float = 1.0):
    model.train()
    total_loss, correct, n = 0.0, 0, 0

    for X, mask, y, cov in loader:
        X, mask, y = X.to(DEVICE), mask.to(DEVICE), y.to(DEVICE)
        cov_in = cov.to(DEVICE) if model.n_cov > 0 else None

        optimizer.zero_grad()
        out  = model(X, mask, cov_in)
        loss = criterion(out, y)
        loss.backward()

        torch.nn.utils.clip_grad_norm_(model.parameters(), clip_norm)
        optimizer.step()
        scheduler.step()  

        total_loss += loss.item() * len(y)
        correct    += (out.argmax(1) == y).sum().item()
        n          += len(y)

    return total_loss / n, correct / n

@torch.no_grad()
def evaluate_p3(model: HyperTempNet, loader, n_classes: int,
                criterion=None) -> dict:

    model.eval()
    all_preds, all_labels = [], []
    total_loss, n = 0.0, 0

    for X, mask, y, cov in loader:
        X, mask, y_dev = X.to(DEVICE), mask.to(DEVICE), y.to(DEVICE)
        cov_in = cov.to(DEVICE) if model.n_cov > 0 else None
        logits = model(X, mask, cov_in)

        if criterion is not None:
            loss = criterion(logits, y_dev)
            total_loss += loss.item() * len(y)
            n          += len(y)

        pred = logits.argmax(1).cpu().numpy()
        all_preds.extend(pred)
        all_labels.extend(y.numpy())

    oa    = accuracy_score(all_labels, all_preds)
    kappa = cohen_kappa_score(all_labels, all_preds)
    f1    = f1_score(all_labels, all_preds, average='macro',
                     zero_division=0)
    f1w   = f1_score(all_labels, all_preds, average='weighted',
                     zero_division=0)
    cm    = confusion_matrix(all_labels, all_preds)

    pa = recall_score(all_labels, all_preds, average=None,
                      zero_division=0, labels=list(range(n_classes)))
    ua = precision_score(all_labels, all_preds, average=None,
                         zero_division=0, labels=list(range(n_classes)))

    val_loss = (total_loss / n) if (criterion is not None and n > 0) else None

    return {
        'OA': oa, 'Kappa': kappa, 'F1': f1, 'F1w': f1w,
        'cm': cm, 'PA': pa, 'UA': ua,
        'loss': val_loss,
    }


def train_model_p3(model: HyperTempNet,
                   tr_loader, val_loader,
                   n_classes: int,
                   cfg: dict = CFG,
                   patience: int = 30,
                   label_smoothing: float = 0.1) -> tuple:

    all_labels = []
    for _, _, y, _ in tr_loader:
        all_labels.extend(y.numpy())
    counts  = np.bincount(all_labels, minlength=n_classes).astype(float)
    weights = torch.tensor(1.0 / (counts + 1e-8),
                           dtype=torch.float32).to(DEVICE)

    criterion = LabelSmoothingCrossEntropy(
        n_classes=n_classes,
        smoothing=label_smoothing,
        weight=weights,
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg['LR'],
        weight_decay=cfg['WEIGHT_DECAY'],
        betas=(0.9, 0.999),
    )

    n_steps = cfg['N_EPOCHS'] * len(tr_loader)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=cfg['LR'],
        total_steps=n_steps,
        pct_start=0.1,          
        anneal_strategy='cos',
    )

    history = {
        'train_loss': [], 'val_loss': [],  
        'acc': [],
        'val_oa': [], 'val_kappa': [],
        'f1': [], 'f1_weighted': [],
        'lr': [],
    }
    best_kappa     = -1.0
    best_state     = None
    patience_count = 0

    for epoch in range(cfg['N_EPOCHS']):
        loss, acc = train_epoch_p3(model, tr_loader,
                                   optimizer, criterion, scheduler)
        val_m = evaluate_p3(model, val_loader, n_classes,
                            criterion=criterion)
        current_lr = optimizer.param_groups[0]['lr']

        history['train_loss'].append(loss)
        history['val_loss'].append(val_m['loss'])
        history['acc'].append(acc)
        history['val_oa'].append(val_m['OA'])
        history['val_kappa'].append(val_m['Kappa'])
        history['f1'].append(val_m['F1'])
        history['f1_weighted'].append(val_m['F1w'])
        history['lr'].append(current_lr)

        if val_m['Kappa'] > best_kappa:
            best_kappa     = val_m['Kappa']
            best_state     = copy.deepcopy(model.state_dict())
            patience_count = 0
        else:
            patience_count += 1

        if (epoch + 1) % 50 == 0:
            print(f"    Epoch {epoch+1:>3}/{cfg['N_EPOCHS']}  "
                  f"train_loss={loss:.4f}  val_loss={val_m['loss']:.4f}  "
                  f"acc={acc:.3f}  val_kappa={val_m['Kappa']:.3f}  "
                  f"lr={current_lr:.2e}  patience={patience_count}/{patience}")

        if patience_count >= patience:
            print(f"    Early stopping à l'époque {epoch+1} "
                  f"(best_kappa={best_kappa:.4f})")
            break

    model.load_state_dict(best_state)
    print(f"    → Meilleur val_kappa : {best_kappa:.4f}")
    return model, history
