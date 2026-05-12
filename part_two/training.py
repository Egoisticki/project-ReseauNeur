import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (accuracy_score, cohen_kappa_score,
                              f1_score, confusion_matrix)

from config import DEVICE, CFG
from model import MCTNet

def train_epoch(model: MCTNet, loader, optimizer, criterion):
    model.train()
    total_loss, correct, n = 0.0, 0, 0

    for X, mask, y, cov in loader:
        X, mask, y = X.to(DEVICE), mask.to(DEVICE), y.to(DEVICE)
        cov = cov.to(DEVICE) if model.n_cov > 0 else None

        optimizer.zero_grad()
        out  = model(X, mask, cov)
        loss = criterion(out, y)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * len(y)
        correct    += (out.argmax(1) == y).sum().item()
        n          += len(y)

    return total_loss / n, correct / n

@torch.no_grad()
def evaluate(model: MCTNet, loader, n_classes: int) -> dict:

    model.eval()
    all_preds, all_labels = [], []

    for X, mask, y, cov in loader:
        X, mask = X.to(DEVICE), mask.to(DEVICE)
        cov  = cov.to(DEVICE) if model.n_cov > 0 else None
        pred = model(X, mask, cov).argmax(1).cpu().numpy()
        all_preds.extend(pred)
        all_labels.extend(y.numpy())

    oa    = accuracy_score(all_labels, all_preds)
    kappa = cohen_kappa_score(all_labels, all_preds)
    f1    = f1_score(all_labels, all_preds, average='macro',    zero_division=0)
    f1w   = f1_score(all_labels, all_preds, average='weighted', zero_division=0)
    cm    = confusion_matrix(all_labels, all_preds)

    return {'OA': oa, 'Kappa': kappa, 'F1': f1, 'F1w': f1w, 'cm': cm}


def train_model(model: MCTNet, tr_loader, val_loader,
                n_classes: int, cfg: dict = CFG):

    all_labels = []
    for _, _, y, _ in tr_loader:
        all_labels.extend(y.numpy())
    counts  = np.bincount(all_labels, minlength=n_classes).astype(float)
    weights = torch.tensor(1.0 / (counts + 1e-8),
                           dtype=torch.float32).to(DEVICE)

    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = torch.optim.Adam(model.parameters(),
                                 lr=cfg['LR'],
                                 weight_decay=cfg['WEIGHT_DECAY'])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                    optimizer, T_max=cfg['N_EPOCHS'])

    history    = {'loss': [], 'acc': [], 'val_oa': [],
                  'val_kappa': [], 'f1': [], 'f1_weighted': []}
    best_kappa = -1.0
    best_state = None

    for epoch in range(cfg['N_EPOCHS']):
        loss, acc = train_epoch(model, tr_loader, optimizer, criterion)
        val_m     = evaluate(model, val_loader, n_classes)
        scheduler.step()

        history['loss'].append(loss)
        history['acc'].append(acc)
        history['val_oa'].append(val_m['OA'])
        history['val_kappa'].append(val_m['Kappa'])
        history['f1'].append(val_m['F1'])
        history['f1_weighted'].append(val_m['F1w'])

        if val_m['Kappa'] > best_kappa:
            best_kappa = val_m['Kappa']
            best_state = {k: v.cpu().clone()
                          for k, v in model.state_dict().items()}

        if (epoch + 1) % 50 == 0:
            print(f"    Epoch {epoch+1:>3}/{cfg['N_EPOCHS']}  "
                  f"loss={loss:.4f}  acc={acc:.3f}  "
                  f"val_kappa={val_m['Kappa']:.3f}")

    model.load_state_dict(best_state)
    print(f"    → Meilleur val_kappa : {best_kappa:.4f}")
    return model, history
