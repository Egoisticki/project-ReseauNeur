import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader

import config


PAPER_COUNTS = {
    "arkansas": {
        "Soybeans": 4677,
        "Rice":     2423,
        "Corn":     1522,
        "Cotton":    762,
        "Others":    616,
    },
    "california": {
        "Grapes":     2054,
        "Rice":       2037,
        "Alfalfa":     974,
        "Almonds":     783,
        "Pistachios":  640,
        "Others":     3512,
    },
}


def _spectral_columns():
    return [f"{b}_{t}"
            for t in range(config.N_TIMESTEPS)
            for b in config.BAND_NAMES]


def _mask_columns():
    return [f"mask_{t}" for t in range(config.N_TIMESTEPS)]


def load_csv(region_key: str) -> pd.DataFrame:
    cfg  = config.REGIONS[region_key]
    path = os.path.join(config.DATA_DIR, cfg["csv_s2"])
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"CSV not found: {path}\n"
            f"Expected Part-2-format file at {os.path.abspath(path)}"
        )
    print(f"[dataset] Reading {path} …", flush=True)
    df = pd.read_csv(path)
    print(f"[dataset] {len(df):,} rows loaded.")
    return df


def csv_to_arrays(df: pd.DataFrame, region_key: str):
    cfg       = config.REGIONS[region_key]
    label_map = cfg["label_map"]          

    spec_cols = _spectral_columns()       
    mask_cols = _mask_columns()           

    missing_cols = [c for c in spec_cols + mask_cols if c not in df.columns]
    if missing_cols:
        raise ValueError(
            f"CSV is missing {len(missing_cols)} expected columns. "
            f"First few: {missing_cols[:6]}"
        )
    if "label" not in df.columns:
        raise ValueError("CSV has no 'label' column.")

    df = df.copy()
    df["class_name"] = df["label"].map(label_map)
    unknown = df["class_name"].isna().sum()
    if unknown:
        print(f"  [dataset] {unknown:,} rows with unmapped label codes → dropped.")
    df = df.dropna(subset=["class_name"]).reset_index(drop=True)
    raw_spec = df[spec_cols].values.astype(np.float32)  
    if raw_spec.max() > 10.0:
        raw_spec = raw_spec / 10_000.0

    N = len(df)
    T, B = config.N_TIMESTEPS, config.N_BANDS
    X_all    = raw_spec.reshape(N, T, B)
    mask_all = df[mask_cols].values.astype(np.float32)   

    class_X    = {}
    class_mask = {}
    for cname in df["class_name"].unique():
        sel = df["class_name"] == cname
        class_X[cname]    = X_all[sel.values]
        class_mask[cname] = mask_all[sel.values]

    for cname, arr in class_X.items():
        miss = class_mask[cname].mean()
        print(f"  [{cname:<15}] total available: {len(arr):,}  "
              f"(missing rate {miss:.1%})")

    return class_X, class_mask


def subsample_to_paper_counts(region_key, class_X, class_mask, rng):
    target_counts = PAPER_COUNTS[region_key]
    X_out, mask_out = {}, {}

    print(f"\n[subsample] Matching paper Table 2 counts for {region_key}:")
    for cname, target in target_counts.items():
        if cname not in class_X:
            print(f"  WARNING: class '{cname}' not found in CSV — skipping")
            continue
        available = len(class_X[cname])
        n = min(available, target)
        if available < target:
            print(f"  WARNING: {cname}: need {target:,} but only "
                  f"{available:,} available — using all {available:,}")
        idx = rng.choice(available, n, replace=False)
        X_out[cname]    = class_X[cname][idx]
        mask_out[cname] = class_mask[cname][idx]
        print(f"  {cname:<15} target={target:>5,}  "
              f"available={available:>7,}  sampled={n:>5,}")

    return X_out, mask_out


def assemble(region_key, class_X, class_mask):
    
    class_names = config.REGIONS[region_key]["class_names"]

    X_list, mask_list, y_list = [], [], []
    for idx, cname in enumerate(class_names):
        if cname not in class_X:
            continue
        n = len(class_X[cname])
        X_list.append(class_X[cname])
        mask_list.append(class_mask[cname])
        y_list.append(np.full(n, idx, dtype=np.int64))

    X    = np.concatenate(X_list,    axis=0)
    mask = np.concatenate(mask_list, axis=0)
    y    = np.concatenate(y_list,    axis=0)
    return X, mask, y, class_names


def split_dataset(X, y, mask, class_names, rng):
    n_train = config.N_TRAIN_PER_CLASS   
    n_val   = config.N_VAL_PER_CLASS     

    train_idx, val_idx, test_idx = [], [], []
    for cls_idx, cname in enumerate(class_names):
        idx = np.where(y == cls_idx)[0]
        rng.shuffle(idx)
        train_idx.extend(idx[:n_train].tolist())
        val_idx.extend(  idx[n_train : n_train + n_val].tolist())
        test_idx.extend( idx[n_train + n_val :].tolist())

    splits = {
        "train": np.array(train_idx),
        "val":   np.array(val_idx),
        "test":  np.array(test_idx),
    }

    print(f"\n[split] Per-class: {n_train} train / {n_val} val / rest test")
    total = len(y)
    for cls_idx, cname in enumerate(class_names):
        n_total = int((y == cls_idx).sum())
        print(f"  {cname:<15} total={n_total:>5,}  "
              f"train={n_train}  val={n_val}  "
              f"test={n_total - n_train - n_val:>5,}")
    print(f"\n  Total  train : {len(train_idx):,}")
    print(f"  Total  val   : {len(val_idx):,}")
    print(f"  Total  test  : {len(test_idx):,}")

    return splits


def build_dataset(region_key, seed=config.RANDOM_SEED):
    rng = np.random.default_rng(seed)

    print(f"\n{'─'*55}")
    print(f"[dataset] {region_key.upper()}  (CSV source)")
    print(f"{'─'*55}")

    df                  = load_csv(region_key)
    class_X, class_mask = csv_to_arrays(df, region_key)

    class_X, class_mask = subsample_to_paper_counts(
        region_key, class_X, class_mask, rng
    )

    X, mask, y, class_names = assemble(region_key, class_X, class_mask)

    total = len(y)
    print(f"\n[dataset] Final class distribution:")
    for i, cname in enumerate(class_names):
        n    = int((y == i).sum())
        miss = float(mask[y == i].mean())
        print(f"  [{i}] {cname:<15} {n:>5,}  ({n/total:.1%})  "
              f"missing={miss:.1%}")
    print(f"  Total  : {total:,}")
    print(f"  Missing: {mask.mean():.1%}")

    splits = split_dataset(X, y, mask, class_names, rng)

    return X, mask, y, class_names, splits


class CropDataset(Dataset):
    def __init__(self, X, mask, y, indices):
        self.X    = torch.from_numpy(X[indices])
        self.mask = torch.from_numpy(mask[indices])
        self.y    = torch.from_numpy(y[indices]).long()

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        return self.X[idx], self.mask[idx], self.y[idx]


def get_dataloaders(region_key, seed=config.RANDOM_SEED):
    X, mask, y, class_names, splits = build_dataset(region_key, seed)

    pin = config.PIN_MEMORY and torch.cuda.is_available()
    nw  = config.NUM_WORKERS if os.name != "nt" else 0

    loaders = {}
    for split, indices in splits.items():
        ds = CropDataset(X, mask, y, indices)
        loaders[split] = DataLoader(
            ds,
            batch_size  = config.BATCH_SIZE,
            shuffle     = (split == "train"),
            num_workers = nw,
            pin_memory  = pin,
        )
    return loaders, class_names
