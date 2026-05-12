import json
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from sklearn.neighbors import BallTree

from config import CFG, STATES, COV_ALL, COV_GROUPS

def _extract_coords(geo_str: str):
    try:
        g = json.loads(geo_str)
        return g['coordinates'][0], g['coordinates'][1]
    except Exception:
        return np.nan, np.nan


def merge_s2_covariates(df_s2: pd.DataFrame,
                         df_cov: pd.DataFrame,
                         tolerance_m: float = 2000) -> pd.DataFrame:
    df_s2  = df_s2.copy().reset_index(drop=True)
    df_cov = df_cov.copy().reset_index(drop=True)

    coords_s2  = df_s2['.geo'].apply(lambda x: pd.Series(_extract_coords(x)))
    coords_cov = df_cov['.geo'].apply(lambda x: pd.Series(_extract_coords(x)))
    df_s2[['lon_s2',  'lat_s2']]  = coords_s2
    df_cov[['lon_cov','lat_cov']] = coords_cov

    cov_rad = np.radians(df_cov[['lat_cov','lon_cov']].values)
    s2_rad  = np.radians(df_s2[['lat_s2', 'lon_s2']].values)

    tree = BallTree(cov_rad, metric='haversine')
    dist_rad, idx = tree.query(s2_rad, k=1)
    dist_m = dist_rad.flatten() * 6_371_000

    matched_cov = df_cov.iloc[idx.flatten()][COV_ALL].reset_index(drop=True)

    too_far = dist_m > tolerance_m
    matched_cov.loc[too_far] = np.nan
    if too_far.sum() > 0:
        print(f"  [merge] {too_far.sum()} points hors tolérance ({tolerance_m}m) → NaN")
    for col in COV_ALL:
        if matched_cov[col].isna().any():
            matched_cov[col] = matched_cov[col].fillna(matched_cov[col].median())

    return pd.concat([df_s2, matched_cov], axis=1)

BANDS = ['Blue','Green','Red','RE1','RE2','RE3','NIR','RE4','SWIR1','SWIR2']


def parse_features(df: pd.DataFrame, state: str, cfg: dict):
    n_t = cfg['N_TIMESTEPS']
    n_b = cfg['N_BANDS']

    spectral_cols = [f'{b}_{t}' for t in range(n_t) for b in BANDS]
    mask_cols     = [f'mask_{t}' for t in range(n_t)]

    X   = df[spectral_cols].values.reshape(-1, n_t, n_b).astype(np.float32)
    msk = df[mask_cols].values.astype(np.float32)

    lmap   = STATES[state]['label_map']
    labels = np.array([lmap[l] for l in df['label'].values])

    X = _normalize_spectral(X)

    cov_dict = {}
    for grp_name, cols in {**COV_GROUPS, 'all': COV_ALL}.items():
        arr = df[cols].values.astype(np.float32)
        mu  = arr.mean(axis=0, keepdims=True)
        std = arr.std(axis=0,  keepdims=True) + 1e-8
        cov_dict[grp_name] = (arr - mu) / std

    return X, msk, labels, cov_dict


def _normalize_spectral(X: np.ndarray) -> np.ndarray:
    for c in range(X.shape[2]):
        channel = X[:, :, c]
        valid   = channel[channel != 0]
        if len(valid) == 0:
            continue
        mn, mx = valid.min(), valid.max()
        if mx > mn:
            X[:, :, c] = np.where(channel != 0, (channel - mn) / (mx - mn), 0.0)
    return X


def compute_ndvi(X: np.ndarray) -> np.ndarray:
    red = X[:, :, 2]
    nir = X[:, :, 6]
    denom = nir + red
    denom = np.where(denom == 0, 1e-8, denom)
    return (nir - red) / denom

def stratified_split(X, mask, labels, cov_dict, cfg):
    rng = np.random.default_rng(cfg['SEED'])
    tr_idx, val_idx, te_idx = [], [], []

    for cls in np.unique(labels):
        idx = np.where(labels == cls)[0]
        rng.shuffle(idx)
        n_tv = min(cfg['N_PER_CLASS_TV'], len(idx))
        n_tr = int(n_tv * cfg['TRAIN_RATIO'])
        tr_idx.extend(idx[:n_tr])
        val_idx.extend(idx[n_tr:n_tv])
        te_idx.extend(idx[n_tv:])

    def _gather(idxs):
        i = np.array(idxs)
        return (X[i], mask[i], labels[i],
                {k: v[i] for k, v in cov_dict.items()})

    return _gather(tr_idx), _gather(val_idx), _gather(te_idx)

class CropDataset(Dataset):
    def __init__(self, X: np.ndarray, mask: np.ndarray,
                 labels: np.ndarray, cov: np.ndarray = None):
        self.X      = torch.tensor(X,      dtype=torch.float32)
        self.mask   = torch.tensor(mask,   dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.long)
        self.cov    = (torch.tensor(cov, dtype=torch.float32)
                       if cov is not None
                       else torch.zeros(len(labels), 1))

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.X[idx], self.mask[idx], self.labels[idx], self.cov[idx]


def build_loader(X, mask, labels, cov, batch_size, shuffle):
    from torch.utils.data import DataLoader
    ds = CropDataset(X, mask, labels, cov)
    return DataLoader(ds, batch_size=batch_size,
                      shuffle=shuffle, drop_last=False)

def load_state(state: str, cfg: dict):
    info = STATES[state]
    data_dir = cfg['DATA_DIR']

    print(f"\n[{state}] Chargement des données...")
    df_s2  = pd.read_csv(f"{data_dir}/{info['csv_s2']}")
    df_cov = pd.read_csv(f"{data_dir}/{info['csv_cov']}")

    print(f"[{state}] Fusion spatiale Sentinel-2 ↔ covariables...")
    df = merge_s2_covariates(df_s2, df_cov)

    print(f"[{state}] Extraction des features...")
    X, mask, labels, cov_dict = parse_features(df, state, cfg)

    print(f"[{state}] Split train/val/test...")
    train_data, val_data, test_data = stratified_split(X, mask, labels, cov_dict, cfg)

    n_tr  = len(train_data[0])
    n_val = len(val_data[0])
    n_te  = len(test_data[0])
    print(f"[{state}] Train={n_tr}  Val={n_val}  Test={n_te}")

    return train_data, val_data, test_data, info['n_classes']
