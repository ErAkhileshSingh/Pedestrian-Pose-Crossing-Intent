# data_preprocessing.py
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import joblib
from collections import defaultdict
import os

def load_sequences(csv_path, seq_len=25, pred_len=5, stride=1, normalize=True, drop_short=True):
    """
    Reads CSV with columns: frame, track_id, cx, cy, W, H
    Returns:
      X: (N, seq_len, 4)      -> [cx, cy, dx, dy]
      y: (N, pred_len, 2)     -> future cx, cy (pred_len steps)
      tids: (N,) -> track_id for each sequence
      scalers: dict of scalers (if normalize True) else None
    """
    df = pd.read_csv(csv_path)
    # Filter out rows where track_id is not a number (e.g. repeated headers)
    df = df[pd.to_numeric(df['track_id'], errors='coerce').notna()]

    # ensure sorted
    df = df.sort_values(['track_id', 'frame']).reset_index(drop=True)

    tracks = defaultdict(list)
    for _, r in df.iterrows():
        tid = int(r['track_id'])
        cx, cy = float(r['cx']), float(r['cy'])
        tracks[tid].append([cx, cy])

    X_list = []
    y_list = []
    tid_list = []

    for tid, seq in tracks.items():
        seq = np.array(seq, dtype=np.float32)
        L = len(seq)
        if drop_short and L < seq_len + pred_len:
            continue
        for start in range(0, L - seq_len - pred_len + 1, stride):
            past = seq[start: start + seq_len]               # (seq_len,2)
            future = seq[start + seq_len: start + seq_len + pred_len]  # (pred_len,2)
            # compute velocities for past (frame-to-frame)
            vel = np.vstack([[0, 0], past[1:] - past[:-1]])   # (seq_len,2)
            feats = np.hstack([past, vel])                   # (seq_len,4)
            X_list.append(feats)
            y_list.append(future)
            tid_list.append(tid)

    if len(X_list) == 0:
        return np.empty((0, seq_len, 4)), np.empty((0, pred_len, 2)), np.empty((0,)), None

    X = np.stack(X_list)  # (N, seq_len, 4)
    y = np.stack(y_list)  # (N, pred_len, 2)
    tids = np.array(tid_list)

    scalers = None
    if normalize:
        N, S, F = X.shape
        X_flat = X.reshape(-1, F)
        y_flat = y.reshape(-1, 2)

        scaler_X = StandardScaler().fit(X_flat)
        scaler_y = StandardScaler().fit(y_flat)

        X_scaled = scaler_X.transform(X_flat).reshape(N, S, F)
        y_scaled = scaler_y.transform(y_flat).reshape(N, pred_len, 2)

        scalers = {'X': scaler_X, 'y': scaler_y}
        return X_scaled.astype(np.float32), y_scaled.astype(np.float32), tids, scalers
    else:
        return X.astype(np.float32), y.astype(np.float32), tids, None

def save_scalers(scalers, path):
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    joblib.dump(scalers, path)

def load_scalers(path):
    return joblib.load(path)
