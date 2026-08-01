# train_lstm.py  (replace your existing file)
import os
import argparse
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from tqdm import tqdm
import joblib
from model_lstm import TrajectoryLSTM
from data_preprocessing import load_sequences, save_scalers

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def metrics(pred, target):
    mse = torch.mean((pred - target) ** 2).item()
    mae = torch.mean(torch.abs(pred - target)).item()
    return mse, mae

def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    print("Using device:", device)

    X, y, _, scalers = load_sequences(args.csv, seq_len=args.seq_len, pred_len=args.pred_len,
                                      stride=args.stride, normalize=args.normalize)

    print("Dataset shapes X,y:", X.shape, y.shape)
    if X.shape[0] == 0:
        raise ValueError("No sequences found. Check CSV & parameters.")

    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=args.val_split, random_state=args.seed)

    train_ds = TensorDataset(torch.tensor(X_train), torch.tensor(y_train))
    val_ds = TensorDataset(torch.tensor(X_val), torch.tensor(y_val))

    train_dl = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=False)
    val_dl = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, drop_last=False)

    model = TrajectoryLSTM(input_size=X.shape[2],
                           hidden_size=args.hidden_size,
                           num_layers=args.num_layers,
                           pred_len=args.pred_len,
                           bidirectional=args.bidirectional,
                           dropout=args.dropout,
                           fc_hidden=args.fc_hidden).to(device)

    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5, verbose=True)

    best_val = float('inf')
    epochs_no_improve = 0

    for epoch in range(1, args.epochs + 1):
        model.train()
        train_losses = []
        pbar = tqdm(train_dl, desc=f"Epoch {epoch}/{args.epochs} - train", leave=False)
        for xb, yb in pbar:
            xb = xb.to(device)
            yb = yb.to(device)
            optimizer.zero_grad()
            out = model(xb)  # (batch, pred_len, 2)
            loss = criterion(out, yb)
            loss.backward()
            optimizer.step()
            mse, mae = metrics(out, yb)
            train_losses.append(mse)
            pbar.set_postfix({'mse': float(np.mean(train_losses))})

        # Validation
        model.eval()
        val_losses = []
        with torch.no_grad():
            for xb, yb in val_dl:
                xb = xb.to(device)
                yb = yb.to(device)
                out = model(xb)
                mse, _ = metrics(out, yb)
                val_losses.append(mse)

        train_mse = float(np.mean(train_losses))
        val_mse = float(np.mean(val_losses))

        print(f"Epoch {epoch} Train MSE {train_mse:.6f} | Val MSE {val_mse:.6f}")

        scheduler.step(val_mse)

        # Early stopping & checkpointing
        if val_mse < best_val - args.min_delta:
            best_val = val_mse
            epochs_no_improve = 0
            ckpt_path = args.checkpoint or "prediction_best.pt"
            torch.save({
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'args': vars(args)
            }, ckpt_path)
            # save scalers for inference
            if scalers:
                save_scalers(scalers, (ckpt_path + ".scalers.pkl"))
            print(f"Saved best model to {ckpt_path} (Val MSE: {best_val:.6f})")
        else:
            epochs_no_improve += 1
            if epochs_no_improve >= args.early_stopping:
                print(f"Early stopping: no improvement for {epochs_no_improve} epochs.")
                break

    print("Training finished.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=str, default=r"F:\New folder\Zeninthra Internship\PedestrianAwareNav\Approach1\perception\results\tracks.csv")
    parser.add_argument("--seq_len", type=int, default=25)
    parser.add_argument("--pred_len", type=int, default=5)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--normalize", action="store_true", default=True)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--weight_decay", type=float, default=1e-5)
    parser.add_argument("--hidden_size", type=int, default=128)
    parser.add_argument("--num_layers", type=int, default=2)
    parser.add_argument("--fc_hidden", type=int, default=64)
    parser.add_argument("--bidirectional", action="store_true", default=True)
    parser.add_argument("--dropout", type=float, default=0.2)
    parser.add_argument("--val_split", type=float, default=0.2)
    parser.add_argument("--early_stopping", type=int, default=10)
    parser.add_argument("--min_delta", type=float, default=1e-5)
    parser.add_argument("--checkpoint", type=str, default="prediction_best.pt")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true", help="Force CPU even if CUDA available")
    args = parser.parse_args()

    set_seed(args.seed)
    train(args)
