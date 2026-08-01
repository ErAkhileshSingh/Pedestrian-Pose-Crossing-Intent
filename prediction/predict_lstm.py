# predict_lstm.py
import torch
import numpy as np
import matplotlib.pyplot as plt
from model_lstm import TrajectoryLSTM
from data_preprocessing import load_sequences, load_scalers

CKPT_PATH = "prediction_best.pt"
CSV = r"../perception/results/tracks.csv"

# load checkpoint
ckpt = torch.load(CKPT_PATH, map_location="cpu")
args = ckpt.get("args", {}) or {}

model = TrajectoryLSTM(input_size=args.get('input_size', 4),
                       hidden_size=args.get('hidden_size', 128),
                       num_layers=args.get('num_layers', 2),
                       pred_len=args.get('pred_len', 5),
                       bidirectional=args.get('bidirectional', True),
                       dropout=args.get('dropout', 0.2),
                       fc_hidden=args.get('fc_hidden', 64))
model.load_state_dict(ckpt['model_state_dict'])
model.eval()

# scalers
SCALERS_PATH = CKPT_PATH + ".scalers.pkl"
try:
    scalers = load_scalers(SCALERS_PATH)
    print("Scalers loaded.")
except:
    print("Scalers not found.")
    scalers = None

seq_len = args.get('seq_len', 25)
pred_len = args.get('pred_len', 5)

X_raw, y_raw, tids, _ = load_sequences(CSV, seq_len=seq_len, pred_len=pred_len, normalize=False)
X_norm, _, _, _ = load_sequences(CSV, seq_len=seq_len, pred_len=pred_len, normalize=True)

X_tensor = torch.tensor(X_norm)

with torch.no_grad():
    preds_scaled = model(X_tensor).cpu().numpy()  # (N, pred_len, 2)

if scalers and 'y' in scalers:
    pred_flat = preds_scaled.reshape(-1, 2)
    preds_denorm = scalers['y'].inverse_transform(pred_flat).reshape(preds_scaled.shape)
else:
    preds_denorm = preds_scaled

N = min(5, len(X_raw))
for i in range(N):
    past = X_raw[i][:, :2]
    true_f = y_raw[i]
    pred_f = preds_denorm[i]
    tid = tids[i]
    plt.figure()
    plt.plot(past[:,0], past[:,1], 'bo-', label='past')
    plt.plot(true_f[:,0], true_f[:,1], 'go-', label='true future')
    plt.plot(pred_f[:,0], pred_f[:,1], 'ro--', label='pred future')
    plt.legend()
    plt.gca().invert_yaxis()
    plt.title(f"Track ID: {tid} (Sample {i+1})")
    plt.show()
