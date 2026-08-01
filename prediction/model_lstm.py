import torch
import torch.nn as nn

class TrajectoryLSTM(nn.Module):
    def __init__(self, input_size=4, hidden_size=128, num_layers=2, pred_len=1,
                 bidirectional=True, dropout=0.2, fc_hidden=64):
        super().__init__()
        self.pred_len = pred_len
        self.bidirectional = bidirectional
        self.num_directions = 2 if bidirectional else 1
        self.hidden_size = hidden_size

        self.lstm = nn.LSTM(input_size=input_size,
                            hidden_size=hidden_size,
                            num_layers=num_layers,
                            batch_first=True,
                            dropout=dropout if num_layers > 1 else 0.0,
                            bidirectional=bidirectional)

        self.fc = nn.Sequential(
            nn.Linear(hidden_size * self.num_directions, fc_hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(fc_hidden, pred_len * 2)  # predict x,y for each future step
        )

    def forward(self, x):
        # x: (batch, seq_len, input_size)
        out, _ = self.lstm(x)              # out: (batch, seq_len, hidden * num_directions)
        last = out[:, -1, :]               # (batch, hidden * num_directions)
        out = self.fc(last)                # (batch, pred_len*2)
        out = out.view(-1, self.pred_len, 2)
        return out
