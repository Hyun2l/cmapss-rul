"""1D-CNN RUL 예측 (Li et al., 2018 DCNN 계열). 학습 루프는 LSTM과 같다."""
import torch
import torch.nn as nn

from cmapss.lstm import fit_sequence_model


class RULCNN(nn.Module):
    """시간축 합성곱 + flatten. 윈도우 안의 위치(마지막 시점이 가장 중요)를 살리려고 global pooling을 쓰지 않는다."""

    def __init__(self, n_features: int, window: int, channels=(32, 64, 64), kernel: int = 5,
                 hidden: int = 64, dropout: float = 0.2):
        super().__init__()
        layers, c_in = [], n_features
        for c in channels:
            layers += [nn.Conv1d(c_in, c, kernel, padding=kernel // 2), nn.ReLU()]
            c_in = c
        self.conv = nn.Sequential(*layers)
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(dropout),
                                  nn.Linear(c_in * window, hidden), nn.ReLU(), nn.Linear(hidden, 1))

    def forward(self, x):                        # x: (N, window, F)
        return self.head(self.conv(x.transpose(1, 2))).squeeze(-1)


def train_cnn(X_tr, y_tr, X_val, y_val, *, lr=1e-3, seed=42, **fit_args):
    torch.manual_seed(seed)                      # 가중치 초기화 전에 고정
    model = RULCNN(X_tr.shape[2], X_tr.shape[1])
    return fit_sequence_model(model, X_tr, y_tr, X_val, y_val, lr=lr, seed=seed, **fit_args)
