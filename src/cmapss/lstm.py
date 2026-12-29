"""LSTM RUL 예측, 시퀀스 모델 공용 학습 루프, MC Dropout 불확실성."""
import numpy as np
import torch
import torch.nn as nn


class RULLSTM(nn.Module):
    """LSTM + dropout + 선형 헤드. 마지막 시점의 은닉 상태만 쓴다."""

    def __init__(self, n_features: int, hidden: int = 64, layers: int = 2, dropout: float = 0.3):
        super().__init__()
        self.lstm = nn.LSTM(n_features, hidden, num_layers=layers, batch_first=True, dropout=dropout)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden, 1)

    def forward(self, x):                        # x: (N, window, F)
        out, _ = self.lstm(x)
        return self.head(self.drop(out[:, -1, :])).squeeze(-1)


def train_lstm(X_tr, y_tr, X_val, y_val, *, dropout=0.2, seed=42, **fit_args):
    torch.manual_seed(seed)                      # 가중치 초기화 전에 고정
    model = RULLSTM(X_tr.shape[2], dropout=dropout)
    return fit_sequence_model(model, X_tr, y_tr, X_val, y_val, seed=seed, **fit_args)


def fit_sequence_model(model, X_tr, y_tr, X_val, y_val, *, lr=3e-3, batch=256, max_epochs=60,
                       patience=8, seed=42, y_scale=125.0, verbose=True):
    """val RMSE로 early stopping하고 가장 좋았던 가중치를 되돌린다 (LSTM, CNN 공용).

    타깃을 y_scale로 나눠 학습한다. 원래 크기(평균 약 81)로 두면 출력이 입력과 무관한 상수가 된다
    (scripts/diag_target_scaling.py).
    """
    model.y_scale = y_scale
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    lossf = nn.MSELoss()
    train_set = torch.utils.data.TensorDataset(torch.tensor(X_tr, dtype=torch.float32),
                                               torch.tensor(y_tr / y_scale, dtype=torch.float32))
    loader = torch.utils.data.DataLoader(train_set, batch_size=batch, shuffle=True,
                                         generator=torch.Generator().manual_seed(seed))
    Xv = torch.tensor(X_val, dtype=torch.float32)
    yv = torch.tensor(y_val, dtype=torch.float32)

    best, best_state, bad = float("inf"), None, 0
    for ep in range(1, max_epochs + 1):
        model.train()
        for xb, yb in loader:
            opt.zero_grad()
            lossf(model(xb), yb).backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            v = float(torch.sqrt(((model(Xv) * y_scale - yv) ** 2).mean()))
        if v < best - 1e-4:
            best, best_state, bad = v, {k: t.clone() for k, t in model.state_dict().items()}, 0
        else:
            bad += 1
        if verbose and (ep % 5 == 0 or ep == 1):
            print(f"  epoch {ep:>2}  val RMSE = {v:.3f}")
        if bad >= patience:
            if verbose:
                print(f"  early stopping at epoch {ep} (best val RMSE {best:.3f})")
            break

    model.load_state_dict(best_state)
    return model, {"best_val_rmse": best, "epochs_run": ep}


@torch.no_grad()
def predict(model, X):
    model.eval()
    return model(torch.tensor(X, dtype=torch.float32)).numpy() * model.y_scale


@torch.no_grad()
def mc_dropout_predict(model, X, n_samples: int = 100, seed: int = 42):
    """추론 때도 dropout을 켜고 n_samples번 예측한다. 평균이 예측값, 표준편차가 불확실성."""
    torch.manual_seed(seed)
    model.train()                                # dropout을 켜 둔다
    xb = torch.tensor(X, dtype=torch.float32)
    samples = np.stack([model(xb).numpy() * model.y_scale for _ in range(n_samples)])
    return samples.mean(0), samples.std(0)
