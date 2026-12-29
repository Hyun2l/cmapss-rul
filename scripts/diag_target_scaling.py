"""LSTM 학습 실패 진단: 타깃을 왜 rul_cap으로 나눠 학습하는가.

실행: python scripts/diag_target_scaling.py
원본 RUL(평균 약 81)을 그대로 타깃으로 쓰면 LSTM이 입력과 무관한 상수를 낸다(예측 std = 0). 출력은 0 근처에서
시작하는데 Adam은 한 스텝에 약 lr만큼만 움직여 81까지 오래 걸리고, 그동안 은닉 상태가 포화되기 때문이다.
출력 bias만 평균으로 맞춰도(B) 학습되는 것이 원인이 출력 크기라는 증거다.
"""
import time

import numpy as np
import torch
import torch.nn as nn

from cmapss.config import load_config
from cmapss.evaluate import rmse
from cmapss.features import prepare
from cmapss.lstm import RULLSTM

cfg = load_config()
CAP = float(cfg["preprocess"]["rul_cap"])
SEED = cfg["preprocess"]["seed"]

d = prepare(cfg, cfg["dataset"], SEED)
X, Xv = d.X_tr, d.X_va
y, yv = d.y_tr.astype(np.float32), d.y_va.astype(np.float32)


def run(tag, scale=1.0, init_bias=None):
    torch.manual_seed(SEED)
    m = RULLSTM(X.shape[2])
    if init_bias is not None:
        with torch.no_grad():
            m.head.bias.fill_(init_bias)
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    lossf = nn.MSELoss()
    dl = torch.utils.data.DataLoader(
        torch.utils.data.TensorDataset(torch.tensor(X, dtype=torch.float32), torch.tensor(y / scale)),
        batch_size=256, shuffle=True, generator=torch.Generator().manual_seed(SEED))
    t0 = time.time()
    m.train()
    for _ in range(8):
        for xb, yb in dl:
            opt.zero_grad()
            lossf(m(xb), yb).backward()
            opt.step()
    m.eval()
    with torch.no_grad():
        p = m(torch.tensor(Xv, dtype=torch.float32)).numpy() * scale
    print(f"  {tag:<34} val RMSE={rmse(yv, p):6.2f}  예측 평균={p.mean():6.2f}  예측 std={p.std():6.2f}"
          f"  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    print(f"[기준] 정답 평균={y.mean():.2f}, val 정답 std={yv.std():.2f}"
          f"  →  평균으로 전부 예측하면 val RMSE≈{yv.std():.2f}\n")
    print("각 설정 8 epoch:")
    run("A. 원본 타깃", scale=1.0)
    run("B. 원본 타깃 + 출력 bias=평균", scale=1.0, init_bias=float(y.mean()))
    run(f"C. 타깃/{CAP:.0f}", scale=CAP)
    print("\nA: 예측 std≈0, 예측 평균이 정답 평균(약 81)보다 한참 낮다 → 출력이 아직 정답 크기에 못 미침.")
    print("B: 출력 시작점만 맞춰도 학습된다 → 원인은 '출력 크기 불일치'.")
