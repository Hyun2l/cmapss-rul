"""RandomForest vs LSTM 결과가 seed 하나의 우연이 아닌지 확인 (seed 0~4).

실행: python scripts/seed_stability.py   (CPU 약 4분)
test 지표는 정답 RUL을 rul_cap으로 자른 기준.
"""
import numpy as np

from cmapss.config import load_config
from cmapss.evaluate import rmse
from cmapss.features import prepare
from cmapss.lstm import predict, train_lstm
from cmapss.models import sequences_to_tabular, train_random_forest

cfg = load_config()
RUL_CAP = cfg["preprocess"]["rul_cap"]
d = prepare(cfg, cfg["dataset"], cfg["preprocess"]["seed"])       # 분할은 고정하고 모델 seed만 바꾼다
Xtr_tab, Xva_tab, Xte_tab = map(sequences_to_tabular, (d.X_tr, d.X_va, d.X_te))

scores = {"RandomForest": [], "LSTM": []}
for seed in range(5):
    rf = train_random_forest(Xtr_tab, d.y_tr, seed=seed)
    rf_val, rf_test = rmse(d.y_va, rf.predict(Xva_tab)), rmse(d.y_cap, rf.predict(Xte_tab))
    lstm, _ = train_lstm(d.X_tr, d.y_tr, d.X_va, d.y_va, seed=seed, y_scale=float(RUL_CAP), verbose=False)
    lstm_val, lstm_test = rmse(d.y_va, predict(lstm, d.X_va)), rmse(d.y_cap, predict(lstm, d.X_te))
    scores["RandomForest"].append((rf_val, rf_test))
    scores["LSTM"].append((lstm_val, lstm_test))
    print(f"seed {seed}  RF val/test={rf_val:.2f}/{rf_test:.2f}  LSTM val/test={lstm_val:.2f}/{lstm_test:.2f}", flush=True)

print()
for name, s in scores.items():
    s = np.array(s)
    print(f"{name:<13} val {s[:, 0].mean():.2f} ± {s[:, 0].std():.2f}   test {s[:, 1].mean():.2f} ± {s[:, 1].std():.2f}")
