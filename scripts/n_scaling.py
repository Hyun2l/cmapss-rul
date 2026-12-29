"""test 엔진 수 n에 따라 1·2등 RMSE 차이의 흔들림이 1/sqrt(n)으로 줄어드는지 실측 (delta method 검증).

실행: python scripts/n_scaling.py [--subsets FD002 FD004] [--draws 4000]
train 엔진을 2-fold로 나눠 각 엔진에 '그 엔진을 안 본 모델'의 예측을 만든다. 엔진마다 test처럼
20개 지점에서 잘라 마지막 윈도우를 예측해 두고, n대를 비복원으로 뽑아(엔진당 자른 지점 하나) RMSE 차이를 잰다.
비교: 실측 표준편차 vs delta method SE(뽑을 때마다 계산한 값의 평균).
유한모집단 보정 sqrt((N-n)/(N-1))도 함께 기록하지만, 자르는 지점을 매번 새로 뽑으므로 모집단이 사실상 무한이라 적용되지 않는다.
"""
import argparse
import json

import numpy as np
import torch

from cmapss.config import load_config
from cmapss.data import FEATURE_COLS
from cmapss.evaluate import rmse
from cmapss.features import apply_regime_scaler, create_sequences, fit_regime_scaler, load_subset
from cmapss.lstm import predict, train_lstm
from cmapss.models import sequences_to_tabular, train_hist_gb, train_random_forest
from cmapss.protocol import delta_rmse_diff, truncated_windows

CUTS = 20


def oof_predictions(subset, cfg, seed=0):
    """그 엔진을 안 본 모델의 예측 (out-of-fold). 반환: 정답 (N, CUTS), {모델: 예측 (N, CUTS)}"""
    cap, window = cfg["preprocess"]["rul_cap"], cfg["preprocess"]["window_size"]
    df = load_subset(cfg, subset)[0]
    units = np.random.default_rng(seed).permutation(df.unit.unique())
    half = len(units) // 2
    folds = []
    for k, (held, rest) in enumerate([(units[:half], units[half:]), (units[half:], units[:half])]):
        tr, ho = df[df.unit.isin(rest)], df[df.unit.isin(held)]
        sc = fit_regime_scaler(tr, FEATURE_COLS)
        tr, ho = apply_regime_scaler(tr, sc, FEATURE_COLS), apply_regime_scaler(ho, sc, FEATURE_COLS)
        X_tr, y_tr = create_sequences(tr, FEATURE_COLS, window)
        X_ho, y_ho = truncated_windows(ho, FEATURE_COLS, window, CUTS, np.random.default_rng(100 + k))
        tab_tr, tab_ho = sequences_to_tabular(X_tr), sequences_to_tabular(X_ho)
        # LSTM early stopping용 val: train fold 엔진의 20% (held-out fold는 쓰지 않는다)
        tu = np.random.default_rng(seed).permutation(tr.unit.unique())
        in_val = tr.unit.isin(tu[:len(tu) // 5])
        net, _ = train_lstm(*create_sequences(tr[~in_val], FEATURE_COLS, window),
                            *create_sequences(tr[in_val], FEATURE_COLS, window),
                            seed=seed, y_scale=float(cap), verbose=False)
        folds.append({"y": y_ho,
                      "HistGB": train_hist_gb(tab_tr, y_tr, seed=seed).predict(tab_ho),
                      "RandomForest": train_random_forest(tab_tr, y_tr, seed=seed).predict(tab_ho),
                      "LSTM": predict(net, X_ho)})
    # truncated_windows는 엔진 번호 순서로 돌려주므로, 두 fold를 붙인 뒤 다시 번호순으로 놓는다
    order = np.argsort(np.concatenate([np.sort(units[:half]), np.sort(units[half:])]))
    out = {name: np.concatenate([f[name] for f in folds]).reshape(-1, CUTS)[order] for name in folds[0]}
    return out.pop("y"), out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subsets", nargs="+", default=["FD002", "FD004"])
    ap.add_argument("--draws", type=int, default=4000)
    ap.add_argument("--threads", type=int, default=3)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    cfg = load_config()
    out = cfg["paths"]["results_dir"] / "n_scaling"
    out.mkdir(parents=True, exist_ok=True)
    result = {}
    for subset in args.subsets:
        Y, P = oof_predictions(subset, cfg)
        N = len(Y)
        np.savez_compressed(out / f"{subset}_oof.npz", y=Y, **P)
        overall = {m: rmse(Y.ravel(), p.ravel()) for m, p in P.items()}
        rng = np.random.default_rng(0)
        result[subset] = {"N_engines": N, "overall_rmse": {m: round(v, 2) for m, v in overall.items()}, "pairs": {}}
        for a, b in [("HistGB", "RandomForest"), ("HistGB", "LSTM"), ("RandomForest", "LSTM")]:
            rows = []
            for n in [n for n in (25, 50, 75, 100, 150, 200) if n < N]:
                diffs, ses = [], []
                for _ in range(args.draws):
                    eng = rng.choice(N, n, replace=False)
                    cut = rng.integers(0, CUTS, n)
                    y, pa, pb = Y[eng, cut], P[a][eng, cut], P[b][eng, cut]
                    r = delta_rmse_diff(y, pa, pb)
                    diffs.append(r["diff"]); ses.append(r["se"])
                fpc = np.sqrt((N - n) / (N - 1))
                rows.append({"n": n, "empirical_sd": round(float(np.std(diffs)), 4),
                             "delta_se": round(float(np.mean(ses)), 4), "delta_se_fpc": round(float(np.mean(ses) * fpc), 4),
                             "mean_diff": round(float(np.mean(diffs)), 3)})
            ns, sd = np.array([r["n"] for r in rows]), np.array([r["empirical_sd"] for r in rows])
            ses = np.array([r["delta_se"] for r in rows])
            slope = float(np.polyfit(np.log(ns), np.log(ses), 1)[0])   # delta SE의 n 의존성 (기대 -0.5)
            result[subset]["pairs"][f"{a} vs {b}"] = {"rows": rows, "loglog_slope_delta_se": round(slope, 3),
                                                     "sd_over_fpc_se_median": round(float(np.median(
                                                         sd / np.array([r["delta_se_fpc"] for r in rows]))), 3)}
        json.dump(result, open(out / "summary.json", "w"), indent=2)
        print(subset, json.dumps(result[subset]), flush=True)


if __name__ == "__main__":
    main()
