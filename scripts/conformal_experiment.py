"""Conformal 예측 구간: coverage 보장이 test에서도 성립하는가, RUL 구간별로 고르게 덮는가.

실행:
  python scripts/conformal_experiment.py --subsets FD001 --seeds 1 --quick   # 동작 확인
  python scripts/conformal_experiment.py --subsets FD001 FD002 FD003 FD004 --seeds 5

각 (서브셋, seed)마다 train 엔진을 엔진 단위로 학습 60% / 검증 15% / calibration 25%로 나눈다.
  - 학습: HistGB와 LSTM (판정 실험과 같은 전처리: 센서 14개, 윈도우 30, RUL cap 125)
  - 검증: LSTM early stopping, HistGB 오차 모델(|잔차|를 예측) 학습
  - calibration: test와 같은 방식으로 엔진마다 임의 지점에서 잘라 마지막 윈도우 하나 → 점수
    (모든 슬라이딩 윈도우를 쓰면 초기 수명 구간이 과대 대표되고 같은 엔진의 점수끼리 상관이 있어
     test 점과 교환 가능하지 않다)
방법: split(고정 폭), normalized(HistGB: 오차 모델, LSTM: MC Dropout 표준편차), MC Dropout 정규 근사.
자르는 지점을 다시 뽑아(엔진당 하나, 500회) calibration만 바꿨을 때 test coverage가 얼마나 흔들리는지도 잰다.
"""
import argparse
import json
import time

import numpy as np
import torch
from sklearn.ensemble import HistGradientBoostingRegressor

from cmapss.config import load_config
from cmapss.conformal import binned_coverage, conformal_quantile, coverage_spread, interval
from cmapss.data import FEATURE_COLS
from cmapss.evaluate import coverage, rmse
from cmapss.features import (apply_regime_scaler, create_sequences, create_test_sequences,
                             fit_regime_scaler, last_window, load_subset)
from cmapss.lstm import mc_dropout_predict, predict, train_lstm
from cmapss.models import sequences_to_tabular, train_hist_gb
from cmapss.protocol import truncated_windows

ALPHAS = (0.1, 0.2)
Z = {0.1: 1.6449, 0.2: 1.2816}          # MC Dropout 정규 근사 구간
N_CUTS, N_REDRAWS, SIGMA_FLOOR = 20, 500, 1.0


def split3(units, seed, val=0.15, cal=0.25):
    u = np.random.default_rng(seed).permutation(units)
    n_cal, n_val = round(len(u) * cal), round(len(u) * val)
    return set(u[n_cal + n_val:]), set(u[n_cal:n_cal + n_val]), set(u[:n_cal])


def all_test_windows(df, window):
    """test 엔진마다 모든 시점의 마지막 윈도우 (궤적 그림용)."""
    X, units, cycles = [], [], []
    for unit, g in df.groupby("unit"):
        data = g.sort_values("cycle")[FEATURE_COLS].to_numpy()
        for end in range(1, len(data) + 1):
            X.append(last_window(data[:end], window))
            units.append(unit)
            cycles.append(end)
    return np.array(X), np.array(units), np.array(cycles)


def interval_rows(name, y_cap, y_raw, pred, lo, hi, alpha):
    lo = np.maximum(lo, 0.0)                         # RUL ≥ 0: coverage는 그대로, 폭만 줄어든다
    return {"method": name, "alpha": alpha,
            "coverage": coverage(y_cap, lo, hi),
            "coverage_raw": coverage(y_raw, lo, hi),
            "width": float(np.mean(hi - lo)), "rmse": rmse(y_cap, pred),
            "bins": binned_coverage(y_cap, lo, hi)}


def redraw_coverage(cal_scores, test_scores, alpha, rng):
    """cal_scores: (엔진 수, N_CUTS). 엔진마다 자른 지점 하나를 다시 뽑아 test coverage 분포."""
    n = cal_scores.shape[0]
    covs = []
    for _ in range(N_REDRAWS):
        q = conformal_quantile(cal_scores[np.arange(n), rng.integers(0, N_CUTS, n)], alpha)
        covs.append(np.mean(test_scores <= q))
    return {"mean": float(np.mean(covs)), "sd": float(np.std(covs)),
            "min": float(np.min(covs)), "max": float(np.max(covs))}


def run_one(subset, seed, cfg, quick, keep):
    cap, window = cfg["preprocess"]["rul_cap"], cfg["preprocess"]["window_size"]
    train, test, y_raw, y_cap = load_subset(cfg, subset)
    parts = [train[train["unit"].isin(s)] for s in split3(train["unit"].unique(), seed)]
    scalers = fit_regime_scaler(parts[0], FEATURE_COLS)
    tr, va, ca, te = (apply_regime_scaler(d, scalers, FEATURE_COLS) for d in (*parts, test))
    n_cal = ca["unit"].nunique()

    rng = np.random.default_rng(1000 + seed)
    X_tr, y_tr = create_sequences(tr, FEATURE_COLS, window)
    X_va, y_va = create_sequences(va, FEATURE_COLS, window)
    X_vt, y_vt = truncated_windows(va, FEATURE_COLS, window, N_CUTS, rng)
    X_ct, y_ct = truncated_windows(ca, FEATURE_COLS, window, N_CUTS, rng)
    X_te = create_test_sequences(te, FEATURE_COLS, window)
    tab_tr, tab_vt, tab_ct, tab_te = map(sequences_to_tabular, (X_tr, X_vt, X_ct, X_te))

    # HistGB: σ̂는 검증 엔진의 |잔차|를 예측하는 두 번째 HistGB
    hgb = train_hist_gb(tab_tr, y_tr, seed=seed)
    err = HistGradientBoostingRegressor(random_state=seed, max_iter=200)
    err.fit(tab_vt, np.abs(y_vt - hgb.predict(tab_vt)))

    def hgb_sigma(tab):
        return np.maximum(err.predict(tab), SIGMA_FLOOR)

    # LSTM: σ̂는 MC Dropout 표준편차
    net, info = train_lstm(X_tr, y_tr, X_va, y_va, seed=seed, y_scale=float(cap), verbose=False,
                           **({"max_epochs": 6, "patience": 2} if quick else {}))
    _, sd_ct = mc_dropout_predict(net, X_ct, n_samples=50, seed=seed)
    mc_te, sd_te = mc_dropout_predict(net, X_te, n_samples=50, seed=seed)

    # 모델 → (calibration 예측, σ̂, test 예측, σ̂)
    models = {"HistGB": (hgb.predict(tab_ct), hgb_sigma(tab_ct), hgb.predict(tab_te), hgb_sigma(tab_te)),
              "LSTM": (predict(net, X_ct), np.maximum(sd_ct, 1e-3), predict(net, X_te), np.maximum(sd_te, 1e-3))}

    records = []
    for mname, (p_ct, sig_ct, p_te, sig_te) in models.items():
        for alpha in ALPHAS:
            base = {"subset": subset, "seed": seed, "model": mname, "n_cal": n_cal,
                    "n_test": len(y_cap), "theory": coverage_spread(n_cal, alpha)}
            for method, s_ct, s_te in (("split", 1.0, 1.0), ("normalized", sig_ct, sig_te)):
                cal = (np.abs(y_ct - p_ct) / s_ct).reshape(n_cal, N_CUTS)
                q = conformal_quantile(cal[:, 0], alpha)      # 기본 calibration: 엔진마다 첫 번째 자른 지점
                lo, hi = interval(p_te, q, s_te)
                redraw = redraw_coverage(cal, np.abs(y_cap - p_te) / s_te, alpha, np.random.default_rng(seed))
                records.append({**base, **interval_rows(method, y_cap, y_raw, p_te, lo, hi, alpha),
                                "q": q, "redraw": redraw})
            if mname == "LSTM":
                lo, hi = interval(mc_te, Z[alpha], sd_te)
                records.append({**base, **interval_rows("mc_dropout", y_cap, y_raw, mc_te, lo, hi, alpha)})

    if seed == 0:                                         # 그림·데모용: seed 0의 test 예측과 HistGB 궤적
        keep[f"{subset}|y_cap"], keep[f"{subset}|y_raw"] = y_cap, y_raw
        for mname, (_, _, p_te, sig_te) in models.items():
            keep[f"{subset}|{mname}|pred"], keep[f"{subset}|{mname}|sig"] = p_te, sig_te
        X_all, units, cycles = all_test_windows(te, window)
        tab_all = sequences_to_tabular(X_all)
        traj = {"unit": units, "cycle": cycles, "pred": hgb.predict(tab_all), "sig": hgb_sigma(tab_all),
                "q": np.array([r["q"] for r in records if (r["model"], r["method"]) == ("HistGB", "normalized")]),
                "last_cycle": test.groupby("unit")["cycle"].max().to_numpy()}
        keep.update({f"{subset}|traj|{k}": v for k, v in traj.items()})
    return records, info["epochs_run"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subsets", nargs="+", default=["FD001"])
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--quick", action="store_true", help="짧은 LSTM 학습으로 동작 확인")
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    cfg = load_config()
    out = cfg["paths"]["results_dir"] / ("conformal_quick" if args.quick else "conformal")
    out.mkdir(parents=True, exist_ok=True)
    keep = {}
    with open(out / "runs.jsonl", "w") as f:
        for subset in args.subsets:
            for seed in range(args.seeds):
                t0 = time.time()
                records, epochs = run_one(subset, seed, cfg, args.quick, keep)
                for r in records:
                    f.write(json.dumps(r) + "\n")
                f.flush()
                print(f"{subset} seed {seed} done ({time.time() - t0:.0f}s, LSTM {epochs} epochs)", flush=True)
    np.savez_compressed(out / "seed0_test.npz", **keep)
    print(f"저장: {out}")


if __name__ == "__main__":
    main()
