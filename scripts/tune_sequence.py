"""LSTM/1D-CNN 무작위 탐색 → 고른 설정을 seed 5개로 재학습 → test 1회 평가 → 강한 모델끼리의 test 해상도.

실행: python scripts/tune_sequence.py [--configs 12] [--seeds 5] [--subsets FD001 FD002 FD003 FD004]
선택은 val(모든 윈도우) RMSE로만 한다. test는 마지막 단계에서 한 번만 본다.
분할·정규화는 judgement_experiment.py와 같다(같은 seed면 같은 val 엔진) → HistGB 예측과 짝지어 비교할 수 있다.
"""
import argparse
import json
import time
import zlib

import numpy as np
import torch

from cmapss.cnn import train_cnn
from cmapss.config import load_config
from cmapss.data import FD001_DEAD_SENSORS, SENSOR_COLS, load_data, load_rul_labels
from cmapss.features import (add_rul_column, apply_regime_scaler, create_sequences,
                             create_test_sequences, fit_regime_scaler, split_units)
from cmapss.lstm import predict, train_lstm
from cmapss.protocol import delta_rmse_diff, rmse_np

FEATURES = [c for c in SENSOR_COLS if c not in FD001_DEAD_SENSORS]


def sample_config(model, rng):
    c = {"window": int(rng.choice([30, 40, 50])), "dropout": float(rng.choice([0.1, 0.2, 0.3])),
         "lr": float(rng.choice([1e-3, 3e-3])), "batch": int(rng.choice([128, 256, 512]))}
    if model == "LSTM":
        c.update(hidden=int(rng.choice([32, 64, 128])), layers=int(rng.choice([1, 2])))
    else:
        w = int(rng.choice([32, 64]))
        c.update(channels=(w, 2 * w, 2 * w), kernel=int(rng.choice([3, 5, 7])), hidden=int(rng.choice([64, 128])))
    return c


def prepare(subset, seed, window, cfg):
    raw, pp = cfg["paths"]["raw_dir"], cfg["preprocess"]
    train = add_rul_column(load_data(raw / f"train_{subset}.txt"), pp["rul_cap"])
    test = load_data(raw / f"test_{subset}.txt")
    tr, va, _, _ = split_units(train, pp["val_ratio"], seed)
    sc = fit_regime_scaler(tr, FEATURES)
    tr, va, te = (apply_regime_scaler(d, sc, FEATURES) for d in (tr, va, test))
    X_tr, y_tr, _ = create_sequences(tr, FEATURES, window)
    X_va, y_va, _ = create_sequences(va, FEATURES, window)
    X_te, _ = create_test_sequences(te, FEATURES, window)
    return X_tr, y_tr, X_va, y_va, X_te


def fit(model, c, data, seed, cap):
    X_tr, y_tr, X_va, y_va, X_te = data
    kw = dict(seed=seed, y_scale=float(cap), verbose=False, lr=c["lr"], batch=c["batch"],
              dropout=c["dropout"], max_epochs=50, patience=7)
    if model == "LSTM":
        net, info = train_lstm(X_tr, y_tr, X_va, y_va, hidden=c["hidden"], layers=c["layers"], **kw)
    else:
        net, info = train_cnn(X_tr, y_tr, X_va, y_va, channels=c["channels"], kernel=c["kernel"],
                              hidden=c["hidden"], **kw)
    return info["best_val_rmse"], predict(net, X_te), info["epochs_run"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subsets", nargs="+", default=["FD001", "FD003", "FD002", "FD004"])
    ap.add_argument("--configs", type=int, default=12)
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--threads", type=int, default=6)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    cfg = load_config()
    cap = cfg["preprocess"]["rul_cap"]
    out = cfg["paths"]["results_dir"] / "tuning"
    out.mkdir(parents=True, exist_ok=True)
    judge = np.load(cfg["paths"]["results_dir"] / "judgement" / "test_preds.npz")
    preds, summary = {}, {}
    log = open(out / "runs.jsonl", "a")

    for subset in args.subsets:
        y_cap = np.minimum(load_rul_labels(cfg["paths"]["raw_dir"] / f"RUL_{subset}.txt").astype(float), cap)
        best = {}
        for model in ("LSTM", "CNN"):
            rng = np.random.default_rng(zlib.crc32(f"{subset}|{model}".encode()))
            cands = []
            for k in range(args.configs):                       # 탐색: seed 0 분할, val로만 평가
                c = sample_config(model, rng)
                t0 = time.time()
                v, _, ep = fit(model, c, prepare(subset, 0, c["window"], cfg), 0, cap)
                cands.append((v, c))
                log.write(json.dumps({"stage": "search", "subset": subset, "model": model, "k": k,
                                      "config": c, "val": v, "epochs": ep, "sec": round(time.time() - t0)}) + "\n")
                log.flush()
            v, c = min(cands, key=lambda t: t[0])
            best[model] = c
            for seed in range(args.seeds):                      # 고른 설정으로 seed별 재학습, test 1회
                v, p_te, ep = fit(model, c, prepare(subset, seed, c["window"], cfg), seed, cap)
                preds[f"{subset}|{seed}|{model}"] = p_te
                log.write(json.dumps({"stage": "final", "subset": subset, "model": model, "seed": seed,
                                      "config": c, "val": v, "test_cap": rmse_np(y_cap, p_te)}) + "\n")
                log.flush()
        preds[f"{subset}|y_cap"] = y_cap
        np.savez_compressed(out / "test_preds.npz", **preds)

        rows = {}
        for seed in range(args.seeds):
            cand = {m: preds[f"{subset}|{seed}|{m}"] for m in ("LSTM", "CNN")}
            cand["HistGB"] = judge[f"{subset}|{seed}|HistGB"]
            cand["RandomForest"] = judge[f"{subset}|{seed}|RandomForest"]
            sc = {m: rmse_np(y_cap, p) for m, p in cand.items()}
            a, b = sorted(sc, key=sc.get)[:2]
            d = delta_rmse_diff(y_cap, cand[b], cand[a])
            rows.setdefault("test", []).append(sc)
            rows.setdefault("pair", []).append((a, b, d["diff"], d["half_width"], d["lo"] <= 0 <= d["hi"],
                                                float(np.corrcoef(cand[a] - y_cap, cand[b] - y_cap)[0, 1])))
        mean = {m: round(float(np.mean([r[m] for r in rows["test"]])), 2) for m in rows["test"][0]}
        pr = rows["pair"]
        summary[subset] = {"best_config": {m: {k: (list(v) if isinstance(v, tuple) else v) for k, v in c.items()}
                                           for m, c in best.items()},
                           "mean_test_cap": mean,
                           "top2_halfwidth_median": round(float(np.median([p[3] for p in pr])), 2),
                           "top2_ci_contains0": f"{sum(p[4] for p in pr)}/{len(pr)}",
                           "top2_rho_median": round(float(np.median([p[5] for p in pr])), 3),
                           "top2_pairs": [f"{p[0]} vs {p[1]}: {p[2]:.2f} ± {p[3]:.2f}" for p in pr]}
        json.dump(summary, open(out / "summary.json", "w"), indent=2)
        print(subset, json.dumps(summary[subset], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
