"""판정 실험: 검증 방식이 모델 선택을 맞히는가, test가 모델 차이를 구분할 수 있는가.

실행:
  python scripts/judgement_experiment.py --quick                  # FD001, seed 2개, 동작 확인 (수 분)
  python scripts/judgement_experiment.py --subsets FD001 FD002 FD003 FD004 --seeds 10   # 본 실험
  python scripts/judgement_experiment.py --subsets FD001 FD002 FD003 FD004 --models CNN --append
      # 모델만 추가: 같은 seed면 분할·정규화가 같으므로 기존 결과에 이어 붙인다

각 (서브셋, seed)마다 엔진 단위로 train/val을 나누고 모델 4개를 한 번씩 학습한 뒤,
같은 모델을 두 가지 검증 방식과 test로 채점한다. 판정은 scripts/judgement_analysis.py.

고정한 프로토콜 (모든 서브셋 동일):
  - 센서 14개(표준 세트), 윈도우 30, 학습 라벨 RUL cap 125
  - 운영조건이 여러 개면 조건별 MinMax(train 엔진에서만 fit), 하나면 전역 MinMax
  - LSTM/CNN early stopping은 '모든 윈도우' 검증으로 고정 (threat to validity로 보고)
  - test는 엔진당 마지막 윈도우, 지표는 정답 cap 기준과 원본 기준 둘 다 저장
"""
import argparse
import json
import time

import numpy as np

from cmapss.cnn import train_cnn
from cmapss.config import load_config
from cmapss.data import FEATURE_COLS
from cmapss.evaluate import rmse
from cmapss.features import prepare
from cmapss.lstm import predict, train_lstm
from cmapss.models import sequences_to_tabular, train_hist_gb, train_random_forest, train_ridge
from cmapss.protocol import truncated_windows

MODELS = ["Ridge", "RandomForest", "HistGB", "LSTM", "CNN"]


def run_one(subset, seed, cfg, quick, out_preds, models=MODELS):
    pp = cfg["preprocess"]
    d = prepare(cfg, subset, seed)
    X_vt, y_vt = truncated_windows(d.val_df, FEATURE_COLS, pp["window_size"], n_per_engine=5,
                                   rng=np.random.default_rng(seed))
    evals = (d.X_va, X_vt, d.X_te)
    tab_tr, *tab_evals = [sequences_to_tabular(x) for x in (d.X_tr, *evals)]
    sklearn_fits = {
        "Ridge": lambda: train_ridge(tab_tr, d.y_tr),
        "RandomForest": lambda: train_random_forest(tab_tr, d.y_tr, seed=seed, n_estimators=50 if quick else 200),
        "HistGB": lambda: train_hist_gb(tab_tr, d.y_tr, seed=seed),
    }
    short = {"max_epochs": 8, "patience": 3} if quick else {}

    records = []
    for name in (m for m in MODELS if m in models):
        t0, epochs = time.time(), None
        if name in sklearn_fits:
            model = sklearn_fits[name]()
            p_va, p_vt, p_te = (model.predict(t) for t in tab_evals)
        else:
            train_net = {"LSTM": train_lstm, "CNN": train_cnn}[name]
            net, info = train_net(d.X_tr, d.y_tr, d.X_va, d.y_va, seed=seed, y_scale=float(pp["rul_cap"]),
                                  verbose=False, **short)
            p_va, p_vt, p_te = (predict(net, x) for x in evals)
            epochs = info["epochs_run"]
        records.append({
            "subset": subset, "seed": seed, "model": name, "n_regimes": d.n_regimes,
            "val_all": rmse(d.y_va, p_va), "val_trunc": rmse(y_vt, p_vt),
            "test_cap": rmse(d.y_cap, p_te), "test_raw": rmse(d.y_raw, p_te),
            "n_val_all": len(d.y_va), "n_val_trunc": len(y_vt), "n_test": len(d.y_cap),
            "sec": round(time.time() - t0, 1), "epochs": epochs,
        })
        out_preds[f"{subset}|{seed}|{name}"] = p_te
    out_preds[f"{subset}|y_cap"], out_preds[f"{subset}|y_raw"] = d.y_cap, d.y_raw
    return records


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subsets", nargs="+", default=["FD001"])
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--models", nargs="+", default=MODELS, choices=MODELS)
    ap.add_argument("--append", action="store_true", help="기존 runs.jsonl·test_preds.npz에 이어 붙임")
    ap.add_argument("--quick", action="store_true", help="FD001·seed 2개·짧은 학습으로 동작 확인")
    args = ap.parse_args()
    if args.quick:
        args.subsets, args.seeds = ["FD001"], 2

    cfg = load_config()
    out_dir = cfg["paths"]["results_dir"] / ("judgement_quick" if args.quick else "judgement")
    out_dir.mkdir(parents=True, exist_ok=True)
    preds = {}
    if args.append and (out_dir / "test_preds.npz").exists():
        preds = dict(np.load(out_dir / "test_preds.npz"))
    with open(out_dir / "runs.jsonl", "a" if args.append else "w") as f:
        for subset in args.subsets:
            for seed in range(args.seeds):
                t0 = time.time()
                for r in run_one(subset, seed, cfg, args.quick, preds, args.models):
                    f.write(json.dumps(r) + "\n")
                f.flush()
                print(f"{subset} seed {seed} done ({time.time() - t0:.0f}s)", flush=True)
    np.savez_compressed(out_dir / "test_preds.npz", **preds)
    print(f"저장: {out_dir}")


if __name__ == "__main__":
    main()
