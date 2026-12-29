"""검증 방식과 두 모델의 통계 비교 (판정 실험용)."""
import numpy as np
import pandas as pd
from scipy.stats import kendalltau

from cmapss.evaluate import rmse
from cmapss.features import last_window

Z95 = 1.96


def truncated_windows(df: pd.DataFrame, feature_cols: list, window_size: int, n_per_engine: int,
                      rng: np.random.Generator, frac=(0.2, 0.97)):
    """학습에 쓰지 않은 엔진을 test처럼 만든다: 관측 비율 f~U(frac)에서 잘라 마지막 윈도우 하나 (엔진당 n번).

    결과는 엔진 번호 순서이고 엔진마다 n_per_engine개씩 붙어 있다.
    """
    X, y = [], []
    for _, g in df.groupby("unit"):
        g = g.sort_values("cycle")
        data, labels = g[feature_cols].to_numpy(), g["RUL"].to_numpy()
        for f in rng.uniform(*frac, n_per_engine):
            end = max(1, int(round(f * len(g))))
            X.append(last_window(data[:end], window_size))
            y.append(labels[end - 1])
    return np.array(X), np.array(y)


def selection_summary(val_scores: dict, test_scores: dict) -> dict:
    """검증 점수(낮을수록 좋음)로 고른 모델이 test에서 얼마나 손해인지."""
    models = sorted(val_scores)
    pick = min(models, key=val_scores.get)
    best = min(models, key=test_scores.get)
    tau = kendalltau([val_scores[m] for m in models], [test_scores[m] for m in models]).statistic
    return {"picked": pick, "test_best": best, "top1": pick == best,
            "regret": test_scores[pick] - test_scores[best], "kendall_tau": float(tau)}


def engine_bootstrap_diff(y, p_a, p_b, n_boot: int = 2000, seed: int = 0) -> dict:
    """RMSE(a) - RMSE(b)의 95% 구간. 엔진을 복원추출하고, 두 모델에 같은 엔진을 쓴다(paired)."""
    rng = np.random.default_rng(seed)
    d = np.empty(n_boot)
    for b in range(n_boot):
        i = rng.integers(0, len(y), len(y))
        d[b] = rmse(y[i], p_a[i]) - rmse(y[i], p_b[i])
    lo, hi = np.percentile(d, [2.5, 97.5])
    return {"diff": rmse(y, p_a) - rmse(y, p_b), "lo": float(lo), "hi": float(hi),
            "half_width": float((hi - lo) / 2)}


def delta_rmse_diff(y, p_a, p_b) -> dict:
    """같은 구간을 bootstrap 없이 닫힌 식으로 (delta method). 엔진끼리 독립이라는 가정만 쓴다.

    a_i, b_i를 제곱오차, R = sqrt(mean)이라 하면 sqrt(u) - sqrt(v)의 1차 근사에서
        Var(diff) ~= Var(a_i / (2 R_a) - b_i / (2 R_b)) / n.
    """
    y, p_a, p_b = (np.asarray(v, float) for v in (y, p_a, p_b))
    a, b = (y - p_a) ** 2, (y - p_b) ** 2
    r_a, r_b = np.sqrt(a.mean()), np.sqrt(b.mean())
    se = float(np.std(a / (2 * r_a) - b / (2 * r_b), ddof=1) / np.sqrt(len(y)))
    diff = float(r_a - r_b)
    return {"diff": diff, "se": se, "lo": diff - Z95 * se, "hi": diff + Z95 * se, "half_width": Z95 * se}


def gaussian_half_width(sigma: float, rho: float, n: int) -> float:
    """두 모델 오차가 표준편차 sigma, 상관 rho인 정규분포일 때의 반폭.

    위 분산식에 Var(e^2) = 2 sigma^4, Cov(e_a^2, e_b^2) = 2 rho^2 sigma^4를 넣으면 SE = sigma sqrt((1 - rho^2) / n).
    """
    return Z95 * sigma * np.sqrt((1 - rho ** 2) / n)
