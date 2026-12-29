"""Split conformal 예측 구간.

calibration 점수(|y - ŷ| 또는 |y - ŷ| / σ̂)의 ceil((n+1)(1-α))번째 값을 q로 두면, 새 점이 calibration 점들과
교환 가능(exchangeable)할 때 P(y ∈ ŷ ± q) ≥ 1 - α. calibration 추출까지 평균한 보장이라,
calibration을 하나 고정하면 실제 coverage는 Beta(k, n+1-k)를 따라 흔들린다(coverage_spread).
"""
import math

import numpy as np

from cmapss.evaluate import coverage


def conformal_quantile(scores, alpha: float) -> float:
    """점수의 ceil((n+1)(1-α))번째로 작은 값. n이 너무 작아 k > n이면 inf (구간이 무한)."""
    k = math.ceil((len(scores) + 1) * (1 - alpha))
    return float(np.sort(scores)[k - 1]) if k <= len(scores) else math.inf


def interval(pred, q: float, sigma=1.0):
    """ŷ ± qσ̂. sigma가 1이면 폭이 고정된 split, 점마다 다르면 normalized 구간."""
    return pred - q * sigma, pred + q * sigma


def coverage_spread(n: int, alpha: float) -> dict:
    """calibration n개를 고정했을 때 실제 coverage의 분포 Beta(k, n+1-k)의 평균과 표준편차."""
    k = math.ceil((n + 1) * (1 - alpha))
    if k > n:
        return {"k": k, "mean": 1.0, "sd": 0.0}
    a, b = k, n + 1 - k
    return {"k": k, "mean": a / (a + b), "sd": math.sqrt(a * b / ((a + b) ** 2 * (a + b + 1)))}


def binned_coverage(y, lo, hi, edges=(30, 80)) -> list:
    """정답 RUL 구간별 coverage, 그 표준오차 sqrt(c(1-c)/n), 평균 폭."""
    y, lo, hi = (np.asarray(a, float) for a in (y, lo, hi))      # LSTM 출력은 float32라 평균에서 오차가 쌓인다
    bounds = [-np.inf, *edges, np.inf]
    rows = []
    for a, b in zip(bounds[:-1], bounds[1:]):
        m = (y >= a) & (y < b)
        n = int(m.sum())
        c = coverage(y[m], lo[m], hi[m]) if n else math.nan
        rows.append({"bin": f"{'' if a == -np.inf else int(a)}-{'' if b == np.inf else int(b)}", "n": n,
                     "coverage": c, "se": math.sqrt(c * (1 - c) / n) if n else math.nan,
                     "width": float(np.mean(hi[m] - lo[m])) if n else math.nan})
    return rows
