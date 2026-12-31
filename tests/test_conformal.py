import math

import numpy as np
import pytest

from cmapss.conformal import binned_coverage, conformal_quantile, coverage_spread, interval


def test_quantile_index():
    s = np.arange(1, 20)                                  # n=19, α=0.1 → k=ceil(20·0.9)=18
    assert conformal_quantile(s, 0.1) == 18
    assert conformal_quantile(s[:5], 0.1) == math.inf     # k=6 > n=5


@pytest.mark.parametrize("alpha", [0.1, 0.2])
def test_marginal_coverage_and_beta_spread(alpha):
    """교환 가능한 데이터에서 coverage 평균은 1-α 이상, 변동은 Beta 식과 일치."""
    rng = np.random.default_rng(0)
    n = 20
    covs = []
    for _ in range(4000):
        e_cal, e_test = rng.standard_t(4, n), rng.standard_t(4, 2000)
        lo, hi = interval(np.zeros(2000), conformal_quantile(np.abs(e_cal), alpha))
        covs.append(np.mean((e_test >= lo) & (e_test <= hi)))
    spread = coverage_spread(n, alpha)
    assert np.mean(covs) >= 1 - alpha
    assert np.mean(covs) == pytest.approx(spread["mean"], abs=0.005)
    assert np.std(covs) == pytest.approx(spread["sd"], rel=0.08)


def test_normalized_interval_adapts_width():
    """오차 크기가 점마다 다르면 정규화 구간은 큰 쪽을 넓게, 작은 쪽을 좁게 cover."""
    rng = np.random.default_rng(1)
    sig_cal, sig_te = rng.uniform(1, 10, 3000), np.r_[np.full(1000, 1.0), np.full(1000, 10.0)]
    y_cal, y_te = rng.normal(0, sig_cal), rng.normal(0, sig_te)
    lo, hi = interval(np.zeros(2000), conformal_quantile(np.abs(y_cal) / sig_cal, 0.1), sig_te)
    cov_small = np.mean((y_te[:1000] >= lo[:1000]) & (y_te[:1000] <= hi[:1000]))
    cov_large = np.mean((y_te[1000:] >= lo[1000:]) & (y_te[1000:] <= hi[1000:]))
    assert cov_small == pytest.approx(0.9, abs=0.03) and cov_large == pytest.approx(0.9, abs=0.03)
    lo_s, hi_s = interval(np.zeros(2000), conformal_quantile(np.abs(y_cal), 0.1))
    assert np.mean((y_te[1000:] >= lo_s[1000:]) & (y_te[1000:] <= hi_s[1000:])) < 0.8   # 고정 폭은 큰 쪽을 덜 덮음


def test_binned_coverage():
    y = np.array([10, 20, 50, 100, 120.0])
    rows = binned_coverage(y, y - 1, np.r_[y[:4] + 1, 0.0])
    assert [r["n"] for r in rows] == [2, 1, 2]
    assert rows[0]["coverage"] == 1.0 and rows[2]["coverage"] == 0.5
