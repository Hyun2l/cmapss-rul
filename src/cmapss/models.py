"""베이스라인 모델 (sklearn). 윈도우를 요약 통계 표로 펼친 뒤 학습한다."""
import numpy as np
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import Ridge


def sequences_to_tabular(X: np.ndarray) -> np.ndarray:
    """(N, window, F) -> (N, 3F): 마지막 값(현재 상태), 평균(노이즈 완화), 기울기(열화 속도)."""
    t = np.arange(X.shape[1]) - (X.shape[1] - 1) / 2
    slope = np.einsum("t,ntf->nf", t, X) / np.sum(t ** 2)      # 최소제곱 기울기
    return np.hstack([X[:, -1, :], X.mean(axis=1), slope])


def train_ridge(X_tab, y) -> Ridge:
    return Ridge(alpha=1.0).fit(X_tab, y)


def train_random_forest(X_tab, y, seed: int = 42, n_estimators: int = 200) -> RandomForestRegressor:
    return RandomForestRegressor(n_estimators=n_estimators, max_depth=12, min_samples_leaf=5,
                                 n_jobs=-1, random_state=seed).fit(X_tab, y)


def train_hist_gb(X_tab, y, seed: int = 42) -> HistGradientBoostingRegressor:
    """RandomForest보다 빨라 큰 서브셋(FD002/FD004)에서도 쓸 만한 boosting."""
    return HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, max_leaf_nodes=31,
                                         random_state=seed).fit(X_tab, y)
