"""평가 지표."""
import numpy as np


def rmse(y_true, y_pred) -> float:
    return float(np.sqrt(np.mean((np.asarray(y_true, float) - np.asarray(y_pred, float)) ** 2)))


def phm_score(y_true, y_pred) -> float:
    """PHM08 점수. 늦은 예측(예측 > 실제)이 위험하므로 분모 10으로, 이른 예측은 13으로 더 완만하게 벌한다."""
    d = np.asarray(y_pred, float) - np.asarray(y_true, float)
    return float(np.sum(np.where(d < 0, np.exp(-d / 13) - 1, np.exp(d / 10) - 1)))


def naive_baseline_rmse(y_train, y_true) -> float:
    """train RUL 평균 하나로 전부 예측했을 때의 RMSE. 모델은 이것보다 나아야 의미가 있다."""
    return rmse(y_true, np.full(len(y_true), np.mean(y_train)))


def coverage(y_true, lower, upper) -> float:
    """예측 구간 [lower, upper] 안에 실제값이 들어간 비율."""
    return float(np.mean((y_true >= lower) & (y_true <= upper)))
