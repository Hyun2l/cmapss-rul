"""전처리: 원본 텍스트에서 모델 입력 (N, window, F)까지. 전체 순서는 맨 아래 prepare()에 있다."""
from types import SimpleNamespace

import numpy as np
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

from cmapss.data import FEATURE_COLS, load_data, load_rul_labels


def add_rul_column(df: pd.DataFrame, rul_cap: int) -> pd.DataFrame:
    """RUL = 엔진의 마지막 cycle - 현재 cycle. 열화 신호가 없는 초기 구간은 rul_cap으로 고정한다."""
    last_cycle = df.groupby("unit")["cycle"].transform("max")
    return df.assign(RUL=(last_cycle - df["cycle"]).clip(upper=rul_cap))


def split_units(df: pd.DataFrame, val_ratio: float, seed: int):
    """엔진 단위로 train/val을 나눈다. 행 단위로 나누면 거의 같은 이웃 cycle이 양쪽에 섞여 val이 허위로 좋아진다."""
    units = df["unit"].unique()
    np.random.RandomState(seed).shuffle(units)
    in_val = df["unit"].isin(units[:int(len(units) * val_ratio)])
    return df[~in_val], df[in_val]


def regime_keys(df: pd.DataFrame) -> pd.Series:
    """운영조건 키. FD001/FD003은 1개, FD002/FD004는 6개. 반올림 규칙이라 KMeans와 달리 항상 같은 결과가 나온다."""
    return (df["op_setting1"].round().astype(int).astype(str) + "_"
            + (df["op_setting2"] * 100).round().astype(int).astype(str) + "_"
            + df["op_setting3"].round().astype(int).astype(str))


def fit_regime_scaler(train_df: pd.DataFrame, feature_cols: list) -> dict:
    """운영조건마다 MinMaxScaler 하나. train 엔진에만 fit한다 (val/test에 fit하면 data leakage)."""
    return {k: MinMaxScaler().fit(g[feature_cols]) for k, g in train_df.groupby(regime_keys(train_df))}


def apply_regime_scaler(df: pd.DataFrame, scalers: dict, feature_cols: list) -> pd.DataFrame:
    """각 행을 그 행의 운영조건 scaler로 변환. train에 없던 조건이면 에러."""
    keys = regime_keys(df)
    unknown = set(keys) - set(scalers)
    if unknown:
        raise ValueError(f"train에 없는 운영조건: {sorted(unknown)}")
    df = df.astype({c: float for c in feature_cols})
    for k, idx in keys.groupby(keys).groups.items():
        df.loc[idx, feature_cols] = scalers[k].transform(df.loc[idx, feature_cols])
    return df


def last_window(data: np.ndarray, window_size: int) -> np.ndarray:
    """마지막 window_size행. 모자라면 첫 행을 반복해 앞을 채운다."""
    w = data[-window_size:]
    return np.vstack([np.repeat(w[:1], window_size - len(w), axis=0), w])


def create_sequences(df: pd.DataFrame, feature_cols: list, window_size: int):
    """train/val용: 엔진마다 한 칸씩 미는 모든 윈도우. 라벨은 윈도우 마지막 cycle의 RUL."""
    X, y = [], []
    for _, g in df.groupby("unit"):
        g = g.sort_values("cycle")
        data, labels = g[feature_cols].to_numpy(), g["RUL"].to_numpy()
        for end in range(window_size, len(g) + 1):
            X.append(data[end - window_size:end])
            y.append(labels[end - 1])
    return np.array(X), np.array(y)


def create_test_sequences(df: pd.DataFrame, feature_cols: list, window_size: int) -> np.ndarray:
    """test용: 엔진마다 마지막 윈도우 하나 ("지금까지의 데이터로 남은 수명 예측")."""
    return np.array([last_window(g.sort_values("cycle")[feature_cols].to_numpy(), window_size)
                     for _, g in df.groupby("unit")])


def load_subset(cfg: dict, subset: str):
    """train(라벨 포함), test, test 정답 RUL(원본, cap 적용)."""
    raw, cap = cfg["paths"]["raw_dir"], cfg["preprocess"]["rul_cap"]
    train = add_rul_column(load_data(raw / f"train_{subset}.txt"), cap)
    test = load_data(raw / f"test_{subset}.txt")
    y_raw = load_rul_labels(raw / f"RUL_{subset}.txt").astype(float)
    return train, test, y_raw, np.minimum(y_raw, cap)


def prepare(cfg: dict, subset: str, seed: int) -> SimpleNamespace:
    """라벨 → 엔진 단위 분리 → train에만 scaler fit → 윈도우. 이 순서가 data leakage를 막는다."""
    window = cfg["preprocess"]["window_size"]
    train, test, y_raw, y_cap = load_subset(cfg, subset)
    tr, va = split_units(train, cfg["preprocess"]["val_ratio"], seed)
    scalers = fit_regime_scaler(tr, FEATURE_COLS)
    tr, va, test = (apply_regime_scaler(d, scalers, FEATURE_COLS) for d in (tr, va, test))
    X_tr, y_tr = create_sequences(tr, FEATURE_COLS, window)
    X_va, y_va = create_sequences(va, FEATURE_COLS, window)
    return SimpleNamespace(X_tr=X_tr, y_tr=y_tr, X_va=X_va, y_va=y_va,
                           X_te=create_test_sequences(test, FEATURE_COLS, window), y_raw=y_raw, y_cap=y_cap,
                           val_df=va, n_regimes=len(scalers))
