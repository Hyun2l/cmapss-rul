"""C-MAPSS 원본 텍스트 로드와 컬럼 정의."""
import pandas as pd

INDEX_COLS = ["unit", "cycle"]
SETTING_COLS = ["op_setting1", "op_setting2", "op_setting3"]
SENSOR_COLS = [f"sensor_{i}" for i in range(1, 22)]
ALL_COLS = INDEX_COLS + SETTING_COLS + SENSOR_COLS

SENSOR_NAMES = {
    "sensor_1": "T2 (Fan inlet temp, R)",
    "sensor_2": "T24 (LPC outlet temp, R)",
    "sensor_3": "T30 (HPC outlet temp, R)",
    "sensor_4": "T50 (LPT outlet temp, R)",
    "sensor_5": "P2 (Fan inlet pressure, psia)",
    "sensor_6": "P15 (Bypass-duct pressure, psia)",
    "sensor_7": "P30 (HPC outlet pressure, psia)",
    "sensor_8": "Nf (Physical fan speed, rpm)",
    "sensor_9": "Nc (Physical core speed, rpm)",
    "sensor_10": "epr (Engine pressure ratio)",
    "sensor_11": "Ps30 (HPC outlet static pressure, psia)",
    "sensor_12": "phi (Fuel flow / Ps30, pps/psi)",
    "sensor_13": "NRf (Corrected fan speed, rpm)",
    "sensor_14": "NRc (Corrected core speed, rpm)",
    "sensor_15": "BPR (Bypass ratio)",
    "sensor_16": "farB (Burner fuel-air ratio)",
    "sensor_17": "htBleed (Bleed enthalpy)",
    "sensor_18": "Nf_dmd (Demanded fan speed, rpm)",
    "sensor_19": "PCNfR_dmd (Demanded corrected fan speed, rpm)",
    "sensor_20": "W31 (HPT coolant bleed, lbm/s)",
    "sensor_21": "W32 (LPT coolant bleed, lbm/s)",
}

# FD001에서 값이 거의 변하지 않는 센서. 표준편차가 최대 0.0014로, 나머지(최소 0.0375)와 27배 차이 난다 (01_EDA.ipynb).
FD001_DEAD_SENSORS = [
    "sensor_1", "sensor_5", "sensor_6", "sensor_10",
    "sensor_16", "sensor_18", "sensor_19",
]
FEATURE_COLS = [c for c in SENSOR_COLS if c not in FD001_DEAD_SENSORS]   # 모델 입력: 표준 14개


def load_data(filepath) -> pd.DataFrame:
    df = pd.read_csv(filepath, sep=r"\s+", header=None).iloc[:, :len(ALL_COLS)]
    df.columns = ALL_COLS
    return df


def load_rul_labels(filepath):
    """RUL_FD00X.txt: test 엔진마다 정답 RUL 하나."""
    return pd.read_csv(filepath, sep=r"\s+", header=None).iloc[:, 0].values
