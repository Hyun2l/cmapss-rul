"""C-MAPSS RUL 데모: 정비 여부를 예측값으로 정할 때와 conformal 구간 하한으로 정할 때의 차이 비교.

실행: streamlit run app/streamlit_app.py
예측은 scripts/conformal_experiment.py가 미리 계산한 seed 0 결과(results/conformal/seed0_test.npz)에서 로드.
앱에서 모델 학습·로드가 없어 numpy·pandas·streamlit만 필요.
"""
import json
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results" / "conformal"
CAP = 125
LEVELS = {"90%": 0, "80%": 1}           # seed0_test.npz의 q 순서 = α (0.1, 0.2)
BLUE = "#2a78d6"
# 엔진 하나의 결과: 이름 → 색 (범례에 이름 병기: 색에만 의존하지 않는 구분)
OUTCOMES = {
    "fails soon · both rules open it": "#0ca30c",
    "fails soon · only the interval opens it": "#d03b3b",
    "fails soon · neither opens it": "#7a1d1d",
    "fine · opened anyway": "#fab219",
    "fine · left alone": "#b9b8b3",
}


@st.cache_data
def load():
    keep = dict(np.load(RESULTS / "seed0_test.npz"))
    summary = json.loads((RESULTS / "summary.json").read_text())
    return keep, summary


def fleet(keep, subset, level, horizon):
    """test 엔진마다 마지막 관측 시점의 예측·구간·정답과, 두 규칙의 판단 결과."""
    q = keep[f"{subset}|traj|q"][LEVELS[level]]
    pred, sig = keep[f"{subset}|HistGB|pred"], keep[f"{subset}|HistGB|sig"]
    df = pd.DataFrame({"engine": np.unique(keep[f"{subset}|traj|unit"]).astype(int), "predicted": pred,
                       "lower": np.maximum(pred - q * sig, 0), "upper": pred + q * sig,
                       "true": keep[f"{subset}|y_raw"]})
    need, by_pred, by_low = df["true"] < horizon, df["predicted"] < horizon, df["lower"] < horizon
    names = list(OUTCOMES)
    df["outcome"] = np.select([need & by_pred, need & by_low, need, by_low], names[:4], names[4])
    df = df.sort_values(["true", "engine"], kind="stable").reset_index(drop=True)
    df["rank"] = np.arange(1, len(df) + 1)
    counts = {"need": int(need.sum()),
              "miss_pred": int((need & ~by_pred).sum()), "miss_low": int((need & ~by_low).sum()),
              "extra_pred": int((~need & by_pred).sum()), "extra_low": int((~need & by_low).sum())}
    return df, counts


def fleet_chart(df, horizon, ink):
    """엔진 하나 = 세로 막대(구간) + 점(예측) + 검은 눈금(정답). 가로 점선 아래로 구간이 내려오면 정비 대상."""
    base = alt.Chart(df).encode(
        x=alt.X("rank:O", title="engines, most urgent first (smallest true RUL on the left)",
                axis=alt.Axis(labels=False, ticks=False)))
    color = alt.Color("outcome:N", title=None, sort=list(OUTCOMES),
                      scale=alt.Scale(domain=list(OUTCOMES), range=list(OUTCOMES.values())),
                      legend=alt.Legend(orient="top", columns=3, symbolType="square", labelLimit=0))
    pick = alt.selection_point(name="pick", fields=["engine"], on="click")
    tip = [alt.Tooltip("engine:Q"), alt.Tooltip("true:Q", title="true RUL", format=".0f"),
           alt.Tooltip("predicted:Q", format=".0f"), alt.Tooltip("lower:Q", format=".0f"),
           alt.Tooltip("upper:Q", format=".0f"), alt.Tooltip("outcome:N")]
    dim = alt.condition(pick, alt.value(1.0), alt.value(0.35))
    bars = base.mark_rule(strokeWidth=5, strokeCap="round").encode(
        y=alt.Y("lower:Q", title="RUL (cycles)"), y2="upper:Q", color=color, opacity=dim, tooltip=tip
    ).add_params(pick)
    dots = base.mark_point(filled=True, size=26, color=BLUE, opacity=1).encode(y="predicted:Q", tooltip=tip)
    truth = base.mark_tick(thickness=2, size=9, color=ink).encode(y="true:Q", tooltip=tip)
    rule = alt.Chart(pd.DataFrame({"y": [horizon]})).mark_rule(strokeDash=[6, 4], color="#8d8c87").encode(y="y:Q")
    label = alt.Chart(pd.DataFrame({"y": [horizon], "t": [f"open if below {horizon}"]})).mark_text(
        align="left", dx=4, dy=-7, color="#8d8c87", fontSize=11).encode(y="y:Q", x=alt.value(0), text="t:N")
    return (bars + dots + truth + rule + label).properties(height=380)


def engine_chart(keep, subset, engine, level, horizon):
    unit = keep[f"{subset}|traj|unit"]
    m = unit == engine
    i = int(np.searchsorted(np.unique(unit), engine))
    q = keep[f"{subset}|traj|q"][LEVELS[level]]
    pred, sig, cycle = keep[f"{subset}|traj|pred"][m], keep[f"{subset}|traj|sig"][m], keep[f"{subset}|traj|cycle"][m]
    last, y_raw = int(keep[f"{subset}|traj|last_cycle"][i]), float(keep[f"{subset}|y_raw"][i])
    df = pd.DataFrame({"cycle": cycle, "prediction": pred, "lower": np.maximum(pred - q * sig, 0),
                       "upper": pred + q * sig, "true RUL (capped)": np.minimum(y_raw + last - cycle, CAP)})
    base = alt.Chart(df).encode(x=alt.X("cycle:Q", title="cycle"))
    band = base.mark_area(opacity=0.2, color=BLUE).encode(y=alt.Y("lower:Q", title="RUL (cycles)"), y2="upper:Q")
    line = base.mark_line(color=BLUE, strokeWidth=2).encode(y="prediction:Q")
    truth = base.mark_line(color="#8d8c87", strokeDash=[5, 4], strokeWidth=1.5).encode(y="true RUL (capped):Q")
    rule = alt.Chart(pd.DataFrame({"y": [horizon]})).mark_rule(strokeDash=[6, 4], color="#8d8c87",
                                                               opacity=.6).encode(y="y:Q")
    hover = base.mark_rule(opacity=0).encode(
        tooltip=[alt.Tooltip("cycle:Q"), alt.Tooltip("prediction:Q", format=".1f"),
                 alt.Tooltip("lower:Q", format=".1f"), alt.Tooltip("upper:Q", format=".1f"),
                 alt.Tooltip("true RUL (capped):Q", format=".0f")])
    return (band + line + truth + rule + hover).properties(height=280)


def main():
    st.set_page_config(page_title="C-MAPSS RUL with guarantees", layout="wide")
    keep, summary = load()

    st.title("Which engines should be opened?")
    st.caption("NASA C-MAPSS turbofan engines. Gradient-boosted trees predict remaining useful life (RUL) from "
               "14 sensors; a normalized split-conformal interval, calibrated on held-out engines, says how low "
               "it could really be.")

    c1, c2, c3 = st.columns([1, 2, 1])
    subset = c1.selectbox("Dataset", ["FD001", "FD002", "FD003", "FD004"])
    horizon = c2.slider("Open an engine if it may fail within (cycles)", 10, 50, 20, 5)
    level = c3.radio("Interval", list(LEVELS), horizontal=True)
    df, n = fleet(keep, subset, level, horizon)

    m1, m2, m3 = st.columns(3)
    m1.metric(f"Engines failing within {horizon} cycles", n["need"])
    m2.metric("Missed failures (prediction → interval)", f"{n['miss_pred']} → {n['miss_low']}",
              help="Left: open when the prediction is below the horizon. Right: open when the interval's lower "
                   "bound is below it.")
    m3.metric("Extra openings (prediction → interval)", f"{n['extra_pred']} → {n['extra_low']}")
    st.markdown(f"**Trusting the prediction misses {n['miss_pred']}; trusting the {level} lower bound misses "
                f"{n['miss_low']}, at the cost of {n['extra_low'] - n['extra_pred']} more openings.**")

    zone = df["outcome"] != list(OUTCOMES)[-1]
    shown = df.iloc[: min(len(df), int(np.flatnonzero(zone).max()) + 1 + 8)] if zone.any() else df.iloc[:30]
    event = st.altair_chart(fleet_chart(shown, horizon, "#f0efec" if st.context.theme.type == "dark" else "#0b0b0b"), use_container_width=True,
                            on_select="rerun", key=f"fleet-{subset}")
    st.caption(f"Each bar is one {subset} test engine: bar = {level} interval, blue dot = prediction, "
               f"tick = true RUL. The {len(df) - len(shown)} engines further right are all fine and left alone "
               "by both rules. One model, one calibration draw (seed 0); the horizon is a planning choice, "
               "not an airline policy.")

    picked = (event.selection.get("pick") or [{}])[0].get("engine") if event else None
    red = shown.loc[shown["outcome"] == list(OUTCOMES)[1], "engine"]
    engine = int(picked if picked is not None else (red.iloc[0] if len(red) else shown["engine"].iloc[0]))
    row = df.set_index("engine").loc[engine]
    st.subheader(f"Engine {engine}")
    st.markdown(f"{row['outcome']} · predicted **{row['predicted']:.0f}**, {level} interval "
                f"**{row['lower']:.0f}–{row['upper']:.0f}**, true **{row['true']:.0f}** cycles"
                + ("" if picked is not None else " · click a bar above to see another engine"))
    st.altair_chart(engine_chart(keep, subset, engine, level, horizon), use_container_width=True)

    s = summary[subset][f"HistGB|normalized|{0.1 if level == '90%' else 0.2}"]
    st.caption(f"Over 5 calibration draws this {level} interval covered {100 * s['coverage_mean']:.0f}% of the "
               f"{s['n_test']} {subset} test engines (range {100 * s['coverage_min']:.0f}–"
               f"{100 * s['coverage_max']:.0f}%); test RMSE {s['rmse_mean']:.1f}. The guarantee is an average over "
               f"calibration draws, so a single draw with {s['n_cal']} calibration engines can land a few points "
               "either side. Earlier cycles have no ground truth; the dashed line extrapolates the final label "
               "backwards and caps it at 125, as in training.")


if __name__ == "__main__":
    main()
