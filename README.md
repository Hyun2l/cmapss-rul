# C-MAPSS RUL Prediction with Calibrated Uncertainty

[English](README.md) · [한국어](README.ko.md)

A personal project predicting Remaining Useful Life (RUL) from NASA C-MAPSS turbofan data.

**Live demo: [cmapss-rul.streamlit.app](https://cmapss-rul.streamlit.app)**

[![Live demo: which engines should be opened?](results/figures/demo.png)](https://cmapss-rul.streamlit.app)

Under an "inspect if the engine may fail within 20 cycles" rule, the point prediction misses 3 of 13 failing engines while the conformal lower bound misses none (false alarms 1 → 17).

![MC Dropout 90% interval coverage vs conformal](results/figures/hero_coverage.png)

MC Dropout 90% intervals achieved an empirical coverage of 39–52%; applying split conformal prediction to the same model brought it to 92–97%.

![Best vs runner-up RMSE difference, 95% CI](results/figures/test_resolution.png)

The test set holds 100 engines, so RMSE differences below about 1 are indistinguishable from noise — and most gaps between the best and second-best model fall inside that range.

**Limitations:** this is simulation data, and RMSE is roughly 1 above published state of the art.

---

## Details

### Conformal prediction

Interval width is set by the residual quantile of the calibration engines. It assumes nothing about the model, only exchangeability between calibration and test, and the coverage guarantee holds on average over calibration draws.

<details>
<summary>Method · results by subset · limitations</summary>

**Setup**
- Training engines were split engine-wise into train 60% / val 15% / calibration 25% (calibration: 25 engines for FD001 and FD003, 62–65 for FD002 and FD004).
- Calibration scores are computed the same way as test: one last window per engine, cut at a random point (`protocol.truncated_windows`). Using all sliding windows over-represents early life and correlates scores within an engine, which breaks exchangeability.
- Split: with $q$ the $\lceil (n+1)(1-\alpha)\rceil$-th value of the score $|y-\hat y|$, the interval is $\hat y \pm q$.
- Normalized: the score becomes $|y-\hat y|/\hat\sigma$ and the interval $\hat y \pm q\hat\sigma$. For HistGB, $\hat\sigma$ is a separate HistGB fitted on validation residuals; for the LSTM it is the MC Dropout standard deviation.

**90% intervals, averaged over 5 seeds (coverage / width)**

| | HistGB split | HistGB normalized | LSTM normalized | LSTM MC Dropout |
|---|---|---|---|---|
| FD001 | 0.90 / 46 | 0.92 / 72 | 0.94 / 58 | 0.50 / 15 |
| FD002 | 0.94 / 55 | 0.93 / 57 | 0.95 / 59 | 0.41 / 11 |
| FD003 | 0.93 / 56 | 0.94 / 69 | 0.97 / 74 | 0.52 / 16 |
| FD004 | 0.89 / 55 | 0.89 / 64 | 0.92 / 61 | 0.39 / 12 |

![Coverage by RUL range](results/figures/conformal_bin_coverage.png)

**Findings**
- The MC Dropout standard deviation has the wrong scale but carries ranking information. Used as $\hat\sigma$ in normalized conformal, coverage returns to 0.92–0.97.
- Contrary to the prior hypothesis, the region just before failure (RUL < 30) was over-covered rather than under-covered. A fixed-width interval is tuned to the average error, giving 0.99–1.00 for RUL < 30 and 0.79 for 30–80 on FD001.
- Normalization evens coverage across bins to 0.88–0.95 and narrows the width near failure (FD001: 41 → 28), at the cost of wider intervals mid-life and a larger average width overall.

**Limitations**
- The coverage guarantee is an average over calibration draws. With 25 calibration engines the theoretical SD is 5.1 percentage points, and resampling only the cut points 500 times moved it by 2.2–5.1 points.
- The guarantee applies to the labels used for calibration. Against raw RUL without the cap at 125, coverage on FD002 and FD004 falls to 0.72–0.84.
- The cut-ratio distribution U(0.2, 0.97) is an estimate of how the NASA test set was truncated. That test coverage lands near target is evidence, not proof.

![FD001 engine 49 trajectory with 90% interval](results/figures/conformal_engine.png)

Ground truth exists only at the final cycle, so earlier true RUL values are back-calculated and then capped at 125. The ragged interval boundary is because $\hat\sigma$ is not smoothed.

Reproduce: `python scripts/conformal_experiment.py --subsets FD001 FD002 FD003 FD004 --seeds 5` → `python scripts/conformal_analysis.py`

</details>

<details>
<summary>Maintenance decision · all subsets</summary>

An "inspect if the engine may fail within 20 cycles" rule, compared using the point prediction and using the 90% lower bound (seed 0).

| | Fail within 20 | Missed (pred → lower) | False alarm (pred → lower) |
|---|---|---|---|
| FD001 | 13 | 3 → 0 | 1 → 17 |
| FD002 | 53 | 4 → 0 | 3 → 21 |
| FD003 | 13 | 1 → 0 | 0 → 33 |
| FD004 | 40 | 10 → 0 | 0 → 37 |

- This is one calibration draw; another draw may produce misses under the lower-bound rule as well.
- The 20-cycle threshold is illustrative and not an actual maintenance regulation.
- The [demo](https://cmapss-rul.streamlit.app) allows changing the dataset, the threshold (10–50 cycles) and the interval (90/80%). It reads stored seed-0 results and runs without torch.

</details>

### Test set resolution

FD001–FD004 × 10 seeds × 5 models were run under one protocol, and the 95% CI of the RMSE difference between the best and second-best model was computed by the delta method and by bootstrap. Seed-to-seed standard deviation understates this uncertainty by a factor of 2–3.

<details>
<summary>Tables · pre-registered decision rule</summary>

**Protocol:** 14 sensors, window 30, RUL capped at 125, MinMax scaling per operating condition (fitted on training engines only), engine-wise split. Models: Ridge, RandomForest, HistGB, LSTM, 1D-CNN.

| | Test engines | Best-vs-second gap | 95% CI half-width | CI includes 0 | Engines needed for half-width 0.5 |
|---|---|---|---|---|---|
| FD001 | 100 | 0.29 | 1.07 | 10/10 | 448 |
| FD002 | 259 | 0.32 | 1.02 | 10/10 | 1030 |
| FD003 | 100 | 0.37 | 1.53 | 10/10 | 994 |
| FD004 | 248 | 0.48 | 0.94 | 9/10 | 887 |

- The seed standard deviation of the gap is 0.2–0.3, but the standard error from the test sample is 0.5–0.8, because changing the seed leaves the test engines fixed.
- The best model differs by subset. Only on FD004 (6 operating conditions, 2 fault modes) does a sequence model (LSTM) lead consistently.

**Pre-registered rule.** The decision criteria were fixed in `scripts/judgement_analysis.py` before the experiments ran.
- A: median 95% CI half-width of the best-vs-second gap ≥ 1.0
- B: validation truncated like test reduces model-selection regret by more than 2 SE
- Publish if A or B holds on two or more subsets

| | 4 models (pre-registered) | 5 models (1D-CNN added) |
|---|---|---|
| A | 4/4 | 3/4 |
| B | 0/4 | 1/4 |

The rule said GO, but only just above threshold, and adding one further model flipped both criteria — so the write-up was held.

Reproduce: `python scripts/judgement_experiment.py --subsets FD001 FD002 FD003 FD004 --seeds 10` → `python scripts/judgement_analysis.py` → `python scripts/delta_check.py`

</details>

<details>
<summary>Delta method derivation · sanity checks</summary>

Writing the squared error of engine $i$ as $a_i, b_i$ and $R_a=\sqrt{\bar a}$, a first-order expansion of $\sqrt u-\sqrt v$ gives

$$\mathrm{SE}(\text{RMSE}_a-\text{RMSE}_b)\approx\frac{1}{\sqrt n}\,\mathrm{sd}\!\left(\frac{a_i}{2R_a}-\frac{b_i}{2R_b}\right)$$

If the errors are normal with standard deviation $\sigma$ and correlation $\rho$ between the two models,

$$\mathrm{SE}\approx\sigma\sqrt{\frac{1-\rho^2}{n}}$$

RMSE is a function of squared error, so $\rho^2$ enters rather than $\rho$. The half-width is proportional to $\sigma$, inversely proportional to $\sqrt n$, and smaller the more similarly the two models err ($\rho$↑). On FD003 alone, RF vs HistGB ($\rho\approx0.88$) gives 1.51 while RF vs 1D-CNN ($\rho\approx0.67$) gives 3.18.

**Checks**
- Delta vs bootstrap half-width: 1.06/1.00/1.58/0.95 against 1.07/1.02/1.53/0.94 (FD001–004).
- The normal approximation comes out 11–18% too small, because the kurtosis of the RUL errors is 4.4–5.0 and the tails are heavy; the required engine counts were therefore back-calculated from the measured delta values.
- $1/\sqrt n$ scaling: resampling $n$ engines 4{,}000 times from out-of-fold predictions gave a log-log slope of −0.43 to −0.47 (theory: −0.5) (`scripts/n_scaling.py`).
- Implementation in `src/cmapss/protocol.py`, tests in `tests/test_protocol.py`.

</details>

<details>
<summary>What didn't work</summary>

Suspecting that the mismatch between validation ranking and test ranking came from the window distribution, validation was evaluated with the same truncation as test (`protocol.truncated_windows`). Regret fell on FD002 and FD003 and rose on FD001 and FD004, and only FD003 exceeded 2 SE. When the candidate models sit within the test resolution, no validation scheme can reveal a difference.

</details>

### Model comparison (FD001)

| Model | Test RMSE |
|---|---|
| Mean baseline | 40.58 |
| RandomForest (window stats, 42 features) | **12.65** |
| LSTM (raw sequence) | 13.72 |

The LSTM leads on validation and trails on test in all 5 seeds.

<details>
<summary>Full table · seeds · MC Dropout · error by RUL range</summary>

Test is one final window per engine over 100 engines; "capped" means the target is also capped at 125 (seed 42).

| Model | Val RMSE | Test RMSE (capped) | Test RMSE (raw) | PHM score |
|---|---|---|---|---|
| Ridge | 18.34 | 17.73 | 19.03 | 605 |
| RandomForest | 12.28 | **12.65** | **13.90** | **260** |
| LSTM | **11.72** | 13.72 | 14.97 | 346 |
| LSTM + MC Dropout | — | 13.64 | 14.91 | 341 |

**5 seeds:** RandomForest 12.64 ± 0.12, LSTM 13.80 ± 0.48 (test).

- FD001 has a single operating condition and a single fault mode, so a tree model with slope features suffices. The difference in RUL distribution between validation (all windows) and test (final window) is a further cause of the reversal.
- The empirical coverage of the MC Dropout 80% interval is 39%. It reflects epistemic uncertainty only and is overconfident, but the correlation between its standard deviation and the absolute error is 0.30.
- The LSTM is most accurate for RUL 0–50 (RMSE 4.11) and struggles most over 50–100 (19.75), where degradation begins.

</details>

<details>
<summary>Pitfall: LSTM outputs a constant (target scale)</summary>

Using raw RUL (mean ≈ 81) as the target made the LSTM output a constant independent of its input (prediction std 0). The initial output sits near 0, and Adam moves roughly one learning rate per step, so reaching 81 takes thousands of steps — during which the hidden state saturates.

| Setting (8 epochs) | Val RMSE | Pred std |
|---|---|---|
| Raw target | 63.48 | 0.00 |
| Raw target + output bias initialized to the mean | 21.20 | 25.8 |
| Target / 125 (adopted) | **13.10** | 40.8 |

That initialising the bias alone restores learning confirms the cause is output scale. Reproduce: `python scripts/diag_target_scaling.py`

</details>

## Development

Implemented with assistance from Claude Code.

## Reproduce

<details>
<summary>Setup · workflow</summary>

#### Setup

```bash
conda create -n cmapss python=3.11 -y
conda activate cmapss
pip install -r requirements.txt   # = pip install -e ".[dev]"
pip install -e ".[dl]"            # only to run the LSTM / MC Dropout experiments
```

`src/cmapss` is installed editable, so notebooks and tests can use `from cmapss... import ...`. Select the `cmapss` environment as the Jupyter kernel.

#### Workflow

1. `notebooks/01_EDA.ipynb` → data exploration, why 7 sensors are dropped
2. `python scripts/run_experiment.py` → baselines + LSTM + MC Dropout
3. `python scripts/seed_stability.py` → RF vs LSTM over 5 seeds
4. `python scripts/conformal_experiment.py --subsets FD001 FD002 FD003 FD004 --seeds 5` → `python scripts/conformal_analysis.py` → conformal results and figures
5. Demo: `pip install -r app/requirements.txt`, then `streamlit run app/streamlit_app.py`
6. Tests: `pytest`

</details>
