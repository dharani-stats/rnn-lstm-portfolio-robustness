# RNN vs LSTM for Multi-Asset Portfolio Forecasting: an Honest Robustness Study

> **Educational quantitative-finance research project.** This is not a trading system, and nothing here is investment advice.

Can a recurrent neural network turn daily market data into a better portfolio than simple rules? This project trains vanilla RNNs and LSTMs to forecast next-day returns for 10 assets (2005–2025) and turns each forecast into a long-only portfolio. It then judges them against benchmarks after transaction costs, across five random seeds, in two market stress periods, and under input noise.

**Short answer: no.** The networks' return forecasts are worse than forecasting zero. After costs, no network portfolio reliably beats an equal-weight portfolio. The LSTM's real advantage is stability: its portfolio weights react far less to noisy inputs than the RNN's.

![Cumulative wealth, test period](results/figures/cumulative_wealth.png)

*Growth of 1 over the 2020–2025 test period, net of 5 bp transaction costs. The shaded bands show the range across five training seeds.*

## Two versions in this repository

| | Original coursework (`original/`) | Post-assessment study (`src/`, `scripts/`, `results/`) |
|---|---|---|
| Status | MSc Deep Learning coursework (Strathclyde, 2026), as assessed. Only the paths and the personal seed were changed. | Rebuilt by me after assessment, to fix the issues listed below |
| Seeds | 1 | 5 per model |
| Inputs | Raw features; noise added on the raw scale | Standardised with **training-period** statistics; noise in units of feature SD |
| Portfolio returns | Log returns weighted and compounded as if simple | Forecasts are log returns; P&L uses **simple returns** (eˡᵒᵍ − 1) |
| Sharpe | Daily, not annualised | Annualised (×√252), with a zero risk-free rate |
| Costs | None | 0, 5 and 10 bp per unit of turnover, with drift-adjusted turnover |
| Benchmarks | Equal weight | Equal weight, S&P 500 buy-and-hold, and 5-day momentum (with the same portfolio rule) |
| Test window | Started 30 Mar 2020: the 60-day lookback consumed the first test days | Starts 3 Jan 2020, so the March 2020 crash is included |
| Leakage controls | Chronological split | Chronological split, a one-day embargo at each boundary, and a scaler fitted on training data; checked by unit tests |

The coursework's conclusions about hidden-state behaviour stay in the original notebook and are not repeated here.

## Results (test period 3 Jan 2020 – 30 Dec 2025, 1,504 trading days)

**Forecast skill** (pooled over 10 assets; mean ± SD over 5 seeds)

| Forecast | Out-of-sample R² vs predicting zero | Directional accuracy |
|---|---|---|
| LSTM | −1.22 ± 0.20 | 50.3% |
| RNN | −3.39 ± 0.66 | 50.1% |
| 5-day momentum (no model) | −0.20 | 49.7% |

A negative R² means the forecasts are *worse* than predicting a zero return. The networks pick up no usable signal about direction. Their errors are inflated by the 2020–2025 period, which was far more volatile than the 2005–2017 training data, so standardised inputs often fell outside the training range.

**Annualised Sharpe ratio, full test period** (mean ± SD over seeds)

| Strategy | 0 bp | 5 bp | 10 bp |
|---|---|---|---|
| Equal weight (daily rebalance) | 1.23 | 1.22 | 1.21 |
| S&P 500 buy-and-hold | 0.75 | 0.75 | 0.74 |
| 5-day momentum, z-score rule | 0.92 | 0.70 | 0.48 |
| **LSTM, z-score rule** | 1.38 ± 0.21 | 1.06 ± 0.23 | 0.73 ± 0.24 |
| **RNN, z-score rule** | 1.19 ± 0.21 | 0.63 ± 0.17 | 0.06 ± 0.15 |
| LSTM, coursework rule (softmax of 10 × forecast) | 1.33 ± 0.07 | 1.26 ± 0.07 | 1.19 ± 0.07 |
| RNN, coursework rule | 1.14 ± 0.20 | 0.97 ± 0.19 | 0.81 ± 0.19 |

- **Costs decide the outcome.** The z-score rule trades heavily: mean daily turnover is 0.54 for the LSTM and 0.94 for the RNN, against 0.01 for equal weight. A small gross edge becomes a clear loss at realistic costs.
- **The coursework rule is close to equal weight.** Softmax(10 × forecast) on forecasts of about 10⁻³ produces weights near 1/10. Its LSTM Sharpe of 1.26 at 5 bp is within one seed-SD of equal weight (1.22), and lower at 10 bp.
- **The differences are small next to sampling error.** Over six years, the standard error of an annualised Sharpe near 1.2 is roughly 0.5 (Lo, 2002). No network portfolio is distinguishable from equal weight.

![Sharpe by cost](results/figures/sharpe_by_cost.png)

**Market stress periods** (Sharpe at 5 bp; full table in `results/tables/portfolio_performance_summary.csv`)

| Period | Equal weight | LSTM z-score | RNN z-score |
|---|---|---|---|
| COVID crash, 19 Feb – 23 Mar 2020 | −4.62 | −2.73 ± 1.86 | −4.26 ± 1.09 |
| 2022 rate-rise drawdown, 3 Jan – 12 Oct 2022 | −1.11 | −1.12 ± 0.46 | −1.02 ± 0.61 |

The COVID window is only 24 trading days, and the seed-to-seed spread is as large as the differences between strategies. The LSTM's milder crash result is therefore not evidence of skill.

**Robustness to input noise** (Gaussian noise added to the standardised test inputs, in multiples of each feature's training SD; z-score rule)

| Noise | Mean daily change in weights (L1), LSTM | Same, RNN | Sharpe at 5 bp, LSTM | Sharpe at 5 bp, RNN |
|---|---|---|---|---|
| 0.25 SD | 0.38 | 0.59 | 0.94 | 0.52 |
| 0.5 SD | 0.61 | 0.79 | 0.80 | 0.44 |
| 1.0 SD | 0.82 | 0.93 | 0.65 | 0.48 |

![Noise robustness](results/figures/noise_robustness.png)

With noise measured on a meaningful scale, the coursework's main qualitative finding still holds: the LSTM's portfolio weights are consistently less sensitive to input noise than the RNN's.

## Method

- **Assets.** S&P 500, NASDAQ, gold and WTI crude futures, TLT, IEF, AAPL, MSFT, NVDA and XOM, using Yahoo Finance daily closes for 2005–2025. 20 April 2020, when the WTI price was negative and its log return undefined, is dropped and reported.
- **Features (d = 30).** Daily log return, 5-day mean and 10-day volatility for each asset, computed from past data only.
- **Target.** The next-day log return of every asset.
- **Split.** Train 2005–2017, validation 2018–2019, test 2020–2025, with a one-day embargo at each boundary. A 60-day lookback window may draw inputs from the previous period, because those are already observed when the forecast is made. Targets never cross a boundary.
- **Models.**
  - SimpleRNN(64) or LSTM(64), followed by Dense(10).
  - Adam (learning rate 0.001), MSE loss, batch size 64, no shuffling.
  - Up to 50 epochs, with early stopping on validation loss (patience 10). No run stopped early.
  - Seeds 1–5.
- **Portfolio rules.** These are applied identically to model forecasts and to the momentum signal.
  - (a) The coursework rule: softmax(10 × forecast).
  - (b) A z-score rule: softmax of each day's cross-sectionally standardised forecasts.
  - Both are long-only and rebalanced daily.

## Limitations

- There is one asset universe, one split and one architecture. The study diagnoses behaviour; it does not search for a profitable model, and no hyperparameters were tuned on the test period.
- Costs are a simple proportional charge. There is no slippage, market impact or borrowing.
- Yahoo Finance data can be revised, and futures prices are continuous front-month series.
- Five seeds show the variation from training randomness only. They do not show how sensitive the results are to data or design choices.

## Repository structure

```text
rnn-lstm-portfolio-robustness/
├── README.md
├── requirements.txt
├── data/README.md                 how the data are obtained (no market data stored)
├── src/portfolio_study/           data.py (features, splits), models.py, portfolio.py (returns, costs, metrics)
├── scripts/run_study.py           full study: benchmarks, 5 seeds × 2 models, costs, regimes, noise
├── tests/test_portfolio.py        10 unit tests: return arithmetic, costs, Sharpe, leakage controls
├── results/                       tables and figures from the run reported above
├── original/                      the coursework notebook and figures (as assessed, outputs kept)
└── .github/workflows/tests.yml    runs the unit tests on every push
```

## Reproducing

```bash
pip install -r requirements.txt
pytest -q tests                                   # fast checks, no TensorFlow needed
python scripts/run_study.py --download            # fetch data, then run (about 15 min on a laptop CPU)
```

**Execution status (8 Dec 2026).**
- All 10 unit tests pass.
- The full study ran end-to-end on CPU with TensorFlow 2.22 and produced every number above.
- For that run, the returns were rebuilt from the price data downloaded for the original coursework run (same assets and dates), because Yahoo Finance was unreachable from the run environment.

## References

- Lo, A. W. (2002). The statistics of Sharpe ratios. *Financial Analysts Journal*, 58(4), 36–52.

**Author:** Dharani Sree Gandra, MSc Statistics and Data Science, University of Strathclyde.
