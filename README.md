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
| Costs | None | 0, 5 and 10 bp per unit of traded notional, after weights drift with prices |
| Benchmarks | Equal weight | Equal weight, S&P 500 buy-and-hold, and 5-day momentum (with the same portfolio rule) |
| Test window | Started 30 Mar 2020: the 60-day lookback consumed the first test days | Starts 3 Jan 2020, so the March 2020 crash is included |
| Leakage controls | Chronological split | Chronological split, a one-day embargo at each boundary, and a scaler fitted on training data; checked by unit tests |

The coursework's conclusions about hidden-state behaviour stay in the original notebook and are not repeated here.

## Results (test period 3 Jan 2020 – 31 Dec 2025, 1,506 trading days; re-run on 8 Dec 2026 after the Phase 3 fixes)

**Forecast skill** (pooled over 10 assets; mean ± SD over 5 seeds)

| Forecast | Out-of-sample R² vs predicting zero | Directional accuracy |
|---|---|---|
| LSTM | −1.30 ± 0.30 | 50.3% |
| RNN | −3.70 ± 0.40 | 50.2% |
| 5-day momentum (no model) | −0.19 | 49.5% |

A negative R² means the forecasts are *worse* than predicting a zero return. The networks pick up no usable signal about direction. Their errors are inflated by the 2020–2025 period, which was far more volatile than the 2005–2017 training data, so standardised inputs often fell outside the training range.

**Annualised Sharpe ratio, full test period** (mean ± SD over seeds)

| Strategy | 0 bp | 5 bp | 10 bp |
|---|---|---|---|
| Equal weight (daily rebalance) | 1.13 | 1.12 | 1.12 |
| S&P 500 buy-and-hold | 0.70 | 0.70 | 0.70 |
| 5-day momentum, z-score rule | 0.99 | 0.76 | 0.53 |
| **LSTM, z-score rule** | 1.24 ± 0.18 | 0.93 ± 0.19 | 0.62 ± 0.21 |
| **RNN, z-score rule** | 1.12 ± 0.17 | 0.56 ± 0.14 | 0.00 ± 0.12 |
| LSTM, coursework rule (softmax of 10 × forecast) | 1.18 ± 0.08 | 1.11 ± 0.08 | 1.05 ± 0.07 |
| RNN, coursework rule | 1.03 ± 0.20 | 0.85 ± 0.20 | 0.68 ± 0.19 |

- **Costs decide the outcome.** The z-score rule trades heavily. Mean daily *traded notional* (buys plus sells, as a fraction of portfolio value) is 0.53 for the LSTM and 0.96 for the RNN, against 0.01 for equal weight. One-way turnover is half of these figures: 0.27, 0.48 and 0.005. Costs are charged on traded notional, so a small gross edge becomes a clear loss at realistic costs.
- **The coursework rule is close to equal weight.** Softmax(10 × forecast) on forecasts of about 10⁻³ produces weights near 1/10. Its LSTM Sharpe at 5 bp (1.11 ± 0.08) is indistinguishable from equal weight (1.12), and lower at 10 bp.
- **The differences are small next to sampling error.** Over six years, the standard error of an annualised Sharpe near 1.1 is roughly 0.5 (Lo, 2002). No network portfolio is distinguishable from equal weight.

![Sharpe by cost](results/figures/sharpe_by_cost.png)

**Market stress periods** (Sharpe at 5 bp; full table in `results/tables/portfolio_performance_summary.csv`)

| Period | Equal weight | LSTM z-score | RNN z-score |
|---|---|---|---|
| COVID crash, 19 Feb – 23 Mar 2020 | −4.62 | −2.24 ± 1.49 | −4.36 ± 1.10 |
| 2022 rate-rise drawdown, 3 Jan – 12 Oct 2022 | −1.11 | −1.10 ± 0.49 | −0.95 ± 0.60 |

The COVID window is only 24 trading days, and the seed-to-seed spread is as large as the differences between strategies. The LSTM's milder crash result is therefore not evidence of skill.

**Robustness to input noise** (Gaussian noise added to the standardised test inputs, in multiples of each feature's training SD; z-score rule)

| Noise | Mean daily change in weights (L1), LSTM | Same, RNN | Sharpe at 5 bp, LSTM | Sharpe at 5 bp, RNN |
|---|---|---|---|---|
| 0.25 SD | 0.38 | 0.60 | 0.83 | 0.46 |
| 0.5 SD | 0.61 | 0.81 | 0.70 | 0.40 |
| 1.0 SD | 0.82 | 0.94 | 0.47 | 0.37 |

![Noise robustness](results/figures/noise_robustness.png)

With noise measured on a meaningful scale, the coursework's main qualitative finding still holds: the LSTM's portfolio weights are consistently less sensitive to input noise than the RNN's.

## Method

- **Assets.** S&P 500, NASDAQ, gold and WTI crude futures, TLT, IEF, AAPL, MSFT, NVDA and XOM.
- **Prices.** Yahoo Finance daily closes for 2005–2025, adjusted for dividends and splits (`auto_adjust=True`).
- **Data checks.** The download stops if any asset is missing. A day is kept only if every asset has a close. The 8 Dec run downloaded 5,288 days and dropped 15 that lacked a close for at least one asset (for example, exchange holidays that apply to only some assets). It also dropped 20 April 2020, when WTI settled below zero and the log return is undefined; the next return is computed across that gap.
- **Calendar gaps.** Because of the dropped days, some daily returns span two trading days.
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
- **Timing assumption.** The forecast for day t+1 uses closes up to day t, and the new weights are assumed to trade **at that same close**. This cannot be done exactly in practice: a real implementation would trade later, for example at the next open, and would suffer slippage. The results are therefore optimistic about execution.
- **Costs.**
  - Each day's cost is c × Σ|wₜ − wₜ₋₁ᵈʳⁱᶠᵗ|. This sum is the traded notional: buys plus sells, as a fraction of portfolio value, measured after yesterday's weights have drifted with prices.
  - Reported one-way turnover is half of this.
  - The first day pays for building the portfolio from cash.
- **Maximum drawdown.** The running peak includes the starting wealth of 1, so a loss on the first day counts.

## Limitations

- There is one asset universe, one split and one architecture. The study diagnoses behaviour; it does not search for a profitable model, and no hyperparameters were tuned on the test period.
- Execution is assumed at the same close that generates the signal, and costs are a simple proportional charge. There is no execution lag, slippage, market impact or borrowing cost.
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
├── tests/test_portfolio.py        12 unit tests: return arithmetic, costs and turnover, Sharpe, drawdown, leakage controls
├── results/                       tables and figures from the run reported above
├── original/                      the coursework notebook and figures (as assessed, outputs kept)
└── .github/workflows/tests.yml    runs the unit tests on every push
```

## Reproducing

```bash
pip install -r requirements.txt
pytest -q tests                                   # fast checks, no TensorFlow needed
python scripts/run_study.py --download            # fetch data, then run (about 10–15 min on a laptop CPU)
```

**Execution status (8 Dec 2026).**
- All 12 unit tests pass.
- The full study, including `--download`, ran end-to-end on CPU with TensorFlow 2.22 and produced every number above.
- The numbers differ slightly from an earlier internal run (8 Dec 2026, Phase 2). That run used returns cached from the coursework download, which had a different download date and lost the 21 April 2020 WTI return. For example, equal weight at 5 bp scored 1.12 here against 1.22 then. The conclusions are unchanged.
- Yahoo Finance revisions can change results slightly on a future download.

## Authorship and AI assistance

- **Original coursework** (`original/`): my own MSc submission, prepared under the module's rules on AI use. Only the file paths and the personal random seed were changed for this repository.
- **Post-assessment extension** (everything outside `original/`): the code, the re-analysis and this README were developed after assessment with **substantial assistance from Claude (Anthropic)**, working under my direction. I chose what to investigate, reviewed the code and outputs, and checked the reported numbers against the saved results, but I did not write all of this code independently.

## References

- Lo, A. W. (2002). The statistics of Sharpe ratios. *Financial Analysts Journal*, 58(4), 36–52.

**Author:** Dharani Sree Gandra, MSc Statistics and Data Science, University of Strathclyde.
