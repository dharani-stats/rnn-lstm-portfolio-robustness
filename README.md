# RNN vs LSTM for Multi-Asset Portfolio Forecasting: Noise Robustness and Stability

Can a recurrent network turn noisy market data into stable portfolio weights? This project trains a vanilla RNN and an LSTM to forecast next-day returns for 10 assets. It turns the forecasts into a softmax-weighted portfolio, then stress-tests both models in three ways:

- with corrupted inputs;
- through hidden-state analysis;
- over the COVID-19 crash.

It was MSc coursework for Deep Learning at the University of Strathclyde (2026), written in Python with TensorFlow/Keras.

![Sharpe ratio vs noise level](results/figures/B2_sharpe_vs_alpha.png)

## Key findings

| | |
|---|---|
| **No free lunch on clean data** | On the 2020–2025 test period, neither network beat a simple equal-weight portfolio. Daily Sharpe was 0.0797 for the RNN, 0.0816 for the LSTM and 0.0818 for equal weights. |
| **LSTM degrades predictably** | As input noise grew from α = 0 to 1, LSTM Sharpe fell smoothly from 0.082 to 0.064. RNN Sharpe was non-monotonic. Its cumulative return rose to 441% at α = 1, driven by noise-amplified concentration rather than skill. |
| **LSTM weights are more stable** | Mean portfolio-weight deviation under noise was 2–3 times smaller for the LSTM: 0.18 against 0.52 at α = 0.25, and 0.47 against 0.72 at α = 1. |
| **Stress test** | During the COVID crash window, the LSTM's Sharpe changed little under noise (α = 0.5). The RNN's swung sharply. |
| **Takeaway** | Sharpe ratio alone does not measure robustness. The LSTM is the safer choice because its behaviour under imperfect data is predictable, not because it forecasts better. |

## Data and setup

- **Assets.** 10 assets in four classes, using daily closes from Yahoo Finance (`yfinance`), 2005–2025:
  - US indices: S&P 500 and NASDAQ
  - commodities: gold and crude oil futures
  - bonds: TLT and IEF
  - equities: AAPL, MSFT, NVDA and XOM
- **Features (d = 30).** Daily log returns, a 5-day rolling mean and a 10-day rolling volatility for each asset.
- **Target.** The next-day log-return vector (10 outputs).
- **Split.** Chronological, with no shuffling: train 2005–2017, validation 2018–2019, test 2020–2025. A 60-day lookback window was used.
- **Models.**
  - SimpleRNN(64) and LSTM(64), each followed by Dense(10).
  - Adam (learning rate 0.001), MSE loss, 50 epochs.
- **Portfolio.** Softmax weights on predicted returns (β = 10), compared with an equal-weight benchmark.
- **Robustness experiments.**
  - Additive Gaussian input noise at α ∈ {0, 0.25, 0.5, 0.75, 1}.
  - Relative hidden-state deviation, including amplification within each sequence.
  - Portfolio-weight deviation Ω = ‖w_noisy − w_clean‖.
  - COVID stress period compared with normal periods.

<p float="left">
  <img src="results/figures/A3_cumulative_returns.png" width="49%" />
  <img src="results/figures/D1_weight_stability.png" width="49%" />
</p>

## Limitations (reviewer notes)

- **Noise scale.** The noise is added to unstandardised features. Daily returns and volatilities are of order 0.01, so even α = 0.25 is very large relative to the signal. Standardising the features, or scaling noise to each feature's standard deviation, would give a more realistic robustness test.
- **Return arithmetic.** Portfolio returns combine weights with *log* returns, and cumulative returns compound them as simple returns. This is a close approximation at a daily horizon, but not exact.
- **Simplified evaluation.** Sharpe is daily, not annualised, with no risk-free rate, transaction costs or turnover constraints. These would weigh more heavily against the less stable RNN.
- **Single run.** There is one training run per model with no repeated seeds, so the small Sharpe differences on clean data are within run-to-run noise.

## Repository structure

```text
rnn-lstm-portfolio-robustness/
├── README.md
├── requirements.txt
├── notebooks/rnn_vs_lstm_portfolio_robustness.ipynb   full analysis (outputs from the original run)
└── results/figures/                                    figures from the original run
```

## Reproducing

```bash
pip install -r requirements.txt
jupyter notebook notebooks/rnn_vs_lstm_portfolio_robustness.ipynb
```

The notebook downloads prices with `yfinance`, so it needs internet access. It writes data, models and figures to `notebooks/outputs/`.

**Verification status.** The notebook has been reviewed and cleaned, but not re-run for this portfolio version. Numbers and figures come from the original Google Colab run, which used a module-issued seed. Results will differ slightly with the default `SEED`, and with later revisions of Yahoo Finance data.

**Author:** Dharani Sree Gandra, MSc Statistics and Data Science, University of Strathclyde.
